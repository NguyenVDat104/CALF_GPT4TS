import io
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from forecasting import ROOT, compute_metrics, csv_hashes, predict, runs
from markets import BY_FILE, DEFAULT, MARKETS

CUSTOM_DATASETS_DIR = ROOT / "datasets" / "custom"
CUSTOM_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
FILE_LOCK = threading.Lock()
app = FastAPI(title="CALF Studio", version="4.1")
REPORT = ROOT / "demo" / "btc-report.json"
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")


class ForecastRequest(BaseModel):
    model_config = {"extra": "forbid"}
    dataset: str = Field(default=DEFAULT, max_length=256)
    variable: str = Field(default="close", max_length=128)
    seq_len: int = Field(default=96, ge=16, le=2048)
    pred_len: int = Field(default=96, ge=1, le=1024)
    checkpoint: str = Field(default="", max_length=256)
    mode: Literal["backtest", "future"] = "backtest"
    backbone: Literal["dinov3", "gpt2", "naive"] = "dinov3"
    encoder: str | None = None
    stride: Literal[1] = 1
    distill_loss: str | None = None
    feature_w: float | None = None


def files():
    for market in MARKETS.values():
        path = Path(CUSTOM_DATASETS_DIR).parent / "demo" / market.filename
        if path.is_file() and not path.is_symlink():
            yield path
    for folder in ("custom", "ETT-small", "electricity", "traffic", "weather"):
        for path in (Path(CUSTOM_DATASETS_DIR).parent / folder).glob("*.csv"):
            if path.is_file() and not path.is_symlink():
                yield path


def find_dataset_file(name):
    return next((p for p in files() if p.name == name), None)


def read_frame(name):
    with FILE_LOCK:
        path = find_dataset_file(name)
        if not path:
            raise HTTPException(404, "Không tìm thấy tệp dữ liệu.")
        raw = path.read_bytes()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except (ValueError, UnicodeError):
        raise HTTPException(422, "CSV không hợp lệ.")
    return df, csv_hashes(raw)


def matching_runs(dataset, variable, hashes):
    """Prefer a matching training run locally over a duplicate packaged demo."""
    seen = set()
    for directory, meta in runs():
        a = meta["args"]
        if (meta["sha256"] not in hashes or variable not in meta["columns"]
                or a["data_path"] != dataset):
            continue
        key = (a["model_id"], a["backbone"], a["encoder"], a["seq_len"], a["pred_len"])
        if meta.get("runtime") == "onnx" and key in seen:
            continue
        seen.add(key)
        yield directory, meta


@app.get("/health")
@app.get("/api/status")
def status(request: Request):
    return dict(status="healthy", framework="CALF", protocol=request.url.scheme)


@app.get("/api/datasets")
def datasets():
    result = []
    seen = set()
    # Keep old test artifacts out of the research catalog.
    fixtures = {
        "adv_evasion_input.csv",
        "concurrency_race_target.csv",
        "dirac_impulse_probe.csv",
        "flatline_singularity.csv",
        "poisoned_dataset.csv",
    }
    for path in sorted(files(), key=lambda p: p.name != DEFAULT):
        if path.name in fixtures:
            continue
        if path.name in seen:
            continue
        try:
            with FILE_LOCK:
                head = pd.read_csv(path, nrows=32)
            cols = [c for c in head.select_dtypes("number") if c != "date"]
            if "date" not in head or not cols or len(head) < 16:
                continue
            seen.add(path.name)
            result.append(
                dict(
                    id=path.name,
                    name=path.name,
                    type=path.parent.name,
                    size=path.stat().st_size,
                    interval=BY_FILE[path.name].interval if path.name in BY_FILE else None,
                    pair=BY_FILE[path.name].pair if path.name in BY_FILE else None,
                    variables=cols,
                    default_var="close" if "close" in cols else cols[0],
                )
            )
        except (OSError, ValueError):
            continue
    return {"datasets": result}


@app.get("/api/series")
def series(dataset: str = DEFAULT, variable: str = "close"):
    df, hashes = read_frame(dataset)
    if variable not in df or "date" not in df:
        raise HTTPException(422, "Không tìm thấy cột dữ liệu.")
    values = pd.to_numeric(df[variable], errors="coerce").to_numpy(float)
    dates = pd.to_datetime(df.date, errors="coerce")
    if (
        not np.isfinite(values).all()
        or dates.hasnans
        or not dates.is_unique
        or not dates.is_monotonic_increasing
    ):
        raise HTTPException(
            422, "Kiểm tra giá trị thiếu, trùng hoặc sai thứ tự thời gian."
        )
    models = []
    for directory, meta in matching_runs(dataset, variable, hashes):
        a = meta["args"]
        report = directory / "evaluation.json"
        models.append(
            dict(
                id=directory.name,
                backbone=a["backbone"],
                encoder=a["encoder"],
                label=a["model_id"],
                runtime=meta.get("runtime", "pytorch"),
                seq_len=a["seq_len"],
                pred_len=a["pred_len"],
                evaluation=json.loads(report.read_text()) if report.exists() else None,
            )
        )
    recording = None
    if not models and dataset == DEFAULT and variable == "close" and REPORT.is_file():
        saved = json.loads(REPORT.read_text(encoding="utf-8"))
        if saved["sha256"] in hashes:
            recording = saved
    return dict(
        values=values[-4096:].tolist(),
        dates=df.date.astype(str).tolist()[-4096:],
        count=len(df),
        models=models,
        recording=recording,
    )


def run_calf_inference(req, df, hashes):
    n, h = req.seq_len, req.pred_len
    market = BY_FILE.get(req.dataset)
    if market and req.backbone == "dinov3":
        if "seq_len" not in req.model_fields_set:
            n = market.length
        if "pred_len" not in req.model_fields_set:
            h = market.horizon
    end = len(df) - h if req.mode == "backtest" else len(df)
    if end < n or "date" not in df or req.variable not in df:
        raise HTTPException(422, "Thiếu dữ liệu hoặc sai tên cột.")
    directory = None
    columns = [req.variable]
    if req.backbone != "naive":
        for folder, meta in matching_runs(req.dataset, req.variable, hashes):
            a = meta["args"]
            if req.checkpoint and req.checkpoint != folder.name:
                continue
            if (
                a["seq_len"] == n
                and a["pred_len"] == h
                and all(
                    getattr(req, k) is None or getattr(req, k) == a[k]
                    for k in ("backbone", "encoder", "distill_loss", "feature_w")
                )
            ):
                directory, columns = folder, meta["columns"]
                break
        if not directory:
            raise HTTPException(
                409, "Chưa có checkpoint phù hợp với dữ liệu và cấu hình."
            )
        if req.mode == "backtest" and h > int(len(df) * 0.2):
            raise HTTPException(422, "Khoảng đánh giá vượt quá tập test.")
    idx = columns.index(req.variable)
    x = df[columns].iloc[end - n : end].to_numpy(float)
    dates = pd.DatetimeIndex(df.date.iloc[end - n : end])
    if (
        not np.isfinite(x).all()
        or dates.hasnans
        or not dates.is_unique
        or not dates.is_monotonic_increasing
    ):
        raise ValueError("Invalid history")
    baseline = np.full(h, x[-1, idx])
    pred, guidance, margin = baseline, None, None
    if directory:
        output, teacher = predict(directory, meta, x[None])
        pred = output[0, :, idx]
        if teacher is not None:
            guidance = teacher[0, :, idx].tolist()
        report = directory / "evaluation.json"
        if report.exists():
            margin = json.loads(report.read_text())["margin"][idx]
    actual = None
    if req.mode == "backtest":
        actual = df[req.variable].iloc[end:].to_numpy(float)
        if not np.isfinite(actual).all():
            raise ValueError("Invalid target")
        timeline = pd.DatetimeIndex(df.date.iloc[end - n :])
        if (
            timeline.hasnans
            or not timeline.is_monotonic_increasing
            or not timeline.is_unique
        ):
            raise ValueError("Invalid timestamps")
        times = df.date.iloc[end:].astype(str).tolist()
    else:
        freq = pd.infer_freq(dates)
        if not freq:
            raise HTTPException(422, "Không xác định được chu kỳ thời gian.")
        times = (
            pd.date_range(dates[-1], periods=h + 1, freq=freq)[1:].astype(str).tolist()
        )
    return dict(
        prediction=pred.tolist(),
        timestamps=times,
        naive_baseline=baseline.tolist(),
        teacher_guidance=guidance,
        margin=margin,
        checkpoint=directory.name if directory else None,
        runtime=meta.get("runtime", "pytorch") if directory else "naive",
        ground_truth=actual.tolist() if actual is not None else None,
        metrics=compute_metrics(actual, pred) if actual is not None else None,
        naive_metrics=compute_metrics(actual, baseline) if actual is not None else None,
    )


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    start = time.perf_counter()
    df, hashes = read_frame(req.dataset)
    try:
        data = run_calf_inference(req, df, hashes)
    except (ValueError, TypeError, OverflowError):
        raise HTTPException(422, "Dữ liệu không hợp lệ.")
    except (RuntimeError, ImportError, OSError):
        raise HTTPException(
            503, "Không thể chạy checkpoint. Kiểm tra trọng số và môi trường."
        )
    return dict(
        status="success",
        data=data,
        elapsed_ms=round((time.perf_counter() - start) * 1000),
    )


@app.post("/api/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)):
    name = re.sub(
        r"[^a-zA-Z0-9._-]", "_", (file.filename or "").replace("\\", "/").split("/")[-1]
    )
    if not name.lower().endswith(".csv") or ".." in name or len(name) > 160:
        raise HTTPException(400, "Tên CSV không hợp lệ.")
    raw = await file.read(16 * 1024**2 + 1)
    if len(raw) > 16 * 1024**2:
        raise HTTPException(413, "Tệp vượt quá 16 MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
        dates = pd.to_datetime(df.date) if "date" in df else None
        cols = [c for c in df.select_dtypes("number") if c != "date"]
        if (
            not cols
            or dates is None
            or dates.hasnans
            or not dates.is_unique
            or not dates.is_monotonic_increasing
            or not np.isfinite(df[cols]).all().all()
            or len(df) < 16
            or len(cols) != len(df.columns) - 1
            or any(c.strip().startswith(("=", "@", "+", "-", "|")) for c in df)
        ):
            raise ValueError()
    except (ValueError, TypeError, UnicodeError):
        raise HTTPException(
            422, "CSV cần ít nhất 16 dòng, cột date tăng dần và các cột số hữu hạn."
        )
    with FILE_LOCK:
        path = Path(CUSTOM_DATASETS_DIR) / name
        if name in BY_FILE:
            raise HTTPException(409, "Tên tệp đã tồn tại.")
        try:
            with path.open("xb") as stream:
                stream.write(raw)
        except FileExistsError:
            raise HTTPException(409, "Tên tệp đã tồn tại.")
    return dict(status="success", filename=name, variables=cols)


@app.get("/")
def index():
    return FileResponse(
        ROOT / "frontend/index.html", headers={"Cache-Control": "no-store"}
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8443"))
    cert, key = ROOT / "ssl/cert.pem", ROOT / "ssl/key.pem"
    tls = (
        dict(ssl_certfile=str(cert), ssl_keyfile=str(key))
        if port == 8443 and cert.exists() and key.exists()
        else {}
    )
    uvicorn.run(app, host="0.0.0.0", port=port, **tls)
