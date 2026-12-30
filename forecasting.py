"""Load trusted local CALF runs and forecast from history only."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from threading import Lock

import numpy as np

from markets import MARKETS

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
DEMO = Path(os.environ.get("CALF_DEMO_DIR", ROOT / "demo" / "BTC15_ori"))
INFERENCE_LOCK = Lock()


def csv_hashes(raw):
    """LF for new runs, plus legacy CRLF and exact-byte identities."""
    lf = raw.replace(b"\r\n", b"\n")
    return tuple(hashlib.sha256(data).hexdigest() for data in
                 (lf, lf.replace(b"\n", b"\r\n"), raw))


def runs(include_demo=True):
    for config in sorted(CHECKPOINTS.glob("*/config.json")):
        if not (config.parent / "checkpoint.pth").is_file():
            continue
        try:
            meta = json.loads(config.read_text())
            args = meta["args"]
            if args["task_name"] != "long_term_forecast" or args["data"] != "custom":
                continue
            if args["backbone"] == "dinov3" and args["dinov3_pretrained"]:
                continue
            yield config.parent, meta
        except (OSError, ValueError, KeyError):
            continue
    if include_demo:
        for folder in [DEMO, *(ROOT / "demo" / name for name in MARKETS)]:
            if (folder / "model.onnx").is_file():
                yield folder, json.loads((folder / "config.json").read_text())


@lru_cache(maxsize=1)
def load_onnx(path, expected_digest, version):
    import onnxruntime as ort

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest:
        raise RuntimeError("Invalid demo model")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.add_session_config_entry("session.disable_prepacking", "1")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def load_model(directory, version):
    import torch
    from models.GPT4TS import Model

    args = SimpleNamespace(
        **json.loads((directory / "config.json").read_text())["args"]
    )
    args.word_embedding_path = str(ROOT / Path(args.word_embedding_path))
    model = Model(args, torch.device("cpu"))
    state = torch.load(
        directory / "checkpoint.pth", map_location="cpu", weights_only=True
    )
    if args.use_multi_gpu and args.use_gpu:
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def predict(directory, meta, history):
    mean = np.asarray(meta["mean"])
    scale = np.asarray(meta["scale"])
    x = np.asarray((history - mean) / scale, dtype=np.float32)
    if meta.get("runtime") == "onnx":
        path = directory / "model.onnx"
        with INFERENCE_LOCK:
            session = load_onnx(path, meta["model_sha256"], path.stat().st_mtime_ns)
            outputs = [session.run(None, {"history": row[None]}) for row in x]
        pred, teacher = (np.concatenate(batch) * scale + mean for batch in zip(*outputs))
        if not np.isfinite(pred).all() or not np.isfinite(teacher).all():
            raise ValueError("Non-finite demo output")
        return pred, teacher

    import torch

    with INFERENCE_LOCK, torch.inference_mode():
        model = load_model(directory, (directory / "checkpoint.pth").stat().st_mtime_ns)
        out = model(torch.from_numpy(x))
        pred = out["outputs_time"].numpy() * scale + mean
        teacher = out.get("outputs_text")
        if teacher is not None:
            teacher = teacher.numpy() * scale + mean
        if not np.isfinite(pred).all() or (
            teacher is not None and not np.isfinite(teacher).all()
        ):
            raise ValueError("Non-finite model output")
        return pred, teacher


def compute_metrics(actual, pred):
    diff = actual - pred
    valid = actual != 0
    return dict(
        mae=float(np.abs(diff).mean()),
        rmse=float(np.sqrt(np.mean(diff**2))),
        mape=float(np.abs(diff[valid] / actual[valid]).mean() * 100)
        if valid.any()
        else None,
        mda=float(100 * np.mean(np.sign(np.diff(actual)) == np.sign(np.diff(pred))))
        if actual.shape[-1] > 1
        else None,
    )


def evaluate(directory, meta, values):
    """Non-overlapping validation and test windows on the original custom split."""
    args = meta["args"]
    length, horizon = args["seq_len"], args["pred_len"]
    n = len(values)
    split = n - int(n * 0.2)
    report = {}
    for name, start, end in (("validation", int(n * 0.7), split), ("test", split, n)):
        starts = range(start, end - horizon + 1, horizon)
        if not starts:
            raise ValueError("Insufficient evaluation data")
        forecasts = []
        for offset in range(0, len(starts), 16):
            batch = np.stack(
                [values[i - length : i] for i in starts[offset : offset + 16]]
            )
            forecasts.append(predict(directory, meta, batch)[0])
        pred = np.concatenate(forecasts)
        actual = np.stack([values[i : i + horizon] for i in starts])
        if name == "validation":
            report["margin"] = np.quantile(
                abs(actual - pred), 0.95, axis=(0, 1)
            ).tolist()
            report["validation_windows"] = len(starts)
        else:
            report["test_windows"] = len(starts)
            for j, col in enumerate(meta["columns"]):
                truth = actual[:, :, j]
                baseline = np.broadcast_to(
                    values[np.array(starts) - 1, j, None], truth.shape
                )
                report.setdefault("variables", {})[col] = {
                    "calf": compute_metrics(truth, pred[:, :, j]),
                    "naive": compute_metrics(truth, baseline),
                    "coverage": float(
                        (abs(truth - pred[:, :, j]) <= report["margin"][j]).mean()
                    ),
                }
    (directory / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import pandas as pd

    for directory, meta in runs(include_demo=False):
        args = meta["args"]
        path = Path(args["root_path"], args["data_path"])
        if meta["sha256"] not in csv_hashes(path.read_bytes()):
            raise ValueError("Dataset changed since training")
        print(
            evaluate(
                directory, meta, pd.read_csv(path)[meta["columns"]].to_numpy(float)
            )
        )
