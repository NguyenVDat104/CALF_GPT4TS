"""Export and compare trained CALF models for CPU inference."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch

from forecasting import DEMO, ROOT, csv_hashes, evaluate, load_model, predict, runs
from markets import MARKETS


class Forecast(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, history):
        result = self.model(history)
        return result["outputs_time"], result["outputs_text"]


def export(model_id):
    if model_id == "BTC15_ori":
        source = ROOT / "datasets/custom/BTCUSDT_15m_calf.csv"
        destination = DEMO
        length = horizon = 96
    else:
        pair, interval, length, horizon, _ = MARKETS[model_id]
        source = ROOT / "datasets/demo" / f"{pair}_{interval}_calf.csv"
        destination = ROOT / "demo" / model_id
    hashes = csv_hashes(source.read_bytes())
    [(folder, meta)] = [
        (p, m) for p, m in runs(include_demo=False)
        if m["args"]["model_id"] == model_id and m["columns"] == ["close"]
        and m["args"]["data_path"] == source.name
        and m["args"]["backbone"] == "dinov3" and m["args"]["encoder"] == "pca"
        and m["args"]["seq_len"] == length and m["args"]["pred_len"] == horizon
        and m["sha256"] in hashes
    ]
    values = pd.read_csv(source)[["close"]].to_numpy(float)
    model = load_model(folder, (folder / "checkpoint.pth").stat().st_mtime_ns)
    keys = ("model_id", "data_path", "seq_len", "pred_len", "backbone", "encoder",
            "distill_loss", "feature_w", "dinov3_pretrained", "data", "task_name",
            "freq", "d_model", "window_stride", "train_epochs")
    demo = {k: meta[k] for k in ("columns", "mean", "scale")}
    demo["args"] = {k: meta["args"][k] for k in keys}
    demo["sha256"] = hashes[0]
    demo["runtime"] = "onnx"
    with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as work:
        work = Path(work)
        path = work / "model.onnx"
        torch.onnx.export(
            Forecast(model).eval(), torch.zeros(1, length, 1), str(path),
            input_names=["history"], output_names=["forecast", "teacher"],
            opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(str(path))
        demo["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        offsets = list(range(len(values) - int(len(values) * .2), len(values) - horizon + 1, horizon))
        offsets.extend([len(values) - horizon, len(values)])
        max_error = 0
        for i in range(0, len(offsets), 16):
            x = np.stack([values[j-length:j] for j in offsets[i:i+16]])
            for reference, output in zip(predict(folder, meta, x), predict(work, demo, x), strict=True):
                # The exported model accepts one window, as in the web API.
                # Allow up to 3 ppm plus one cent for float32 CPU reductions.
                np.testing.assert_allclose(output, reference, atol=.01, rtol=3e-6)
                max_error = max(max_error, float(np.max(abs(output - reference))))
        print(f"Maximum absolute error over {len(offsets)} windows: {max_error:.6f} USDT")
        evaluate(folder, meta, values)
        print(evaluate(work, demo, values))
        (work / "config.json").write_text(json.dumps(demo, indent=2) + "\n")
        destination.mkdir(parents=True, exist_ok=True)
        for file in ("model.onnx", "evaluation.json", "config.json"):
            shutil.copyfile(work / file, destination / file)


if __name__ == "__main__":
    (ROOT / "scratch").mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", action="store_true", help="Export the four additional markets")
    for name in (MARKETS if parser.parse_args().markets else ["BTC15_ori"]):
        export(name)
