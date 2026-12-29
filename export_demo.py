"""Export the trained BTC model for CPU inference. Run from the project root."""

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


class Forecast(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, history):
        result = self.model(history)
        return result["outputs_time"], result["outputs_text"]


def export():
    raw = (ROOT / "datasets/custom/BTCUSDT_15m_calf.csv").read_bytes()
    hashes = csv_hashes(raw)
    [(folder, meta)] = [
        (p, m) for p, m in runs(include_demo=False)
        if m["args"]["model_id"] == "BTC15_ori" and m["columns"] == ["close"]
        and m["args"]["backbone"] == "dinov3" and m["args"]["encoder"] == "pca"
        and m["args"]["seq_len"] == m["args"]["pred_len"] == 96
        and m["sha256"] in hashes
    ]
    values = pd.read_csv(ROOT / "datasets/custom/BTCUSDT_15m_calf.csv")[["close"]].to_numpy(float)
    model = load_model(folder, (folder / "checkpoint.pth").stat().st_mtime_ns)
    keys = ("model_id", "data_path", "seq_len", "pred_len", "backbone", "encoder",
            "distill_loss", "feature_w", "dinov3_pretrained", "data", "task_name")
    demo = {k: meta[k] for k in ("columns", "mean", "scale")}
    demo["args"] = {k: meta["args"][k] for k in keys}
    demo["sha256"] = hashes[0]
    demo["runtime"] = "onnx"
    with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as work:
        work = Path(work)
        path = work / "model.onnx"
        torch.onnx.export(
            Forecast(model).eval(), torch.zeros(1, 96, 1), str(path),
            input_names=["history"], output_names=["forecast", "teacher"],
            opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(str(path))
        demo["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        offsets = list(range(len(values) - int(len(values) * .2), len(values) - 95, 96))
        offsets.extend([len(values) - 96, len(values)])
        max_error = 0
        for i in range(0, len(offsets), 16):
            x = np.stack([values[j-96:j] for j in offsets[i:i+16]])
            for reference, output in zip(predict(folder, meta, x), predict(work, demo, x)):
                # Float32 reductions vary by batch size and CPU backend.
                np.testing.assert_allclose(output, reference, atol=.01, rtol=1e-6)
                max_error = max(max_error, float(np.max(abs(output - reference))))
        print(f"Maximum absolute error over {len(offsets)} windows: {max_error:.6f} USDT")
        print(evaluate(work, demo, values))
        (work / "config.json").write_text(json.dumps(demo, indent=2) + "\n")
        DEMO.mkdir(parents=True, exist_ok=True)
        for file in ("model.onnx", "evaluation.json", "config.json"):
            shutil.copyfile(work / file, DEMO / file)


if __name__ == "__main__":
    (ROOT / "scratch").mkdir(exist_ok=True)
    export()
