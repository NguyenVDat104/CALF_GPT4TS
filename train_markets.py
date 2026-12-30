"""Train one independent, compact CALF/DINO model per additional demo series."""
import os
import subprocess
import sys
from pathlib import Path

from markets import MARKETS

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    (ROOT / "scratch").mkdir(exist_ok=True)
    for model_id, (pair, interval, length, horizon, stride) in MARKETS.items():
        options = dict(
            task_name="long_term_forecast", is_training=1, model_id=model_id,
            model="GPT4TS", data="custom", root_path="datasets/demo",
            data_path=f"{pair}_{interval}_calf.csv", target="close", features="S",
            freq=interval, seq_len=length, pred_len=horizon, label_len=0,
            backbone="dinov3", dinov3_pretrained=0, dinov3_layers=1, d_model=192,
            encoder="pca", distill_loss="cosine", batch_size=16, window_stride=stride,
            num_workers=0, train_epochs=3, use_gpu=0, log_fine_name="scratch/markets.log",
        )
        args = [item for k, v in options.items() for item in ("--" + k, str(v))]
        subprocess.run([sys.executable, "-u", "run.py", *args], cwd=ROOT, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3"})
