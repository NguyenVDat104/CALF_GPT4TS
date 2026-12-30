"""Build complete UTC candles for the four additional demo markets."""
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "datasets"
OUT = DATA / "demo"
START, END = "2024-01-01", "2026-01-01"
AGG = dict(open="first", high="max", low="min", close="last", volume="sum",
           quote_volume="sum", number_of_trades="sum")


def eth_month(month):
    name = f"ETHUSDT-1h-{month}"
    url = f"https://data.binance.vision/data/spot/monthly/klines/ETHUSDT/1h/{name}.zip"
    with urlopen(url, timeout=45) as response:
        data = response.read()
    with urlopen(url + ".CHECKSUM", timeout=30) as response:
        if hashlib.sha256(data).hexdigest() != response.read().decode().split()[0]:
            raise ValueError(f"Checksum mismatch: {month}")
    with ZipFile(io.BytesIO(data)) as archive:
        rows = csv.reader(io.TextIOWrapper(archive.open(name + ".csv"), encoding="ascii"))
        frame = pd.DataFrame([[r[i] for i in (0, 1, 2, 3, 4, 5, 7, 8)] for r in rows],
                             columns=["date", *AGG])
    frame["date"] = pd.to_datetime(frame.date.astype("int64"), unit="us" if month >= "2025-01" else "ms")
    return frame.set_index("date").apply(pd.to_numeric)


def save(pair, interval, frame):
    index = pd.date_range(START, END, freq=interval, inclusive="left")
    if not index.equals(frame.index) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Missing or invalid candles: {pair} {interval}")
    if ((frame.high < frame[["open", "close"]].max(axis=1)) |
            (frame.low > frame[["open", "close"]].min(axis=1)) |
            (frame.low <= 0) | (frame.volume < 0)).any():
        raise ValueError(f"Invalid OHLC: {pair} {interval}")
    path = OUT / f"{pair}_{interval}_calf.csv"
    content = frame.to_csv(index_label="date", date_format="%Y-%m-%d %H:%M:%S",
                           lineterminator="\n", float_format="%.8f").encode()
    if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != content:
        raise ValueError(f"Existing data changed: {path}")
    path.write_bytes(content)
    print(path.name, len(frame), frame.index[0], frame.index[-1], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    btc = pd.read_csv(DATA / "custom/BTCUSDT_15m_calf.csv", index_col="date", parse_dates=True)
    btc = btc.loc[(btc.index >= START) & (btc.index < END)]
    if not btc.index.equals(pd.date_range(START, END, freq="15min", inclusive="left")):
        raise ValueError("Incomplete 15-minute history")
    for interval in ("1h", "4h", "1d"):
        bars = btc.resample(interval).agg(AGG)
        original = DATA / f"expanded/BTCUSDT_{interval}_calf.csv"
        if original.exists():
            local = pd.read_csv(original, index_col="date", parse_dates=True)
            np.testing.assert_allclose(bars.close, local.loc[bars.index, "close"], atol=1e-8, rtol=0)
        save("BTCUSDT", interval, bars)
    months = pd.period_range("2024-01", "2025-12", freq="M")
    save("ETHUSDT", "1h", pd.concat([eth_month(str(m)) for m in months]))
