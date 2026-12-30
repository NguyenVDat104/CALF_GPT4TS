"""Public demo series in dashboard order. Lengths are in candles."""
from typing import NamedTuple


class Market(NamedTuple):
    pair: str
    interval: str
    length: int
    horizon: int
    stride: int

    @property
    def filename(self):
        return f"{self.pair}_{self.interval}_calf.csv"


DEFAULT = "BTCUSDT_15m_calf.csv"
MARKETS = {
    "BTC_1h": Market("BTCUSDT", "1h", 96, 24, 24),
    "BTC_4h": Market("BTCUSDT", "4h", 42, 6, 6),
    "BTC_1d": Market("BTCUSDT", "1d", 28, 7, 1),
    "ETH_1h": Market("ETHUSDT", "1h", 96, 24, 24),
}
BY_FILE = {
    DEFAULT: Market("BTCUSDT", "15m", 96, 96, 96),
    **{m.filename: m for m in MARKETS.values()},
}
