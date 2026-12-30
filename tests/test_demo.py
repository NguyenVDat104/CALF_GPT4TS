import hashlib
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient

import forecasting
import server
from markets import MARKETS


def test_csv_identity():
    lf = b"date,close\n2026-01-01,123\n"
    crlf = lf.replace(b"\n", b"\r\n")
    assert forecasting.csv_hashes(lf)[0] == forecasting.csv_hashes(crlf)[0]
    assert hashlib.sha256(crlf).hexdigest() in forecasting.csv_hashes(lf)
    assert not set(forecasting.csv_hashes(lf)) & set(forecasting.csv_hashes(lf.replace(b"123", b"124")))


@pytest.fixture
def demo(monkeypatch, tmp_path):
    # Mimic a clean checkout on Linux without local training artifacts.
    monkeypatch.setattr(forecasting, "CHECKPOINTS", tmp_path / "missing")
    path = server.CUSTOM_DATASETS_DIR / server.DEFAULT
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    folder = tmp_path / "demo"
    folder.mkdir()
    for market in MARKETS.values():
        shutil.copyfile(forecasting.ROOT / "datasets/demo" / market.filename, folder / market.filename)
    return TestClient(server.app)


@pytest.mark.skipif(not (forecasting.DEMO / "model.onnx").is_file(), reason="Requires ONNX bundle")
def test_onnx_demo(demo):
    series = demo.get("/api/series").json()
    assert series["recording"] is None
    assert series["count"] == 70177
    [model] = series["models"]
    assert model["runtime"] == "onnx"
    assert model["evaluation"]["test_windows"] == 146
    assert model["evaluation"]["variables"]["close"]["calf"]["mae"] == pytest.approx(1054.22, abs=.01)
    for mode, expected in (("backtest", 88611.79), ("future", 87740.75)):
        response = demo.post("/api/forecast", json={"mode": mode, "checkpoint": model["id"]})
        assert response.status_code == 200, response.text
        result = response.json()["data"]
        assert result["runtime"] == "onnx" and result["checkpoint"] == model["id"]
        assert len(result["prediction"]) == len(result["teacher_guidance"]) == 96
        assert result["prediction"][0] == pytest.approx(expected, abs=.1)
        assert np.ptp(result["prediction"]) > 1
        assert result["margin"] > 0
        if mode == "backtest":
            assert result["ground_truth"] == series["values"][-96:]
            assert result["metrics"]["mae"] == pytest.approx(419.39, abs=.1)
        else:
            assert result["metrics"] is None and result["ground_truth"] is None
            assert result["timestamps"][0] == "2026-01-01 00:15:00"


def test_demo_rejects_changed_data(demo):
    path = server.CUSTOM_DATASETS_DIR / server.DEFAULT
    path.write_bytes(path.read_bytes().replace(b"42488.0,", b"42489.0,", 1))
    assert demo.get("/api/series").json()["models"] == []
    assert demo.get("/api/series").json()["recording"] is None
    assert demo.post("/api/forecast", json={}).status_code == 409
    assert demo.post("/api/forecast", json={"backbone": "naive"}).status_code == 200


def test_report_is_not_live_inference(demo, monkeypatch, tmp_path):
    monkeypatch.setattr(forecasting, "DEMO", tmp_path / "no-weights")
    series = demo.get("/api/series").json()
    assert not series["models"]
    saved = series["recording"]
    assert saved["evaluation"]["test_windows"] == 146
    assert saved["backtest"]["ground_truth"] == series["values"][-96:]
    assert saved["backtest"]["metrics"]["mae"] == pytest.approx(419.39, abs=.1)
    assert saved["future"]["ground_truth"] is None
    for mode in ("backtest", "future"):
        assert saved[mode]["runtime"] == "recorded"
        assert len(saved[mode]["prediction"]) == 96
        assert demo.post("/api/forecast", json={"mode": mode}).status_code == 409
    assert demo.get("/api/series?variable=open").json()["recording"] is None


def test_market_catalog(demo):
    catalog = demo.get("/api/datasets").json()["datasets"]
    assert [d["id"] for d in catalog] == list(server.BY_FILE)
    assert [d["interval"] for d in catalog] == ["15m", "1h", "4h", "1d", "1h"]
    assert all(d["default_var"] == "close" for d in catalog)


@pytest.mark.parametrize("model_id,market", MARKETS.items())
def test_market_forecast(demo, model_id, market):
    req = {"dataset": market.filename}
    series = demo.get("/api/series", params=req).json()
    assert series["count"] == {"1h": 17544, "4h": 4386, "1d": 731}[market.interval]
    [model] = series["models"]
    assert model["runtime"] == "onnx" and model["id"] == model_id
    assert (model["seq_len"], model["pred_len"]) == (market.length, market.horizon)
    assert model["evaluation"]["test_windows"] == int(series["count"] * .2) // market.horizon
    assert not series["recording"]
    for mode in ("backtest", "future"):
        response = demo.post("/api/forecast", json={**req, "mode": mode})
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["checkpoint"] == model_id and data["runtime"] == "onnx"
        assert len(data["prediction"]) == len(data["teacher_guidance"]) == market.horizon
        assert np.ptp(data["prediction"]) > 0
        assert data["margin"] > 0
        if mode == "backtest":
            assert data["ground_truth"] == series["values"][-market.horizon:]
            assert data["timestamps"] == series["dates"][-market.horizon:]
            assert np.isfinite(data["metrics"]["mae"])
        else:
            assert data["metrics"] is None and data["ground_truth"] is None
            assert data["timestamps"][0].startswith("2026-01-01")
    for bad in ({"checkpoint": "BTC15_ori"}, {"pred_len": 96}, {"variable": "open"}):
        assert demo.post("/api/forecast", json={**req, **bad}).status_code == 409
    assert not demo.get("/api/series", params={**req, "variable": "volume"}).json()["models"]
