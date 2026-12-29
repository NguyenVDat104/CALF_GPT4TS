import server
from forecasting import runs
import os
import sys
import numpy as np
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from server import app, compute_metrics, run_calf_inference

client = TestClient(app)

# ==============================================================================
# NHÓM 1: AUTOMATION TESTS (3 TEST CASES - API & PIPELINE AUTOMATION)
# ==============================================================================


def test_tc01_automation_api_health_and_protocol():
    """
    [TC01 - Automation Test / API]
    Kiểm tra tính sẵn sàng, giao thức SSL và định danh framework tại /health & /api/status.
    """
    for endpoint in ["/health", "/api/status"]:
        response = client.get(endpoint)
        assert response.status_code == 200, (
            f"Endpoint {endpoint} failed with code {response.status_code}"
        )
        data = response.json()
        assert data.get("status") == "healthy"
        assert "CALF" in data.get("framework", "")
        assert "custom_dataset_dir" in data or "protocol" in data


def test_tc02_automation_dataset_catalog_discovery():
    """
    [TC02 - Automation Test / API]
    Kiểm tra khả năng tự động khám phá và đọc danh mục tập dữ liệu tại /api/datasets.
    """
    response = client.get("/api/datasets")
    assert response.status_code == 200
    data = response.json()
    assert "datasets" in data
    assert isinstance(data["datasets"], list)
    assert len(data["datasets"]) > 0, "Dataset list should not be empty"

    # Validate schema of each dataset item
    first_item = data["datasets"][0]
    required_keys = {"id", "name", "type", "size", "variables", "default_var"}
    assert required_keys.issubset(first_item.keys()), (
        f"Missing keys in dataset schema: {required_keys - set(first_item.keys())}"
    )
    assert isinstance(first_item["variables"], list)


def test_tc05_ai_metric_consistency_mathematical_axioms():
    """
    [TC05 - AI Test / System]
    Kiểm tra tính đúng đắn của các tiên đề toán học cho hàm compute_metrics:
    - Tiên đề 1: RMSE >= MAE >= 0 (theo bất đẳng thức Jensen / Cauchy-Schwarz)
    - Tiên đề 2: 0% <= MDA <= 100%
    - Tiên đề 3: Khi sai số = 0 -> MAE = RMSE = 0, MAPE = 0%
    """
    # Scenario A: Synthetic non-trivial series
    gt = np.array([100.0, 102.0, 101.5, 105.0, 108.0, 107.0, 110.0])
    pred = np.array([99.0, 103.0, 100.5, 104.0, 109.5, 106.0, 111.0])

    metrics = compute_metrics(gt, pred)
    mae = metrics["mae"]
    rmse = metrics["rmse"]
    mda_val = float(metrics["mda"])

    assert mae >= 0.0, "MAE must be non-negative"
    assert rmse >= mae, f"Mathematical violation: RMSE ({rmse}) must be >= MAE ({mae})"
    assert 0.0 <= mda_val <= 100.0, f"MDA ({mda_val}) must be bounded in [0%, 100%]"

    # Scenario B: Perfect prediction (Zero residual axiom)
    perfect_metrics = compute_metrics(gt, gt)
    assert perfect_metrics["mae"] == 0.0
    assert perfect_metrics["rmse"] == 0.0
    assert float(perfect_metrics["mape"]) == 0.0


def test_missing_data_is_not_fabricated():
    assert (
        client.post("/api/forecast", json={"dataset": "missing.csv"}).status_code == 404
    )
    assert client.post("/api/forecast", json={"variable": "absent"}).status_code == 422


def test_unavailable_checkpoint():
    assert (
        client.post("/api/forecast", json={"checkpoint": "missing"}).status_code == 409
    )


def test_future_has_no_scores():
    out = client.post(
        "/api/forecast", json={"mode": "future", "backbone": "naive"}
    ).json()["data"]
    assert out["metrics"] is None and out["ground_truth"] is None
    assert len(out["prediction"]) == 96
    assert out["timestamps"][0] > client.get("/api/series").json()["dates"][-1]


def test_naive_uses_last_history_point():
    actual = client.get("/api/series").json()["values"]
    out = client.post("/api/forecast", json={"backbone": "naive"}).json()["data"]
    assert out["prediction"] == [actual[-97]] * 96
    assert out["ground_truth"] == actual[-96:]


def test_no_invented_direction():
    assert compute_metrics(np.array([1.0]), np.array([1.0]))["mda"] is None


def test_inference_error_isolated():
    with patch("server.run_calf_inference", side_effect=RuntimeError("private")):
        response = client.post("/api/forecast", json={})
        assert response.status_code == 503 and "private" not in response.text
    assert client.get("/health").status_code == 200


def test_checkpoint_no_target_leakage():
    df, digest = server.read_frame(server.DEFAULT)
    req = server.ForecastRequest()
    if not any(
        m["sha256"] == digest
        and m["args"]["backbone"] == "dinov3"
        and m["args"]["pred_len"] == m["args"]["seq_len"] == 96
        for _, m in runs()
    ):
        pytest.skip("Requires a local BTC checkpoint")
    before = run_calf_inference(req, df, digest)
    df.loc[df.index[-96:], "close"] += 10000
    after = run_calf_inference(req, df, digest)
    assert before["prediction"] == after["prediction"]
    assert before["teacher_guidance"] == after["teacher_guidance"]
    assert before["metrics"] != after["metrics"]
    df.loc[df.index[-192:-96], "close"] += 1000
    changed = run_calf_inference(req, df, digest)
    assert before["prediction"] != changed["prediction"]
    assert before["checkpoint"] and np.isfinite(before["prediction"]).all()
