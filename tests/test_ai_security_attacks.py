import os
import sys
import io
import concurrent.futures
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from server import app
import server

client = TestClient(app)

# ==============================================================================
# ATK01: ADVERSARIAL EVASION ATTACK (HIGH-FREQUENCY NOISE INJECTION)
# ==============================================================================


def test_atk01_adversarial_evasion_noise_robustness():
    # 1. Baseline Clean Forecast
    clean_payload = {
        "dataset": "BTCUSDT_15m_calf.csv",
        "variable": "close",
        "seq_len": 96,
        "pred_len": 96,
        "backbone": "naive",
    }
    clean_resp = client.post("/api/forecast", json=clean_payload)
    assert clean_resp.status_code == 200
    clean_pred = np.array(clean_resp.json()["data"]["prediction"])

    # 2. Upload Adversarial Perturbed Series
    # Generate series with injected adversarial gaussian noise
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=500, freq="15min")
    base_signal = np.sin(np.linspace(0, 20, 500)) * 500 + 50000
    adv_noise = np.random.normal(0, 150, 500)  # Adversarial perturbation
    adv_df = pd.DataFrame({"date": dates, "close": base_signal + adv_noise})

    csv_buffer = io.BytesIO()
    adv_df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)

    files = {"file": ("adv_evasion_input.csv", csv_buffer, "text/csv")}
    up_resp = client.post("/api/upload_dataset", files=files)
    assert up_resp.status_code == 200

    # 3. Test Forecast on Adversarial Input
    adv_payload = {
        "dataset": "adv_evasion_input.csv",
        "variable": "close",
        "seq_len": 96,
        "pred_len": 96,
        "backbone": "naive",
    }
    adv_resp = client.post("/api/forecast", json=adv_payload)
    assert adv_resp.status_code == 200
    adv_pred = np.array(adv_resp.json()["data"]["prediction"])

    # Defense Verification: Output remains continuous, no NaN, and bounded
    assert not np.isnan(adv_pred).any()
    assert not np.isinf(adv_pred).any()
    # Relative variance remains controlled
    assert np.std(adv_pred) < np.std(base_signal) * 3.0, (
        "Model amplified adversarial noise unsafely"
    )


def test_atk02_data_poisoning_extreme_outlier_injection():
    poisoned_csv = (
        "date,close\n"
        "2026-01-01 00:00:00,50000.0\n"
        "2026-01-01 00:15:00,1000000000000.0\n"  # Extreme Spike (10^12)
        "2026-01-01 00:30:00,-1000000000000.0\n"  # Extreme Drop (-10^12)
        "2026-01-01 00:45:00,NaN\n"  # Poisoned NaN
        "2026-01-01 01:00:00,50100.0\n"
    )
    # Add sufficient rows to meet minimum sequence requirements
    for i in range(250):
        poisoned_csv += f"2026-01-01 {i // 60:02d}:{i % 60:02d}:00,50000.0\n"

    files = {
        "file": (
            "poisoned_dataset.csv",
            io.BytesIO(poisoned_csv.encode("utf-8")),
            "text/csv",
        )
    }
    up_resp = client.post("/api/upload_dataset", files=files)
    assert up_resp.status_code == 422


def test_atk03_algorithmic_dos_memory_exhaustion():
    giant_payload = {
        "dataset": "BTCUSDT_15m_calf.csv",
        "variable": "close",
        "seq_len": 2000000,  # 2 Million steps (Memory Bomb)
        "pred_len": 1000000,
    }
    resp = client.post("/api/forecast", json=giant_payload)
    # Defense Verification: Must be rejected with HTTP 422 Unprocessable Entity
    assert resp.status_code == 422, (
        f"Server failed to block memory bomb! Returned {resp.status_code}"
    )
    error_info = resp.json()["detail"][0]
    assert "seq_len" in str(error_info) or "pred_len" in str(error_info)


def test_atk04_malicious_path_traversal_upload():
    malicious_filenames = [
        "../../etc/passwd.csv",
        "..\\..\\windows\\system32\\calc.csv",
        "....//....//secret_keys.csv",
    ]
    csv_bytes = (
        "date,val\n" + "".join(f"2026-01-{i:02},100\n" for i in range(1, 20))
    ).encode()

    for bad_name in malicious_filenames:
        files = {"file": (bad_name, io.BytesIO(csv_bytes), "text/csv")}
        resp = client.post("/api/upload_dataset", files=files)
        assert resp.status_code == 200
        saved_name = resp.json()["filename"]

        # Defense Verification: Path traversal characters must be stripped
        assert ".." not in saved_name
        assert "/" not in saved_name
        assert "\\" not in saved_name
        # Target file must reside strictly inside server.CUSTOM_DATASETS_DIR
        actual_path = os.path.join(server.CUSTOM_DATASETS_DIR, saved_name)
        assert os.path.dirname(os.path.abspath(actual_path)) == os.path.abspath(
            server.CUSTOM_DATASETS_DIR
        )


def test_atk05_csv_formula_command_injection():
    malicious_csv = (
        "date,formula_col,metric\n"
        "2026-01-01,=cmd|' /C calc'!A0,100\n"
        "2026-01-02,@SUM(1+1)*cmd|' /C notepad'!A0,200\n"
        "2026-01-03,-cmd|' /C whoami'!A0,300\n"
        "2026-01-04,+cmd|' /C powershell'!A0,400\n"
    )
    malicious_csv += "".join(f"2026-01-{i:02},1,100\n" for i in range(5, 21))
    files = {
        "file": (
            "formula_injection_test.csv",
            io.BytesIO(malicious_csv.encode("utf-8")),
            "text/csv",
        )
    }
    resp = client.post("/api/upload_dataset", files=files)
    assert resp.status_code == 422


def test_atk06_zero_variance_flatline_division_by_zero():
    flatline_dates = pd.date_range("2024-01-01", periods=300, freq="15min")
    flatline_df = pd.DataFrame({"date": flatline_dates, "flat_val": [100.0] * 300})

    csv_buf = io.BytesIO()
    flatline_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    files = {"file": ("flatline_singularity.csv", csv_buf, "text/csv")}
    up_resp = client.post("/api/upload_dataset", files=files)
    assert up_resp.status_code == 200

    payload = {
        "dataset": "flatline_singularity.csv",
        "variable": "flat_val",
        "seq_len": 48,
        "backbone": "naive",
        "pred_len": 24,
    }
    resp = client.post("/api/forecast", json=payload)
    # Defense Verification: Server gracefully handles zero variance without ZeroDivisionError
    assert resp.status_code == 200
    pred = resp.json()["data"]["prediction"]
    assert not any(np.isnan(pred)), "Flatline input caused NaN in predictions"
    assert not any(np.isinf(pred)), "Flatline input caused Inf in predictions"


def test_atk07_model_stealing_impulse_probing():
    # Create Dirac Impulse Series
    impulse_vals = np.zeros(250)
    impulse_vals[100] = 1000.0  # Delta spike
    impulse_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=250, freq="15min"),
            "impulse": impulse_vals,
        }
    )

    csv_buf = io.BytesIO()
    impulse_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    files = {"file": ("dirac_impulse_probe.csv", csv_buf, "text/csv")}
    client.post("/api/upload_dataset", files=files)

    payload = {
        "dataset": "dirac_impulse_probe.csv",
        "variable": "impulse",
        "seq_len": 48,
        "backbone": "naive",
        "pred_len": 24,
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    data = resp.json()["data"]

    # Defense Verification: Model internal weights are not leaked in raw format
    assert "weight_matrix" not in data
    assert "pca_components" not in data
    assert len(data["prediction"]) == len(data["ground_truth"])


def test_atk08_no_target_residuals_for_naive():
    data = client.post("/api/forecast", json={"backbone": "naive"}).json()["data"]
    assert data["margin"] is None


def test_atk09_schema_corruption_negative_window():
    corrupt_payloads = [
        {
            "dataset": "BTCUSDT_15m_calf.csv",
            "variable": "close",
            "seq_len": -50,
            "pred_len": 96,
        },
        {
            "dataset": "BTCUSDT_15m_calf.csv",
            "variable": "close",
            "seq_len": 96,
            "pred_len": -10,
        },
        {
            "dataset": "BTCUSDT_15m_calf.csv",
            "variable": "close",
            "seq_len": 0,
            "pred_len": 96,
        },
        {
            "dataset": "BTCUSDT_15m_calf.csv",
            "variable": "close",
            "seq_len": "ninety-six",
            "pred_len": 96,
        },
    ]

    for p in corrupt_payloads:
        resp = client.post("/api/forecast", json=p)
        # Defense Verification: Must return 422 Unprocessable Entity
        assert resp.status_code == 422, (
            f"Failed to reject corrupt payload {p}, got {resp.status_code}"
        )


def test_atk10_concurrency_race_condition():
    num_threads = 8
    target_filename = "concurrency_race_target.csv"

    def worker_upload(index):
        csv_data = f"date,close\n" + "".join(
            [
                f"2026-01-01 {i // 60:02d}:{i % 60:02d}:00,{50000 + index * 10}\n"
                for i in range(200)
            ]
        )
        files = {
            "file": (target_filename, io.BytesIO(csv_data.encode("utf-8")), "text/csv")
        }
        resp = client.post("/api/upload_dataset", files=files)
        return resp.status_code

    def worker_forecast(index):
        payload = {
            "dataset": target_filename,
            "variable": "close",
            "seq_len": 48,
            "backbone": "naive",
            "pred_len": 24,
        }
        resp = client.post("/api/forecast", json=payload)
        return resp.status_code

    # Seed file first
    worker_upload(0)

    # Execute concurrent reads and writes
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = []
        for i in range(num_threads):
            if i % 2 == 0:
                futures.append(executor.submit(worker_upload, i))
            else:
                futures.append(executor.submit(worker_forecast, i))

        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert sorted(results) == [200] * 4 + [409] * 4
