"""Save the two actual BTC forecast responses for a clearly labelled offline report."""

import json

import server


def record():
    _, hashes = server.read_frame(server.DEFAULT)
    model = next(m for m in server.series()["models"] if m["label"] == "BTC15_ori")
    if model["seq_len"] != 96 or model["pred_len"] != 96 or not model["evaluation"]:
        raise ValueError("Expected evaluated BTC15_ori with 96 input and output steps")
    report = dict(sha256=hashes[0], source=model["runtime"], evaluation=model["evaluation"])
    for mode in ("backtest", "future"):
        req = server.ForecastRequest(checkpoint=model["id"], mode=mode)
        data = server.forecast(req)["data"]
        if data["checkpoint"] != model["id"] or len(data["prediction"]) != 96:
            raise ValueError("Unexpected model response")
        data["runtime"] = "recorded"
        data["checkpoint"] = model["label"]
        report[mode] = data
    server.REPORT.parent.mkdir(exist_ok=True)
    server.REPORT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    record()
