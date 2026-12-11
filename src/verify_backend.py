"""Verification tests for Stage 5 Flask backend API."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend_app import FEATURE_SCHEMA, create_app  # noqa: E402


def run_tests() -> None:
    app = create_app()
    client = app.test_client()

    # 1. /health
    r = client.get("/health")
    assert r.status_code == 200, r.data
    health = r.get_json()
    assert health["status"] == "ok"
    assert health["models_loaded"] == 9
    assert len(health["datasets_loaded"]) == 3
    print("PASS /health ->", health["models_loaded"], "models loaded")

    # 2. /api/schema
    r = client.get("/api/schema")
    assert r.status_code == 200
    schema = r.get_json()
    assert len(schema["features"]) == 21
    print("PASS /api/schema -> 21 features")

    # 3. /api/datasets & /api/models & SVG chart
    assert client.get("/api/datasets").status_code == 200
    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    assert "diabetes_012" in models_resp.get_json()["metrics"]
    chart_resp = client.get("/api/chart/model-comparison")
    assert chart_resp.status_code == 200
    assert b"<svg" in chart_resp.data
    print("PASS /api/datasets, /api/models, /api/chart/model-comparison")

    # 4. /api/analyze across all 3 datasets with sample profile
    sample_features = {f["name"]: f["default"] for f in FEATURE_SCHEMA}
    sample_features.update({"HighBP": 1, "HighChol": 1, "BMI": 33, "GenHlth": 4, "Age": 10})

    for ds in ["diabetes_binary", "diabetes_binary_5050split", "diabetes_012"]:
        resp = client.post(
            "/api/analyze",
            data=json.dumps({"dataset": ds, "algorithm": "all", "features": sample_features}),
            content_type="application/json",
        )
        assert resp.status_code == 200, f"{ds}: {resp.data}"
        body = resp.get_json()
        assert len(body["results"]) == 3
        for algo, res in body["results"].items():
            prob_sum = sum(res["class_probabilities"].values())
            assert 0.99 <= prob_sum <= 1.01, f"Probabilities did not sum to 1: {prob_sum}"
        print(f"PASS /api/analyze ({ds}) -> 3 algorithms returned valid probabilities")

    # 5. Validation error check (out-of-range BMI)
    bad_features = dict(sample_features)
    bad_features["BMI"] = 500
    bad_resp = client.post(
        "/api/analyze",
        data=json.dumps({"dataset": "diabetes_binary", "features": bad_features}),
        content_type="application/json",
    )
    assert bad_resp.status_code == 400
    print("PASS /api/analyze invalid input rejected with 400")


if __name__ == "__main__":
    run_tests()
