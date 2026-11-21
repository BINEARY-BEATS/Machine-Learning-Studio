"""A1 — Standalone FastAPI service export, TestClient contract, top_factors sign, and PyQt6-free runtime."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_studio.core.evaluation.local_explain import top_factors
from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.serving.export_api import export_service
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.transforms.timeseries import CalendarFeatures, LagFeatures, RollingStats


def _train_and_register_classifier(tmp_path: Path) -> tuple[ModelRegistry, str]:
    rng = np.random.default_rng(12)
    n = 160
    age = rng.uniform(20, 70, size=n)
    city = rng.choice(["Lahore", "Karachi"], size=n)
    score = 0.08 * (age - 45.0) + np.where(city == "Lahore", 1.2, -1.2)
    target = np.where(score > 0, "yes", "no")
    df = pd.DataFrame({"age": age, "city": city, "churn": target})
    cfg = TrainingConfig(
        task=TaskType.CLASSIFICATION,
        model_id="logistic_regression",
        target_column="churn",
        feature_columns=["age", "city"],
        random_state=12,
    )
    res = Trainer().train(df, cfg)
    reg = ModelRegistry(tmp_path / "registry")
    mv = reg.register(res, name="ChurnClassifier")
    return reg, mv.model_id


def _load_service_module(service_dir: Path, name: str = "exported_service_app"):
    spec = importlib.util.spec_from_file_location(name, service_dir / "app.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_top_factors_sign_test(tmp_path: Path):
    rng = np.random.default_rng(5)
    n = 150
    x_pos = rng.normal(10.0, 2.0, size=n)
    x_neg = rng.normal(10.0, 2.0, size=n)
    y = 5.0 * x_pos - 4.0 * x_neg + rng.normal(0.0, 0.1, size=n)
    df = pd.DataFrame({"x_pos": x_pos, "x_neg": x_neg, "y": y})
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="linear_regression",
        target_column="y",
        feature_columns=["x_pos", "x_neg"],
    )
    res = Trainer().train(df, cfg)
    reg = ModelRegistry(tmp_path / "reg_models")
    mv = reg.register(res, name="LinearSign")
    pipe = reg.load_pipeline(mv.model_id)

    # Row with x_pos well above median (10) and x_neg well above median (10):
    # x_pos impact must be POSITIVE (> 0); x_neg impact must be NEGATIVE (< 0).
    factors = {f["feature"]: f["impact"] for f in top_factors(pipe, {"x_pos": 20.0, "x_neg": 20.0}, k=5)}
    assert factors["x_pos"] > 10.0
    assert factors["x_neg"] < -10.0


def test_export_service_endpoints_and_contract(tmp_path: Path):
    from fastapi.testclient import TestClient

    reg, model_id = _train_and_register_classifier(tmp_path)
    service_dir = tmp_path / "service"
    info = export_service(model_id, reg, service_dir, api_key="secret-test-key")
    assert (service_dir / "app.py").exists()
    assert (service_dir / "model" / "pipeline.joblib").exists()
    assert (service_dir / "model" / "metadata.json").exists()
    assert (service_dir / "model" / "schema.json").exists()
    assert (service_dir / "requirements.txt").exists()
    assert (service_dir / "Dockerfile").exists()
    assert (service_dir / "README.md").exists()
    assert (service_dir / ".env.example").exists()

    mod = _load_service_module(service_dir, "exported_clf_app")
    client = TestClient(mod.app)
    headers = {"X-API-Key": info["api_key"]}

    # 1. /health works without auth
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["model"]["task"] == "CLASSIFICATION"

    # 2. Missing or bad key -> 401
    assert client.get("/schema").status_code == 401
    assert client.post("/predict", json={"features": {"age": 50, "city": "Lahore"}}).status_code == 401

    # 3. /schema with valid key
    r_schema = client.get("/schema", headers=headers)
    assert r_schema.status_code == 200
    schema = r_schema.json()
    assert schema["task"] == "CLASSIFICATION"
    assert schema["target"] == "churn"
    assert set(schema["target_classes"]) == {"no", "yes"}
    feat_names = {f["name"] for f in schema["features"]}
    assert feat_names == {"age", "city"}

    # 4. /predict valid + explain + unseen category warning
    r_pred = client.post(
        "/predict",
        headers=headers,
        json={"features": {"age": 60, "city": "Multan"}, "explain": True},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["prediction"] in ("yes", "no")
    assert set(body["probabilities"].keys()) == {"no", "yes"}
    assert len(body["top_factors"]) == 2
    assert any("Multan" in w for w in body["warnings"])

    # 5. /predict invalid input -> 422 {"errors":[{"field","message"}]}
    r_bad = client.post(
        "/predict",
        headers=headers,
        json={"features": {"age": "not-a-number", "city": "Lahore"}},
    )
    assert r_bad.status_code == 422
    errs = r_bad.json()["errors"]
    assert any(e["field"] == "age" for e in errs)

    # 6. /predict/batch valid and >1000 rows limit -> 422
    r_batch = client.post(
        "/predict/batch",
        headers=headers,
        json={"rows": [{"age": 30, "city": "Karachi"}, {"age": 62, "city": "Lahore"}]},
    )
    assert r_batch.status_code == 200
    assert len(r_batch.json()["predictions"]) == 2

    r_too_many = client.post(
        "/predict/batch",
        headers=headers,
        json={"rows": [{"age": 30, "city": "Karachi"}] * 1001},
    )
    assert r_too_many.status_code == 422

    # 7. /forecast on a non-TIME_SERIES model -> 404
    assert client.post("/forecast", headers=headers, json={"horizon": 7}).status_code == 404


def test_export_service_forecast_endpoint(tmp_path: Path):
    from fastapi.testclient import TestClient

    n = 100
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    idx = np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            "date": dates,
            "promo": ((idx % 7) == 0).astype(float),
            "sales": 100.0 + 0.5 * idx + 12.0 * np.sin(2 * np.pi * idx / 7.0),
        }
    )
    pipe = Pipeline(
        [
            CalendarFeatures(column="date"),
            LagFeatures(columns=["sales"], lags=[1, 7]),
            RollingStats(columns=["sales"], windows=[7], stats=["mean"]),
        ]
    )
    cfg = TrainingConfig(
        task=TaskType.TIME_SERIES,
        model_id="ridge",
        target_column="sales",
        feature_columns=["promo"],
        time_column="date",
        is_time_series=True,
        horizon=7,
    )
    res = Trainer().train(df, cfg, preprocessing=pipe)
    reg = ModelRegistry(tmp_path / "ts_reg")
    mv = reg.register(res, name="SalesTS")
    srv_dir = tmp_path / "ts_service"
    export_service(mv.model_id, reg, srv_dir, api_key="ts-key")

    mod = _load_service_module(srv_dir, "exported_ts_app")
    client = TestClient(mod.app)
    r_fc = client.post("/forecast", headers={"X-API-Key": "ts-key"}, json={"horizon": 5})
    assert r_fc.status_code == 200
    pts = r_fc.json()["points"]
    assert len(pts) == 5
    assert {"ts", "yhat", "lo", "hi"}.issubset(pts[0].keys())


@pytest.mark.slow
def test_exported_service_runs_without_pyqt6(tmp_path: Path):
    """Run the exported service in an isolated subprocess that blocks PyQt6 and only imports from service_dir."""
    reg, model_id = _train_and_register_classifier(tmp_path)
    service_dir = tmp_path / "isolated_service"
    export_service(model_id, reg, service_dir, api_key="iso-key")

    code = (
        "import builtins, sys\n"
        "real_import = builtins.__import__\n"
        "def guard(name, *a, **kw):\n"
        "    if name == 'PyQt6' or name.startswith('PyQt6.'):\n"
        "        raise ImportError('PyQt6 blocked in isolated service test')\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = guard\n"
        "from fastapi.testclient import TestClient\n"
        "import app as srv\n"
        "assert srv.PIPELINE.__class__.__module__.startswith('ml_studio.')\n"
        "c = TestClient(srv.app)\n"
        "r = c.post('/predict', headers={'X-API-Key': 'iso-key'}, json={'features': {'age': 42, 'city': 'Lahore'}, 'explain': True})\n"
        "assert r.status_code == 200, r.text\n"
        "assert r.json()['prediction'] in ('yes', 'no')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(service_dir),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
