"""Standalone FastAPI service for ML Studio model "$MODEL_NAME" ($MODEL_ID)."""

from __future__ import annotations

import hmac
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse

from ml_studio.core.evaluation.local_explain import top_factors

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
PIPELINE = joblib.load(MODEL_DIR / "pipeline.joblib")
METADATA = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((MODEL_DIR / "schema.json").read_text(encoding="utf-8"))

DEFAULT_KEY = "$DEFAULT_API_KEY"
RATE_LIMIT_PER_MIN = 60
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(title="ML Studio Service — $MODEL_NAME", version="1.0.0")


def _expected_key() -> str:
    return os.environ.get("API_KEY") or DEFAULT_KEY


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    expected = _expected_key()
    if not x_api_key or not hmac.compare_digest(str(x_api_key), str(expected)):
        raise HTTPException(status_code=401, detail="invalid api key")
    now = time.monotonic()
    bucket = _RATE_BUCKETS[x_api_key]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="rate limit exceeded (60 req/min)")
    bucket.append(now)
    return x_api_key


def reset_rate_limiter() -> None:
    _RATE_BUCKETS.clear()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": {
            "id": METADATA.get("model_id", "$MODEL_ID"),
            "name": METADATA.get("name", "$MODEL_NAME"),
            "task": SCHEMA.get("task", "REGRESSION"),
            "version": int(METADATA.get("version", 1)),
        },
    }


@app.get("/schema")
def get_schema(_key: str = Depends(verify_api_key)) -> dict[str, Any]:
    return SCHEMA


def _validate_and_coerce(features: Any) -> tuple[pd.DataFrame | None, list[dict[str, str]], list[str]]:
    if not isinstance(features, dict):
        return None, [{"field": "features", "message": "must be an object"}], []
    errors: list[dict[str, str]] = []
    warnings: list[str] = []
    specs = {f["name"]: f for f in SCHEMA.get("features", [])}
    raw_row: dict[str, Any] = {}
    for name, spec in specs.items():
        present = name in features
        val = features.get(name, None)
        is_blank = val is None or (isinstance(val, str) and val.strip() == "")
        if is_blank:
            if spec.get("required", True) and not spec.get("nullable", True) and not present:
                errors.append({"field": name, "message": "field is required"})
                continue
            if not spec.get("nullable", True):
                errors.append({"field": name, "message": "cannot be null or empty"})
                continue
        if not is_blank and spec.get("kind") == "categorical":
            cats = spec.get("categories") or []
            if cats and str(val) not in [str(c) for c in cats]:
                warnings.append(f"Unseen category for '{name}': '{val}'")
        raw_row[name] = val
    if errors:
        return None, errors, warnings
    try:
        df = PIPELINE.coerce_row(raw_row)
    except ValueError as exc:
        payload = exc.args[0] if exc.args else {}
        if isinstance(payload, dict):
            for field_name, msg in payload.items():
                errors.append({"field": str(field_name), "message": str(msg)})
        else:
            errors.append({"field": "features", "message": str(exc)})
        return None, errors, warnings
    return df, [], warnings


def _predict_row(df: pd.DataFrame, explain: bool, warnings: list[str]) -> dict[str, Any]:
    raw_pred = PIPELINE.predict(df)
    pred_val = raw_pred[0] if hasattr(raw_pred, "__len__") and not isinstance(raw_pred, (str, bytes)) else raw_pred
    if isinstance(pred_val, (np.generic,)):
        pred_val = pred_val.item()
    out: dict[str, Any] = {"prediction": pred_val}
    if SCHEMA.get("task") == "CLASSIFICATION" and hasattr(PIPELINE.estimator, "predict_proba"):
        try:
            probs = np.asarray(PIPELINE.predict_proba(df))[0]
            classes = SCHEMA.get("target_classes") or [str(i) for i in range(len(probs))]
            out["probabilities"] = {str(c): round(float(p), 6) for c, p in zip(classes, probs)}
        except Exception:
            pass
    if explain:
        out["top_factors"] = top_factors(PIPELINE, df, k=5)
    out["warnings"] = warnings
    return out


@app.post("/predict")
def predict_endpoint(payload: dict[str, Any], _key: str = Depends(verify_api_key)):
    features = payload.get("features") if isinstance(payload, dict) else None
    explain = bool(payload.get("explain", False)) if isinstance(payload, dict) else False
    df, errors, warnings = _validate_and_coerce(features)
    if errors or df is None:
        return JSONResponse(status_code=422, content={"errors": errors})
    return _predict_row(df, explain=explain, warnings=warnings)


@app.post("/predict/batch")
def predict_batch_endpoint(payload: dict[str, Any], _key: str = Depends(verify_api_key)):
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return JSONResponse(status_code=422, content={"errors": [{"field": "rows", "message": "must be a list"}]})
    if len(rows) > 1000:
        return JSONResponse(
            status_code=422,
            content={"errors": [{"field": "rows", "message": "batch size exceeds maximum of 1000 rows"}]},
        )
    results = []
    for idx, row in enumerate(rows):
        df, errors, warnings = _validate_and_coerce(row)
        if errors or df is None:
            tagged = [{"field": f"rows[{idx}].{e['field']}", "message": e["message"]} for e in errors]
            return JSONResponse(status_code=422, content={"errors": tagged})
        results.append(_predict_row(df, explain=False, warnings=warnings))
    return {"predictions": results}


@app.post("/forecast")
def forecast_endpoint(payload: dict[str, Any], _key: str = Depends(verify_api_key)):
    if SCHEMA.get("task") != "TIME_SERIES":
        raise HTTPException(status_code=404, detail="/forecast is only available for TIME_SERIES models")
    horizon = int(payload.get("horizon") or (SCHEMA.get("time") or {}).get("default_horizon") or 14)
    if horizon < 1 or horizon > 365:
        return JSONResponse(
            status_code=422,
            content={"errors": [{"field": "horizon", "message": "must be between 1 and 365"}]},
        )
    history_rows = payload.get("history")
    hist_df = pd.DataFrame(history_rows) if isinstance(history_rows, list) and history_rows else None
    try:
        fc_df = PIPELINE.forecast(history_df=hist_df, horizon=horizon)
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"errors": [{"field": "history", "message": str(exc)}]},
        )
    points = [
        {
            "ts": str(r["ts"]),
            "yhat": round(float(r["yhat"]), 4),
            "lo": round(float(r["lo"]), 4),
            "hi": round(float(r["hi"]), 4),
        }
        for _, r in fc_df.iterrows()
    ]
    return {"points": points}
