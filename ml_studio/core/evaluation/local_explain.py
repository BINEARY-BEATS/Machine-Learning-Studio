"""Local perturbation explanations (no SHAP dependency): replace each feature with its schema ref."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def top_factors(pipeline: Any, row: dict[str, Any] | pd.DataFrame, k: int = 5) -> list[dict[str, Any]]:
    """Measure signed impact of each feature relative to its schema ``ref`` (median/mode).

    For feature ``f``: ``impact = pred(row) - pred(row with f = ref_f)`` so a positive
    impact means ``row[f]`` pushes the predicted value / predicted-class probability
    above the reference baseline.
    """
    base_df = _as_single_row(pipeline, row)
    cols = list(base_df.columns)
    if not cols:
        return []
    schema = dict(getattr(pipeline, "feature_schema", None) or {})
    base_score, class_idx = _baseline_score(pipeline, base_df)
    impacts: list[dict[str, Any]] = []
    for col in cols:
        spec = schema.get(col) or {}
        ref_val = spec.get("ref", np.nan)
        perturbed = base_df.copy()
        perturbed[col] = [ref_val]
        ref_score = _score_for(pipeline, perturbed, class_idx)
        impact = float(base_score - ref_score)
        impacts.append({"feature": str(col), "impact": round(impact, 6)})
    impacts.sort(key=lambda item: abs(float(item["impact"])), reverse=True)
    return impacts[: max(1, int(k))]


def _as_single_row(pipeline: Any, row: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(row, pd.DataFrame):
        return row.iloc[[0]].copy()
    if hasattr(pipeline, "coerce_row") and getattr(pipeline, "feature_schema", None):
        return pipeline.coerce_row(row)
    return pd.DataFrame([dict(row)])


def _baseline_score(pipeline: Any, row_df: pd.DataFrame) -> tuple[float, int | None]:
    est = getattr(pipeline, "estimator", None)
    if est is not None and hasattr(est, "predict_proba"):
        try:
            probs = np.asarray(pipeline.predict_proba(row_df))[0]
            idx = int(np.argmax(probs))
            return float(probs[idx]), idx
        except Exception:
            pass
    pred = np.asarray(pipeline.predict(row_df)).ravel()[0]
    try:
        return float(pred), None
    except (ValueError, TypeError):
        return 0.0, None


def _score_for(pipeline: Any, row_df: pd.DataFrame, class_idx: int | None) -> float:
    if class_idx is not None:
        try:
            probs = np.asarray(pipeline.predict_proba(row_df))[0]
            return float(probs[class_idx])
        except Exception:
            return 0.0
    pred = np.asarray(pipeline.predict(row_df)).ravel()[0]
    try:
        return float(pred)
    except (ValueError, TypeError):
        return 0.0
