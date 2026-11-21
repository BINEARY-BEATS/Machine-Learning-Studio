"""Core drift monitoring engine (no Qt): reference_stats builder + PSI / KS / Chi2 drift report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

_EPS = 1e-6
_MIN_ROWS = 30
_SEVERITY = {"alert": 3, "warn": 2, "ok": 1, "insufficient data": 0}


@dataclass
class FeatureDrift:
    name: str
    kind: str
    psi: float | None
    ks_pvalue: float | None = None
    chi2_pvalue: float | None = None
    missing_delta: float = 0.0
    status: str = "ok"
    unseen_categories: list[str] = field(default_factory=list)
    ref_hist: dict[str, Any] = field(default_factory=dict)
    new_hist: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "psi": self.psi,
            "ks_pvalue": self.ks_pvalue, "chi2_pvalue": self.chi2_pvalue,
            "missing_delta": self.missing_delta, "status": self.status,
            "unseen_categories": list(self.unseen_categories),
            "ref_hist": dict(self.ref_hist), "new_hist": dict(self.new_hist),
        }


@dataclass
class DriftReport:
    overall: str
    n_rows: int
    per_feature: list[FeatureDrift] = field(default_factory=list)
    schema_issues: list[str] = field(default_factory=list)
    prediction_shift: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "n_rows": self.n_rows,
            "per_feature": [f.to_dict() for f in self.per_feature],
            "schema_issues": list(self.schema_issues),
            "prediction_shift": dict(self.prediction_shift),
        }


def _is_numeric(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and not pd.api.types.is_datetime64_any_dtype(series)
    )


def _numeric_stats(series: pd.Series, bins: int = 10) -> dict[str, Any]:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return {"kind": "numeric", "edges": [0.0, 1.0], "counts": [0], "mean": 0.0, "std": 0.0}
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(clean, qs))
    if len(edges) < 2:
        val = float(edges[0])
        edges = np.array([val - 0.5, val + 0.5], dtype=float)
    counts = np.histogram(clean, bins=edges)[0].astype(int).tolist()
    sample = clean[:500].tolist() if len(clean) <= 500 else np.quantile(clean, np.linspace(0, 1, 200)).tolist()
    return {
        "kind": "numeric",
        "edges": [float(e) for e in edges],
        "counts": counts,
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "sample": [float(v) for v in sample],
    }


def _categorical_stats(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna().astype(str)
    vc = clean.value_counts()
    freqs = {str(k): int(v) for k, v in vc.head(100).items()}
    return {"kind": "categorical", "frequencies": freqs, "total": int(len(clean))}


def build_reference_stats(
    X_train: pd.DataFrame,
    predictions: Any = None,
    bins: int = 10,
) -> dict[str, Any]:
    """Build train-time reference distribution stats for features and predictions."""
    features: dict[str, Any] = {}
    n_rows = len(X_train)
    for col in X_train.columns:
        s = X_train[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        missing_rate = float(s.isna().mean()) if n_rows else 0.0
        entry = _numeric_stats(s, bins=bins) if _is_numeric(s) else _categorical_stats(s)
        entry["dtype"] = str(s.dtype)
        entry["missing_rate"] = missing_rate
        features[str(col)] = entry
    pred_stats: dict[str, Any] = {}
    if predictions is not None:
        ps = pd.Series(predictions)
        pred_stats = _numeric_stats(ps, bins=bins) if _is_numeric(ps) else _categorical_stats(ps)
    return {"n_rows": int(n_rows), "features": features, "predictions": pred_stats}


def _psi_from_counts(ref_counts: np.ndarray, new_counts: np.ndarray) -> float:
    r = np.asarray(ref_counts, dtype=float)
    n = np.asarray(new_counts, dtype=float)
    if r.sum() <= 0 or n.sum() <= 0:
        return 0.0
    r_pct = (r + _EPS) / (r.sum() + _EPS * len(r))
    n_pct = (n + _EPS) / (n.sum() + _EPS * len(n))
    return float(np.sum((n_pct - r_pct) * np.log(n_pct / r_pct)))


def _status_for_psi(psi_val: float | None, warn_threshold: float, alert_threshold: float) -> str:
    if psi_val is None or not np.isfinite(psi_val):
        return "ok"
    if psi_val > alert_threshold:
        return "alert"
    if psi_val >= warn_threshold:
        return "warn"
    return "ok"


def _numeric_drift(
    col: str, spec: dict[str, Any], series: pd.Series, warn_t: float, alert_t: float
) -> FeatureDrift:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    clean = clean[np.isfinite(clean)]
    edges = np.asarray(spec.get("edges") or [0.0, 1.0], dtype=float)
    ref_counts = np.asarray(spec.get("counts") or [1], dtype=float)
    open_edges = edges.copy()
    open_edges[0] = min(open_edges[0], float(clean.min()) if len(clean) else open_edges[0]) - 1e-9
    open_edges[-1] = max(open_edges[-1], float(clean.max()) if len(clean) else open_edges[-1]) + 1e-9
    new_counts = np.histogram(clean, bins=open_edges)[0].astype(float) if len(clean) else np.zeros_like(ref_counts)
    psi_val = _psi_from_counts(ref_counts, new_counts)
    ref_sample = np.asarray(spec.get("sample") or [], dtype=float)
    ks_p = float(sp_stats.ks_2samp(ref_sample, clean).pvalue) if len(ref_sample) >= 5 and len(clean) >= 5 else None
    miss_delta = float(series.isna().mean()) - float(spec.get("missing_rate", 0.0))
    labels = [f"[{edges[i]:.2g}, {edges[i + 1]:.2g})" for i in range(len(edges) - 1)]
    r_pct = (ref_counts / max(ref_counts.sum(), 1.0)).tolist()
    n_pct = (new_counts / max(new_counts.sum(), 1.0)).tolist()
    return FeatureDrift(
        name=col, kind="numeric", psi=round(psi_val, 4),
        ks_pvalue=round(ks_p, 6) if ks_p is not None else None,
        missing_delta=round(miss_delta, 4),
        status=_status_for_psi(psi_val, warn_t, alert_t),
        ref_hist={"bins": labels, "weights": r_pct},
        new_hist={"bins": labels, "weights": n_pct},
    )


def _categorical_drift(
    col: str, spec: dict[str, Any], series: pd.Series, warn_t: float, alert_t: float
) -> FeatureDrift:
    ref_freq: dict[str, int] = {str(k): int(v) for k, v in (spec.get("frequencies") or {}).items()}
    clean = series.dropna().astype(str)
    new_vc = clean.value_counts()
    new_freq = {str(k): int(v) for k, v in new_vc.items()}
    unseen = sorted(set(new_freq) - set(ref_freq))
    cats = list(dict.fromkeys([*ref_freq.keys(), *unseen])) or ["(empty)"]
    r_counts = np.array([ref_freq.get(c, 0) for c in cats], dtype=float)
    n_counts = np.array([new_freq.get(c, 0) for c in cats], dtype=float)
    psi_val = _psi_from_counts(r_counts, n_counts)
    chi2_p = _chi2_pvalue(r_counts, n_counts)
    miss_delta = float(series.isna().mean()) - float(spec.get("missing_rate", 0.0))
    r_pct = (r_counts / max(r_counts.sum(), 1.0)).tolist()
    n_pct = (n_counts / max(n_counts.sum(), 1.0)).tolist()
    return FeatureDrift(
        name=col, kind="categorical", psi=round(psi_val, 4),
        chi2_pvalue=round(chi2_p, 6) if chi2_p is not None else None,
        missing_delta=round(miss_delta, 4),
        status=_status_for_psi(psi_val, warn_t, alert_t),
        unseen_categories=unseen,
        ref_hist={"bins": cats, "weights": r_pct},
        new_hist={"bins": cats, "weights": n_pct},
    )


def _chi2_pvalue(ref_counts: np.ndarray, new_counts: np.ndarray) -> float | None:
    if len(ref_counts) < 2 or ref_counts.sum() <= 0 or new_counts.sum() <= 0:
        return None
    expected = (ref_counts + _EPS) / (ref_counts.sum() + _EPS * len(ref_counts)) * new_counts.sum()
    observed = new_counts + _EPS
    expected = expected * (observed.sum() / expected.sum())
    try:
        return float(sp_stats.chisquare(f_obs=observed, f_exp=expected).pvalue)
    except Exception:
        return None


def _check_schema(ref_features: dict[str, Any], new_df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    ref_cols = set(ref_features.keys())
    new_cols = set(new_df.columns)
    for col in sorted(ref_cols - new_cols):
        issues.append(f"Missing column: '{col}'")
    for col in sorted(new_cols - ref_cols):
        issues.append(f"New column: '{col}'")
    for col, spec in ref_features.items():
        if col not in new_df.columns:
            continue
        s = new_df[col]
        if spec.get("kind") == "numeric" and not _is_numeric(s):
            coerced = pd.to_numeric(s.dropna(), errors="coerce")
            if len(s.dropna()) and coerced.isna().mean() > 0.2:
                issues.append(f"Dtype changed for '{col}': expected numeric, got {s.dtype}")
        elif spec.get("kind") == "categorical":
            ref_cats = set((spec.get("frequencies") or {}).keys())
            unseen = sorted(set(s.dropna().astype(str).unique()) - ref_cats)
            if unseen:
                issues.append(f"Unseen category in '{col}': {', '.join(unseen[:5])}")
    return issues


def compute_drift(
    reference: dict[str, Any] | pd.DataFrame,
    new_df: pd.DataFrame,
    *,
    new_predictions: Any = None,
    warn_threshold: float = 0.10,
    alert_threshold: float = 0.25,
    min_rows: int = _MIN_ROWS,
) -> DriftReport:
    """Compare ``new_df`` against training ``reference_stats`` (or a reference DataFrame)."""
    ref_stats = (
        build_reference_stats(reference) if isinstance(reference, pd.DataFrame) else dict(reference or {})
    )
    ref_features: dict[str, Any] = dict(ref_stats.get("features") or {})
    issues = _check_schema(ref_features, new_df)
    if len(new_df) < int(min_rows):
        per_feat = [
            FeatureDrift(name=c, kind=s.get("kind", "numeric"), psi=None, status="insufficient data")
            for c, s in ref_features.items()
        ]
        return DriftReport(overall="insufficient data", n_rows=len(new_df), per_feature=per_feat, schema_issues=issues)
    per_feature = _score_all_features(ref_features, new_df, warn_threshold, alert_threshold)
    overall = "alert" if any(f.status == "alert" for f in per_feature) else (
        "warn" if any(f.status == "warn" for f in per_feature) else "ok"
    )
    pred_shift = _prediction_shift(ref_stats.get("predictions"), new_predictions, warn_threshold, alert_threshold)
    return DriftReport(
        overall=overall, n_rows=len(new_df), per_feature=per_feature,
        schema_issues=issues, prediction_shift=pred_shift,
    )


def _score_all_features(ref_features: dict[str, Any], new_df: pd.DataFrame, warn_t: float, alert_t: float) -> list[FeatureDrift]:
    out: list[FeatureDrift] = []
    for col, spec in ref_features.items():
        if col not in new_df.columns:
            continue
        fn = _numeric_drift if spec.get("kind") == "numeric" else _categorical_drift
        out.append(fn(col, spec, new_df[col], warn_t, alert_t))
    out.sort(key=lambda f: (_SEVERITY.get(f.status, 0), f.psi or 0.0), reverse=True)
    return out


def _prediction_shift(
    ref_pred: dict[str, Any] | None, new_predictions: Any, warn_t: float, alert_t: float
) -> dict[str, Any]:
    if not ref_pred or new_predictions is None:
        return {}
    s = pd.Series(new_predictions)
    if ref_pred.get("kind") == "numeric":
        fd = _numeric_drift("prediction", ref_pred, s, warn_t, alert_t)
    else:
        fd = _categorical_drift("prediction", ref_pred, s, warn_t, alert_t)
    return {"psi": fd.psi, "status": fd.status}
