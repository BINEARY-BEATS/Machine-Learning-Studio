"""JSON-serializable evaluation curve / chart data (no Qt)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

_MAX_POINTS = 5000


def _downsample_pairs(x: np.ndarray, y: np.ndarray, max_points: int = _MAX_POINTS):
    n = len(x)
    if n <= max_points:
        return x.tolist(), y.tolist()
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return x[idx].tolist(), y[idx].tolist()


def roc_curve_data(y_true, y_proba, pos_label=None) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        scores = y_proba[:, 1] if y_proba.shape[1] >= 2 else y_proba[:, 0]
    else:
        scores = y_proba
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label=pos_label)
    fpr_l, tpr_l = _downsample_pairs(fpr, tpr)
    return {"fpr": fpr_l, "tpr": tpr_l, "n_points": len(fpr_l)}


def pr_curve_data(y_true, y_proba, pos_label=None) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        scores = y_proba[:, 1] if y_proba.shape[1] >= 2 else y_proba[:, 0]
    else:
        scores = y_proba
    precision, recall, _ = precision_recall_curve(y_true, scores, pos_label=pos_label)
    # precision_recall_curve returns arrays length n_thresholds+1
    rec_l, prec_l = _downsample_pairs(recall, precision)
    ap = float(average_precision_score(y_true, scores))
    return {"recall": rec_l, "precision": prec_l, "average_precision": ap, "n_points": len(rec_l)}


def confusion_matrix_data(y_true, y_pred, labels=None) -> dict[str, Any]:
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    observed = sorted(np.unique(np.concatenate([y_t, y_p])).tolist())
    if labels is not None:
        labels = list(labels)
        # target_classes may be decoded strings while y_* are encoded ints
        if not any(lab in observed for lab in labels):
            labels = observed
    else:
        labels = observed
    cm = confusion_matrix(y_t, y_p, labels=labels)
    return {"matrix": cm.tolist(), "labels": [str(x) for x in labels]}


def residuals_data(y_true, y_pred) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    resid = yt - yp
    idx = np.arange(len(resid))
    if len(resid) > _MAX_POINTS:
        keep = np.linspace(0, len(resid) - 1, _MAX_POINTS, dtype=int)
        idx, resid = idx[keep], resid[keep]
    return {
        "index": idx.tolist(),
        "residuals": resid.tolist(),
        "n_points": len(resid),
    }


def pred_vs_actual(y_true, y_pred) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if len(yt) > _MAX_POINTS:
        keep = np.linspace(0, len(yt) - 1, _MAX_POINTS, dtype=int)
        yt, yp = yt[keep], yp[keep]
    return {
        "actual": yt.tolist(),
        "predicted": yp.tolist(),
        "n_points": len(yt),
    }


def feature_importance(
    model,
    X,
    y,
    *,
    n_repeats: int = 5,
    max_rows: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    if X is None or y is None or model is None:
        return {"features": [], "importances": [], "std": []}
    if hasattr(X, "iloc") and len(X) > max_rows:
        X_use = X.iloc[:max_rows]
        y_use = y.iloc[:max_rows] if hasattr(y, "iloc") else np.asarray(y)[:max_rows]
    else:
        X_use, y_use = X, y
    try:
        result = permutation_importance(
            model,
            X_use,
            y_use,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
    except Exception:
        return {"features": [], "importances": [], "std": []}
    names = list(X_use.columns) if hasattr(X_use, "columns") else [
        f"f{i}" for i in range(X_use.shape[1])
    ]
    order = np.argsort(result.importances_mean)[::-1]
    return {
        "features": [str(names[i]) for i in order],
        "importances": result.importances_mean[order].tolist(),
        "std": result.importances_std[order].tolist(),
    }


def build_eval_artifacts(
    task: str,
    *,
    y_true=None,
    y_pred=None,
    y_proba=None,
    model=None,
    X_test=None,
    labels=None,
) -> dict[str, Any]:
    """Build size-capped, JSON-serializable chart payloads for a held-out eval."""
    artifacts: dict[str, Any] = {}
    task_u = str(task).upper()
    if task_u in ("CLASSIFICATION",) and y_true is not None and y_pred is not None:
        artifacts["confusion_matrix"] = confusion_matrix_data(y_true, y_pred, labels=labels)
        if y_proba is not None and len(np.unique(y_true)) == 2:
            try:
                artifacts["roc"] = roc_curve_data(y_true, y_proba)
                artifacts["pr"] = pr_curve_data(y_true, y_proba)
            except Exception:
                pass
        if model is not None and X_test is not None:
            artifacts["importance"] = feature_importance(model, X_test, y_true)
    if task_u in ("REGRESSION", "TIME_SERIES") and y_true is not None and y_pred is not None:
        artifacts["residuals"] = residuals_data(y_true, y_pred)
        artifacts["pred_vs_actual"] = pred_vs_actual(y_true, y_pred)
        if model is not None and X_test is not None:
            artifacts["importance"] = feature_importance(model, X_test, y_true)
    return artifacts
