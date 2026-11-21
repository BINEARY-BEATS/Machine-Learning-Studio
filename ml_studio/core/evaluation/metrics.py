"""Task-appropriate evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)

from ml_studio.core.training.task import TaskType


def compute_metrics(
    task: TaskType,
    y_true=None,
    y_pred=None,
    y_proba=None,
    X=None,
    model=None,
    y_train=None,
    season_length: int = 7,
) -> dict[str, Any]:
    if task == TaskType.REGRESSION:
        return _regression_metrics(y_true, y_pred)
    if task == TaskType.CLASSIFICATION:
        return _classification_metrics(y_true, y_pred, y_proba)
    if task == TaskType.CLUSTERING:
        return _clustering_metrics(X, y_pred, model)
    if task == TaskType.ANOMALY_DETECTION:
        return _anomaly_metrics(y_pred, X=X, model=model)
    if task == TaskType.TIME_SERIES:
        return _timeseries_metrics(y_true, y_pred, y_train=y_train, season_length=season_length)
    return {}


def _timeseries_metrics(y_true, y_pred, y_train=None, season_length: int = 7) -> dict[str, Any]:
    metrics = _regression_metrics(y_true, y_pred)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.abs(yt) + np.abs(yp)
    smape = np.where(denom > 1e-12, 2.0 * np.abs(yt - yp) / denom, 0.0)
    metrics["smape"] = float(np.mean(smape))
    if y_train is not None and len(y_train) > 1:
        ytr = np.asarray(y_train, dtype=float)
        m = max(1, int(season_length or 1))
        if len(ytr) <= m:
            m = 1
        scale = float(np.mean(np.abs(ytr[m:] - ytr[:-m])))
        if scale > 1e-12:
            metrics["mase"] = float(metrics["mae"] / scale)
            naive_pred = np.resize(ytr[-m:], len(yt))
            metrics["seasonal_naive_mae"] = float(mean_absolute_error(yt, naive_pred))
            metrics["seasonal_naive_mase"] = float(metrics["seasonal_naive_mae"] / scale)
    return metrics


def _regression_metrics(y_true, y_pred) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    resid = y_true - y_pred
    metrics = {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "residual_mean": float(np.mean(resid)),
        "residual_std": float(np.std(resid)),
    }
    nonzero = np.abs(y_true) > 1e-12
    if nonzero.any():
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])))
        metrics["mape"] = mape
    return metrics


def _classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    try:
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        metrics["per_class"] = {
            str(k): v for k, v in report.items() if isinstance(v, dict)
        }
    except Exception:
        pass
    if y_true is not None and len(y_true) > 0:
        counts = pd.Series(y_true).value_counts()
        metrics["baseline_accuracy"] = float(counts.iloc[0] / len(y_true))
    else:
        metrics["baseline_accuracy"] = 0.0
    _add_proba_metrics(metrics, y_true, y_proba)
    return metrics


def _add_proba_metrics(metrics: dict, y_true, y_proba) -> None:
    if y_proba is None:
        return
    y_proba = np.asarray(y_proba)
    classes = np.unique(y_true)
    try:
        if len(classes) == 2 and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
        elif len(classes) > 2 and y_proba.ndim == 2:
            # Skip if a class is missing from y_true (already unique) — need all in proba
            if y_proba.shape[1] >= len(classes):
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted"
                    )
                )
    except Exception:
        pass
    try:
        metrics["log_loss"] = float(log_loss(y_true, y_proba, labels=classes))
    except Exception:
        pass


def _clustering_metrics(X, labels, model) -> dict[str, Any]:
    labels = np.asarray(labels)
    non_noise = labels[labels >= 0]
    unique = np.unique(non_noise)
    result: dict[str, Any] = {
        "n_clusters": int(len(unique)),
        "cluster_sizes": {int(k): int(np.sum(labels == k)) for k in unique},
        "noise_ratio": float(np.mean(labels == -1)) if len(labels) else 0.0,
    }
    valid = labels >= 0
    n_valid_clusters = len(np.unique(labels[valid])) if valid.any() else 0
    if X is not None and n_valid_clusters >= 2 and int(valid.sum()) >= 2:
        X_arr = X.iloc[valid] if isinstance(X, pd.DataFrame) else np.asarray(X)[valid]
        y_arr = labels[valid]
        try:
            result["silhouette"] = float(silhouette_score(X_arr, y_arr))
        except Exception:
            pass
        try:
            result["davies_bouldin"] = float(davies_bouldin_score(X_arr, y_arr))
        except Exception:
            pass
    if model is not None and hasattr(model, "inertia_"):
        result["inertia"] = float(model.inertia_)
    result["cluster_profile"] = _cluster_profile(X, labels, unique)
    return result


def _cluster_profile(X, labels, unique) -> list[dict[str, Any]]:
    profile: list[dict[str, Any]] = []
    labels = np.asarray(labels)
    for k in unique:
        mask = labels == k
        entry: dict[str, Any] = {"cluster": int(k), "size": int(mask.sum()), "means": {}}
        if X is None or not mask.any():
            profile.append(entry)
            continue
        if isinstance(X, pd.DataFrame):
            sub = X.iloc[mask]
            for col in sub.columns:
                if pd.api.types.is_numeric_dtype(sub[col]):
                    entry["means"][str(col)] = float(sub[col].mean())
        else:
            arr = np.asarray(X)[mask]
            for j in range(arr.shape[1]):
                entry["means"][f"f{j}"] = float(np.mean(arr[:, j]))
        profile.append(entry)
    return profile


def _anomaly_metrics(labels, X=None, model=None) -> dict[str, Any]:
    labels = np.asarray(labels) if labels is not None else np.array([])
    anomalies = int(np.sum(labels == -1)) if len(labels) else 0
    total = len(labels)
    result = {
        "anomaly_count": anomalies,
        "anomaly_ratio": anomalies / total if total else 0.0,
    }
    scores = _anomaly_scores(model, X)
    if scores is not None and len(scores):
        result["score_mean"] = float(np.mean(scores))
        result["score_std"] = float(np.std(scores))
        result["score_min"] = float(np.min(scores))
        result["score_max"] = float(np.max(scores))
    return result


def _anomaly_scores(model, X) -> np.ndarray | None:
    if model is None or X is None:
        return None
    try:
        if hasattr(model, "decision_function"):
            return np.asarray(model.decision_function(X), dtype=float)
        if hasattr(model, "score_samples"):
            return np.asarray(model.score_samples(X), dtype=float)
    except Exception:
        return None
    return None
