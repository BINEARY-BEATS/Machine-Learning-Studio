"""Honest model verdict — baseline, overfit, leakage, and data-size checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, r2_score

from ml_studio.core.training.task import TaskType

_SUPERVISED = (TaskType.REGRESSION, TaskType.CLASSIFICATION, TaskType.TIME_SERIES)
_LEVELS = ("good", "fair", "weak", "unreliable")


@dataclass
class Verdict:
    level: str
    reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Verdict:
        if not data:
            return Verdict(level="fair")
        level = data.get("level", "fair")
        if level not in _LEVELS:
            level = "fair"
        return cls(
            level=level,
            reasons=list(data.get("reasons") or []),
            suggestions=list(data.get("suggestions") or []),
        )


def compute_baseline_score(task: TaskType, X_train, y_train, X_test, y_test) -> float:
    """DummyRegressor / DummyClassifier(most_frequent) score on the test split."""
    if y_train is None or y_test is None or len(y_test) == 0:
        return 0.0
    if task == TaskType.CLASSIFICATION:
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X_train, y_train)
        return float(dummy.score(X_test, y_test))
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)
    return float(dummy.score(X_test, y_test))


def compute_train_score(task: TaskType, model, X_train, y_train) -> float:
    if y_train is None or X_train is None or len(X_train) == 0:
        return 0.0
    preds = model.predict(X_train)
    if task == TaskType.CLASSIFICATION:
        return float(accuracy_score(y_train, preds))
    return float(r2_score(y_train, preds))


def minority_class_fraction(y) -> float | None:
    if y is None or len(y) == 0:
        return None
    counts = np.asarray(pd_value_counts(y), dtype=float)
    if len(counts) < 2:
        return 1.0
    return float(counts.min() / counts.sum())


def pd_value_counts(y) -> np.ndarray:
    _, counts = np.unique(np.asarray(y), return_counts=True)
    return counts


def build_verdict(result, train_stats: dict | None = None, config=None) -> Verdict:
    """Aggregate checks into a Verdict for GUI banners and model tags."""
    del config  # reserved for future thresholds from TrainingConfig
    task = getattr(result, "task", None)
    if task not in _SUPERVISED:
        return Verdict(
            level="fair",
            reasons=["Unsupervised run — supervised quality checks skipped."],
        )
    stats = train_stats or _stats_from_result(result)
    metrics = getattr(result, "metrics", None) or {}
    cv = getattr(result, "cv_scores", None) or {}
    reasons: list[str] = []
    suggestions: list[str] = []
    flags = {
        "baseline_fail": False,
        "leakage": False,
        "overfit": False,
        "unstable": False,
        "small": False,
        "imbalance": False,
    }
    _check_baseline(metrics, task, reasons, suggestions, flags)
    _check_overfit(metrics, cv, reasons, suggestions, flags)
    _check_perfection(metrics, result, reasons, suggestions, flags)
    _check_imbalance(metrics, stats, reasons, suggestions, flags)
    _check_small_data(stats, reasons, suggestions, flags)
    _check_cv_stability(cv, reasons, suggestions, flags)
    level = _assign_level(flags, reasons)
    return Verdict(level=level, reasons=reasons, suggestions=suggestions)


def below_baseline_gate(result) -> bool:
    """True when R² < 0 or accuracy < Dummy baseline (Save anyway? trigger)."""
    task = getattr(result, "task", None)
    metrics = getattr(result, "metrics", None) or {}
    if task in (TaskType.REGRESSION, TaskType.TIME_SERIES):
        r2 = metrics.get("r2")
        return r2 is not None and float(r2) < 0.0
    if task == TaskType.CLASSIFICATION:
        acc = metrics.get("accuracy")
        baseline = metrics.get("baseline_score", metrics.get("baseline_accuracy"))
        if acc is None or baseline is None:
            return False
        return float(acc) < float(baseline)
    return False


def _stats_from_result(result) -> dict[str, Any]:
    cols = getattr(result, "feature_columns", None) or []
    return {
        "n_train": int(getattr(result, "train_size", 0) or 0),
        "n_features": len(cols),
        "minority_frac": (getattr(result, "metrics", None) or {}).get(
            "minority_class_fraction"
        ),
    }


def _primary_test_score(metrics: dict, task: TaskType) -> float | None:
    if task == TaskType.CLASSIFICATION:
        for key in ("accuracy", "roc_auc", "f1"):
            if metrics.get(key) is not None:
                return float(metrics[key])
        return None
    if metrics.get("r2") is not None:
        return float(metrics["r2"])
    return None


def _check_baseline(metrics, task, reasons, suggestions, flags) -> None:
    baseline = metrics.get("baseline_score")
    if baseline is None:
        return
    if task == TaskType.CLASSIFICATION:
        score = metrics.get("accuracy")
        label = "accuracy"
    else:
        score = metrics.get("r2")
        label = "R²"
    if score is None:
        return
    delta = float(score) - float(baseline)
    # Tiny gains on noise are not a real win (margin 0.01).
    if delta <= 0.01:
        flags["baseline_fail"] = True
        reasons.append(
            f"Does not beat baseline ({label} {score:.3f} vs baseline {baseline:.3f})."
        )
        suggestions.append("Try a stronger model, better features, or more data.")
    else:
        reasons.append(
            f"Beats baseline by {delta:.3f} ({label} {score:.3f} vs {baseline:.3f})."
        )


def _check_overfit(metrics, cv, reasons, suggestions, flags) -> None:
    train = metrics.get("train_score")
    test = metrics.get("accuracy")
    if test is None:
        test = metrics.get("r2")
    if train is None or test is None:
        return
    gaps = [float(train) - float(test)]
    if cv.get("mean") is not None:
        gaps.append(float(train) - float(cv["mean"]))
    gap = max(gaps)
    if gap > 0.15:
        flags["overfit"] = True
        reasons.append(f"Overfit gap {gap:.3f} (train vs test/CV > 0.15).")
        suggestions.append("Reduce model capacity, add regularization, or collect more data.")


def _check_perfection(metrics, result, reasons, suggestions, flags) -> None:
    task = getattr(result, "task", None)
    score = _primary_test_score(metrics, task) if task else None
    if score is None or score <= 0.99:
        return
    flags["leakage"] = True
    reasons.append(
        f"Suspicious perfection (test score {score:.3f}) — possible target leakage."
    )
    suggestions.append("Audit features for target leakage and remove suspect columns.")
    imp = (getattr(result, "eval_artifacts", None) or {}).get("importance") or {}
    feats = imp.get("features") or []
    vals = imp.get("importances") or []
    if not feats or not vals:
        return
    total = float(sum(abs(v) for v in vals)) or 1.0
    shares = [(f, abs(float(v)) / total) for f, v in zip(feats, vals)]
    shares.sort(key=lambda x: x[1], reverse=True)
    top = ", ".join(f"{f} ({s:.0%})" for f, s in shares[:3])
    reasons.append(f"Top features by importance: {top}.")
    if shares[0][1] > 0.60:
        reasons.append(
            f"Single feature '{shares[0][0]}' holds {shares[0][1]:.0%} importance share."
        )


def _check_imbalance(metrics, stats, reasons, suggestions, flags) -> None:
    frac = stats.get("minority_frac")
    if frac is None:
        frac = metrics.get("minority_class_fraction")
    if frac is None or float(frac) >= 0.10:
        return
    flags["imbalance"] = True
    reasons.append(f"Class imbalance: minority class is {float(frac):.1%} of labels.")
    suggestions.append("Prefer F1 / balanced accuracy over raw accuracy.")


def _check_small_data(stats, reasons, suggestions, flags) -> None:
    n_train = int(stats.get("n_train") or 0)
    n_features = int(stats.get("n_features") or 0)
    if n_train <= 0:
        return
    if n_train < 200 or (n_features > 0 and n_train < 20 * n_features):
        flags["small"] = True
        reasons.append(
            f"Small data: {n_train} train rows"
            + (f" for {n_features} features." if n_features else ".")
        )
        suggestions.append("Collect more rows or reduce feature count before trusting scores.")


def _check_cv_stability(cv, reasons, suggestions, flags) -> None:
    std = cv.get("std")
    if std is None:
        return
    if float(std) > 0.1:
        flags["unstable"] = True
        reasons.append(f"CV instability: std {float(std):.3f} > 0.1.")
        suggestions.append("Use more data or a more stable model; interpret scores cautiously.")


def _assign_level(flags: dict[str, bool], reasons: list[str]) -> str:
    if flags["baseline_fail"] or flags["leakage"]:
        return "unreliable"
    hard = sum(1 for k in ("overfit", "unstable", "small") if flags[k])
    if hard >= 2:
        return "weak"
    if hard == 1 or flags["imbalance"]:
        return "fair" if not flags["overfit"] else "weak"
    # baseline beat message alone still counts as a reason — strip for "good"
    informative = [r for r in reasons if not r.lower().startswith("beats baseline")]
    if not informative:
        return "good"
    return "fair"
