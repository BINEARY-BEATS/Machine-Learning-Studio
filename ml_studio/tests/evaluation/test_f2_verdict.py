"""F2 — honest model verdict (failing-first acceptance)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from ml_studio.core.evaluation.verdict import Verdict, build_verdict
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig


def _reg_cfg(**kw) -> TrainingConfig:
    base = dict(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="y",
        feature_columns=["f0", "f1", "f2"],
        test_size=0.25,
        random_state=42,
        cv_splits=3,
    )
    base.update(kw)
    return TrainingConfig(**base)


def _clf_cfg(features: list[str], **kw) -> TrainingConfig:
    base = dict(
        task=TaskType.CLASSIFICATION,
        model_id="logistic_regression",
        target_column="y",
        feature_columns=features,
        test_size=0.25,
        random_state=42,
        cv_splits=3,
    )
    base.update(kw)
    return TrainingConfig(**base)


def test_noise_target_unreliable_baseline_reason():
    rng = np.random.default_rng(0)
    X, y = make_classification(
        n_samples=500,
        n_features=5,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        weights=[0.85, 0.15],
        random_state=0,
    )
    y = rng.permutation(y)  # labels independent of features
    cols = [f"f{i}" for i in range(5)]
    df = pd.DataFrame(X, columns=cols)
    df["y"] = y
    result = Trainer().train(df, _clf_cfg(cols))
    assert "baseline_score" in result.metrics
    assert "train_score" in result.metrics
    v = result.verdict if isinstance(result.verdict, Verdict) else Verdict(**result.verdict)
    assert v.level in ("weak", "unreliable")
    assert any("does not beat" in r.lower() or "baseline" in r.lower() for r in v.reasons)
    # Noise must not look like a healthy win
    assert float(result.metrics["accuracy"]) <= float(result.metrics["baseline_score"]) + 0.02


def test_leaked_target_feature_flags_leakage():
    X, y = make_classification(
        n_samples=300, n_features=4, n_informative=3, n_redundant=0, random_state=1
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    df["leak"] = y.astype(float)  # target copied into a feature
    df["y"] = y
    result = Trainer().train(df, _clf_cfg(["f0", "f1", "f2", "f3", "leak"]))
    v = result.verdict if isinstance(result.verdict, Verdict) else Verdict(**result.verdict)
    assert any("leak" in r.lower() for r in v.reasons)


def test_small_data_reason():
    rng = np.random.default_rng(2)
    n = 40
    X = rng.normal(size=(n, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=n)
    df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    df["y"] = y
    result = Trainer().train(df, _reg_cfg(cv_splits=2))
    v = result.verdict if isinstance(result.verdict, Verdict) else Verdict(**result.verdict)
    assert any("small" in r.lower() or "rows" in r.lower() for r in v.reasons)


def test_clean_linear_data_good():
    X, y = make_regression(
        n_samples=600, n_features=3, n_informative=3, noise=25.0, random_state=7
    )
    df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    df["y"] = y
    result = Trainer().train(df, _reg_cfg())
    assert float(result.metrics["r2"]) > 0.5
    assert float(result.metrics["r2"]) <= 0.99
    v = result.verdict if isinstance(result.verdict, Verdict) else Verdict(**result.verdict)
    assert v.level == "good"
    assert not any("leak" in r.lower() for r in v.reasons)


def test_build_verdict_overfit_gap():
    from types import SimpleNamespace

    result = SimpleNamespace(
        task=TaskType.REGRESSION,
        metrics={
            "r2": 0.70,
            "train_score": 0.95,
            "baseline_score": 0.0,
        },
        cv_scores={"mean": 0.72, "std": 0.02},
        train_size=500,
        feature_columns=["a", "b"],
        eval_artifacts={},
    )
    v = build_verdict(result, {"n_train": 500, "n_features": 2})
    assert any("overfit" in r.lower() or "gap" in r.lower() for r in v.reasons)
    assert v.level in ("fair", "weak", "unreliable")
