"""F4 — column roles drive TrainingConfig, splits, and sample_weight."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from ml_studio.core.session_schema import SessionSchema, suggest_roles
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig


class _SpyEstimator:
    """Minimal regressor that records sample_weight on fit."""

    def __init__(self):
        self.sample_weight_ = None
        self._coef = None

    def fit(self, X, y, sample_weight=None):
        self.sample_weight_ = sample_weight
        Xa = np.asarray(X, dtype=float)
        ya = np.asarray(y, dtype=float)
        # least squares mean predictor
        self._coef = float(np.average(ya, weights=sample_weight))
        return self

    def predict(self, X):
        return np.full(len(X), self._coef or 0.0)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **kwargs):
        return self


def test_id_column_absent_from_feature_columns():
    schema = SessionSchema(
        roles={"id": "id", "x": "feature", "y": "target", "g": "group"}
    )
    assert "id" not in schema.features()
    assert "g" not in schema.features()
    assert schema.target() == "y"
    assert schema.group() == "g"


def test_group_split_no_leakage_across_sets():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "g": np.repeat(np.arange(20), 10),
            "y": rng.normal(size=n),
        }
    )
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="y",
        feature_columns=["x"],
        test_size=0.25,
        random_state=0,
        cv_splits=3,
        group_column="g",
    )
    result = Trainer().train(df, cfg)
    # Reconstruct split via trainer internals through held-out sizes
    assert result.train_size > 0 and result.test_size > 0
    from ml_studio.core.training.cv_runner import split_data

    X = df[["x"]]
    y = df["y"]
    groups = df["g"]
    Xtr, Xte, ytr, yte = split_data(X, y, cfg, groups=groups)
    train_groups = set(groups.loc[Xtr.index])
    test_groups = set(groups.loc[Xte.index])
    assert train_groups.isdisjoint(test_groups)


def test_time_index_chronological_split():
    n = 100
    df = pd.DataFrame(
        {
            "t": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": np.arange(n, dtype=float),
            "y": np.arange(n, dtype=float) * 0.5,
        }
    )
    # Shuffle rows so chronological order must be restored by time_column
    df = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="y",
        feature_columns=["x"],
        test_size=0.2,
        random_state=1,
        cv_splits=3,
        time_column="t",
        is_time_series=True,
    )
    from ml_studio.core.training.cv_runner import split_data

    Xtr, Xte, ytr, yte = split_data(df[["x"]], df["y"], cfg, time_index=df["t"])
    assert df.loc[Xtr.index, "t"].max() <= df.loc[Xte.index, "t"].min()


def test_sample_weight_reaches_fit(monkeypatch):
    from ml_studio.core.training import trainer as trainer_mod
    from ml_studio.core.training import cv_runner as cv_mod

    spy = _SpyEstimator()
    monkeypatch.setattr(trainer_mod, "get_model", lambda *a, **k: spy)
    monkeypatch.setattr(
        trainer_mod, "cross_val_score_leakfree", lambda *a, **k: np.array([0.5, 0.4])
    )
    # Confirm fit_with_weights forwards sample_weight
    assert "sample_weight" in inspect.signature(spy.fit).parameters
    n = 80
    df = pd.DataFrame(
        {
            "x": np.linspace(0, 1, n),
            "w": np.linspace(1, 3, n),
            "y": np.linspace(0, 1, n) + 0.1,
        }
    )
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="y",
        feature_columns=["x"],
        test_size=0.25,
        random_state=2,
        cv_splits=2,
        weight_column="w",
    )
    Trainer().train(df, cfg)
    assert spy.sample_weight_ is not None
    assert len(np.asarray(spy.sample_weight_)) > 0
    # Direct unit check of the helper used by Trainer
    other = _SpyEstimator()
    cv_mod.fit_with_weights(other, df[["x"]], df["y"], df["w"])
    assert other.sample_weight_ is not None


def test_suggest_roles_id_and_time():
    df = pd.DataFrame(
        {
            "customer_id": np.arange(50),
            "ts": pd.date_range("2021-01-01", periods=50, freq="h"),
            "x": np.random.default_rng(0).normal(size=50),
            "y": np.random.default_rng(1).normal(size=50),
        }
    )
    roles, suggestions = suggest_roles(df)
    assert roles["customer_id"] == "id"
    assert roles["ts"] == "time_index"
    assert any("ID" in s.message or "id" in s.message.lower() for s in suggestions)
