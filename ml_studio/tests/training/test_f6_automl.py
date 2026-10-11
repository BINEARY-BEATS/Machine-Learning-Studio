"""F6 — AutoML leaderboard: leak-free CV, failures, cancel, determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.automl import AutoMLRunner
from ml_studio.core.training.task import TaskType


def _tiny_clf(n=80, seed=0):
    X, y = make_classification(
        n_samples=n,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        random_state=seed,
    )
    cols = [f"f{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="y")


def test_leaderboard_sorted_descending():
    X, y = _tiny_clf()
    result = AutoMLRunner(
        TaskType.CLASSIFICATION,
        max_models=3,
        n_cv_splits=2,
        max_runtime_seconds=120,
        random_state=0,
    ).run(X, y, preprocessing=Pipeline(steps=[]), target_column="y")
    assert result.entries
    scores = [e.cv_score for e in result.entries]
    assert scores == sorted(scores, reverse=True)
    assert result.entries[0].rank == 1
    assert result.best_model_id == result.entries[0].model_id


def test_failures_recorded_not_raised(monkeypatch):
    X, y = _tiny_clf()
    from ml_studio.core.training import automl as automl_mod

    real_get = automl_mod.get_model
    calls = {"n": 0}

    def flaky_get(model_id, **params):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated fit failure")
        return real_get(model_id, **params)

    monkeypatch.setattr(automl_mod, "get_model", flaky_get)
    result = AutoMLRunner(
        TaskType.CLASSIFICATION,
        max_models=3,
        n_cv_splits=2,
        max_runtime_seconds=120,
        random_state=0,
    ).run(X, y, preprocessing=None, target_column="y")
    assert result.failures
    assert any("simulated fit failure" in f.error for f in result.failures)
    assert result.entries  # later models still succeed


def test_cancel_stops_within_one_model():
    X, y = _tiny_clf(n=120)
    runner = AutoMLRunner(
        TaskType.CLASSIFICATION,
        max_models=5,
        n_cv_splits=2,
        max_runtime_seconds=300,
        random_state=0,
    )
    started: list[str] = []

    def on_progress(pct: int, msg: str) -> None:
        if "starting" in msg.lower():
            started.append(msg)
            if len(started) >= 1:
                runner.cancel()

    result = runner.run(
        X, y, preprocessing=None, target_column="y", progress_callback=on_progress
    )
    attempted = len(result.entries) + len(result.failures)
    assert attempted <= 1
    assert len(started) <= 1


def test_deterministic_with_random_state():
    X, y = _tiny_clf(seed=1)
    kwargs = dict(
        task=TaskType.CLASSIFICATION,
        max_models=2,
        n_cv_splits=2,
        max_runtime_seconds=120,
        random_state=42,
    )
    a = AutoMLRunner(**kwargs).run(X, y, preprocessing=None, target_column="y")
    b = AutoMLRunner(**kwargs).run(X, y, preprocessing=None, target_column="y")
    assert [e.model_id for e in a.entries] == [e.model_id for e in b.entries]
    assert np.allclose(
        [e.cv_score for e in a.entries],
        [e.cv_score for e in b.entries],
        atol=1e-9,
    )


def test_unsupervised_raises():
    X, y = _tiny_clf()
    with pytest.raises(ValueError, match="supervised"):
        AutoMLRunner(TaskType.CLUSTERING, max_models=2).run(X, y)
    with pytest.raises(ValueError, match="supervised"):
        AutoMLRunner(TaskType.ANOMALY_DETECTION, max_models=2).run(X, y)


def test_candidates_cheapest_first():
    X, y = _tiny_clf()
    runner = AutoMLRunner(
        TaskType.CLASSIFICATION,
        max_models=2,
        n_cv_splits=2,
        random_state=0,
    )
    ids = [mid for mid, _ in runner._candidate_models()]
    from ml_studio.core.training.registry import MODEL_REGISTRY

    costs = [MODEL_REGISTRY[i].cost for i in ids]
    order = {"low": 0, "medium": 1, "high": 2}
    assert [order[c] for c in costs] == sorted(order[c] for c in costs)
