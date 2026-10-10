"""F1 evaluation metrics, curves, and EvaluatePage chart acceptance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge

from ml_studio.core.evaluation.curves import (
    _MAX_POINTS,
    build_eval_artifacts,
    pred_vs_actual,
    roc_curve_data,
)
from ml_studio.core.evaluation.metrics import compute_metrics
from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig


def test_roc_auc_binary_logistic():
    X, y = make_classification(n_samples=200, n_features=5, n_informative=3, random_state=0)
    model = LogisticRegression(max_iter=500).fit(X, y)
    proba = model.predict_proba(X)
    pred = model.predict(X)
    m = compute_metrics(TaskType.CLASSIFICATION, y_true=y, y_pred=pred, y_proba=proba)
    assert "roc_auc" in m
    assert 0.5 <= m["roc_auc"] <= 1.0
    assert "balanced_accuracy" in m
    assert "per_class" in m
    assert "log_loss" in m


def test_roc_auc_multiclass_logistic():
    X, y = make_classification(
        n_samples=240,
        n_features=6,
        n_informative=4,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=1,
    )
    model = LogisticRegression(max_iter=800).fit(X, y)
    proba = model.predict_proba(X)
    pred = model.predict(X)
    m = compute_metrics(TaskType.CLASSIFICATION, y_true=y, y_pred=pred, y_proba=proba)
    assert "roc_auc" in m
    assert m["roc_auc"] > 0.5


def test_regression_extra_metrics():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.1, 1.9, 3.2, 3.8])
    m = compute_metrics(TaskType.REGRESSION, y_true=y, y_pred=p)
    assert "median_ae" in m
    assert "residual_mean" in m
    assert "residual_std" in m
    assert "mape" in m


def test_curve_shapes_and_cap():
    y = np.array([0, 0, 1, 1, 0, 1])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.3, 0.7], [0.7, 0.3], [0.1, 0.9]])
    roc = roc_curve_data(y, proba)
    assert len(roc["fpr"]) == len(roc["tpr"])
    assert roc["n_points"] <= _MAX_POINTS
    huge_y = np.arange(20_000, dtype=float)
    huge_p = huge_y + np.random.RandomState(0).randn(20_000)
    pva = pred_vs_actual(huge_y, huge_p)
    assert pva["n_points"] <= 5000


def test_trainer_eval_artifacts_and_registry(tmp_path: Path):
    X, y = make_classification(
        n_samples=120, n_features=5, n_informative=3, n_redundant=1, random_state=2
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["target"] = y
    cfg = TrainingConfig(
        task=TaskType.CLASSIFICATION,
        model_id="logistic_regression",
        target_column="target",
        feature_columns=[f"f{i}" for i in range(X.shape[1])],
        cv_splits=2,
        hyperparameters={},
    )
    result = Trainer().train(df, cfg)
    assert "roc_auc" in result.metrics
    assert result.eval_artifacts
    assert "confusion_matrix" in result.eval_artifacts
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.register(result, name="clf")
    art = Path(mv.artifact_dir) / "eval_artifacts.json"
    assert art.exists()
    payload = json.loads(art.read_text(encoding="utf-8"))
    assert "confusion_matrix" in payload


@pytest.fixture
def container():
    from ml_studio.app.config import AppConfig
    from ml_studio.app.container import AppContainer

    return AppContainer(AppConfig())


def test_evaluate_page_renders_charts_offscreen(container, qtbot):
    from ml_studio.gui.pages.evaluate_page import EvaluatePage, ExperimentRun

    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.show()

    X, y = make_classification(
        n_samples=80, n_features=4, n_informative=2, n_redundant=1, random_state=3
    )
    model = LogisticRegression(max_iter=300).fit(X, y)
    pred = model.predict(X)
    proba = model.predict_proba(X)
    arts = build_eval_artifacts(
        "CLASSIFICATION",
        y_true=y,
        y_pred=pred,
        y_proba=proba,
        model=model,
        X_test=pd.DataFrame(X, columns=["a", "b", "c", "d"]),
    )
    run = ExperimentRun(
        run_id="1",
        model_name="lr",
        model_id="logistic_regression",
        task="CLASSIFICATION",
        dataset_name="d",
        target="y",
        metrics={"f1": 0.9, "accuracy": 0.91, "per_class": {"0": {"precision": 1, "recall": 1, "f1-score": 1, "support": 1}}},
        cv_mean=0.9,
        cv_std=0.01,
        duration_sec=1.0,
        train_rows=60,
        test_rows=20,
        eval_artifacts=arts,
    )
    page._runs = [run]
    page._refresh_leaderboard()
    page._show_run_detail(run)
    assert page._chart_cards
    for card in page._chart_cards:
        n = getattr(card, "_data", {}).get("n_points")
        if n is not None:
            assert n <= 5000

    Xr, yr = make_regression(n_samples=60, n_features=3, random_state=4)
    reg = Ridge().fit(Xr, yr)
    pr = reg.predict(Xr)
    arts_r = build_eval_artifacts(
        "REGRESSION",
        y_true=yr,
        y_pred=pr,
        model=reg,
        X_test=pd.DataFrame(Xr, columns=["a", "b", "c"]),
    )
    run_r = ExperimentRun(
        run_id="2",
        model_name="ridge",
        model_id="ridge",
        task="REGRESSION",
        dataset_name="d",
        target="y",
        metrics={"r2": 0.8},
        cv_mean=0.7,
        cv_std=0.02,
        duration_sec=1.0,
        train_rows=48,
        test_rows=12,
        eval_artifacts=arts_r,
    )
    page._show_run_detail(run_r)
    assert page._chart_cards
    for card in page._chart_cards:
        n = getattr(card, "_data", {}).get("n_points")
        if n is not None:
            assert n <= 5000
