"""Tests for the redesigned EvaluatePage components, charts, banners, and tabs."""

from __future__ import annotations

from datetime import datetime

import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.app.theme import ThemeMode
from ml_studio.core.evaluation.verdict import Verdict
from ml_studio.gui.pages.evaluate_charts_widgets import (
    ConfusionMatrixCard,
    EvalScatterCard,
    FeatureImportanceCard,
)
from ml_studio.gui.pages.evaluate_page import EvaluatePage, ExperimentRun


@pytest.fixture
def container() -> AppContainer:
    return AppContainer(AppConfig())


def _sample_runs() -> list[ExperimentRun]:
    cluster = ExperimentRun(
        run_id="c1",
        model_name="KMeans",
        model_id="kmeans",
        task="clustering",
        dataset_name="titanic",
        target="",
        metrics={
            "n_clusters": 3,
            "silhouette": 0.6975,
            "davies_bouldin": 0.3501,
            "cluster_profile": [{"cluster": 0, "size": 78, "means": {"age": 24.5}}],
        },
        cv_mean=None,
        cv_std=None,
        duration_sec=0.2,
        train_rows=159,
        test_rows=0,
        timestamp=datetime(2026, 11, 23, 11, 55, 51),
        verdict=Verdict(level="fair", reasons=["Unsupervised run: supervised quality checks were skipped."]),
    )
    reg = ExperimentRun(
        run_id="r1",
        model_name="KNN Regressor",
        model_id="knn_regressor",
        task="regression",
        dataset_name="iris",
        target="y",
        metrics={"r2": 0.9886, "mae": 0.0267},
        cv_mean=0.9250,
        cv_std=None,
        duration_sec=0.1,
        train_rows=120,
        test_rows=30,
        timestamp="2026-11-23T11:50:31",
        eval_artifacts={
            "pred_vs_actual": {"actual": [1.0, 2.0, 3.0], "predicted": [1.1, 1.9, 3.1]},
            "residuals": {"residuals": [0.1, -0.1, 0.1], "index": [0, 1, 2]},
            "importance": {"features": ["petal_len", "sepal_len"], "importances": [0.7, 0.2]},
        },
        verdict=Verdict(
            level="fair",
            reasons=["Beats baseline by 0.991.", "Small data: 120 train rows for 4 features."],
            suggestions=["Collect more rows before trusting these scores."],
        ),
    )
    cls_run = ExperimentRun(
        run_id="l1",
        model_name="Logistic Regression",
        model_id="logistic_regression",
        task="classification",
        dataset_name="iris",
        target="target",
        metrics={
            "f1": 0.9666,
            "accuracy": 0.9667,
            "per_class": {
                "0": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 10},
                "1": {"precision": 1.0, "recall": 0.9, "f1-score": 0.9474, "support": 10},
                "2": {"precision": 0.9091, "recall": 1.0, "f1-score": 0.9524, "support": 10},
            },
        },
        cv_mean=0.9580,
        cv_std=None,
        duration_sec=2.7,
        train_rows=120,
        test_rows=30,
        timestamp="2026-11-23T11:48:59",
        eval_artifacts={
            "confusion_matrix": {"matrix": [[10, 0, 0], [0, 9, 1], [0, 0, 10]], "labels": ["0", "1", "2"]},
            "importance": {"features": ["petal_len", "petal_wid"], "importances": [0.8, 0.5]},
        },
    )
    return [cluster, reg, cls_run]


def test_run_combo_and_history_bidirectional_sync(qtbot, container):
    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.set_runs(_sample_runs())

    assert page._run_combo.count() == 3
    assert page._task_badge.text() == "Clustering"
    assert page._cv_card._value.text() == "—"

    page._run_combo.setCurrentIndex(1)
    assert page._leaderboard.currentRow() == 1
    assert page.selected_run().model_name == "KNN Regressor"
    assert page._task_badge.text() == "Regression"
    assert page._primary_card._value.text() == "0.9886"

    page._leaderboard.selectRow(2)
    assert page._run_combo.currentIndex() == 2
    assert page._task_badge.text() == "Classification"


def test_verdict_banner_bullet_classification(qtbot, container):
    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.set_runs(_sample_runs())
    page._leaderboard.selectRow(1)

    banner = page._verdict_banner
    assert "FAIR" in banner._chip.text()
    assert banner._chip.property("level") == "fair"
    assert len(banner._bullet_glyphs) == 3
    assert [g.text() for g in banner._bullet_glyphs] == ["✓", "!", "→"]


def test_ai_banner_offline_details_and_retry_success(qtbot, container):
    class _FailProv:
        def explain(self, prompt: str) -> str:
            raise ConnectionRefusedError("Ollama is not running at localhost:11434")

    class _OkProv:
        def explain(self, prompt: str) -> str:
            return "Strong separation on test fold."

    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.set_runs(_sample_runs())

    out_err = page.explain_results(provider=_FailProv())
    assert "unavailable" in out_err.lower()
    assert not page._ai_banner.isHidden()
    assert page._ai_banner.objectName() == "EvalAiWarnBanner"
    assert page._ai_banner._detail_lbl.isHidden()

    page._ai_banner._details_btn.click()
    assert not page._ai_banner._detail_lbl.isHidden()

    retries: list[bool] = []
    page._ai_banner.retry_requested.connect(lambda: retries.append(True))
    page._ai_banner._retry_btn.click()
    assert retries == [True]

    out_ok = page.explain_results(provider=_OkProv())
    assert "Strong separation" in out_ok
    assert page._ai_banner.objectName() == "EvalAiOkBanner"
    assert not page._ai_explain_label.isHidden()

    page._ai_banner._close_btn.click()
    assert page._ai_banner.isHidden()


def test_per_class_macro_average_and_struggle_insight(qtbot, container):
    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.set_runs(_sample_runs())

    # Clustering run shows Clusters, hides Per-class
    assert page._tabs.is_tab_visible(4)
    assert not page._tabs.is_tab_visible(2)

    page._leaderboard.selectRow(2)
    assert page._tabs.is_tab_visible(2)
    assert not page._tabs.is_tab_visible(4)

    tbl = page._per_class_table
    assert tbl.rowCount() == 4
    assert tbl.item(3, 0).text() == "Macro average"
    assert tbl.item(3, 3).data(0x0100) == "macro"
    assert "Where it struggles:" in page._per_class_insight.text()
    assert "class 1" in page._per_class_insight.text()


def test_backtest_empty_cta_and_populated_switch(qtbot, container):
    page = EvaluatePage(container)
    qtbot.addWidget(page)
    runs = _sample_runs()
    page.set_runs(runs)
    assert page._backtest_host.currentIndex() == 0

    navs: list[str] = []
    page.navigate_requested.connect(navs.append)
    page._backtest_host._go_train_btn.click()
    assert navs == ["train"]

    runs[1].metrics["backtest"] = {
        "windows": [
            {"window": 1, "train_rows": 80, "cutoff": "2026-01", "mae": 1.1, "rmse": 1.4, "smape": 5.0, "mase_naive": 0.7, "mase_seasonal": 0.8},
            {"window": 2, "train_rows": 90, "cutoff": "2026-02", "mae": 0.9, "rmse": 1.2, "smape": 4.2, "mase_naive": 0.6, "mase_seasonal": 0.7},
        ]
    }
    page.set_runs(runs)
    page._leaderboard.selectRow(1)
    assert page._backtest_host.currentIndex() == 1
    assert page._backtest_table.rowCount() == 2


def test_charts_regression_classification_and_theme_roundtrip(qtbot, container):
    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.set_runs(_sample_runs())

    page._leaderboard.selectRow(1)
    assert any(isinstance(c, EvalScatterCard) for c in page._chart_cards)
    assert any(isinstance(c, FeatureImportanceCard) for c in page._chart_cards)

    page._leaderboard.selectRow(2)
    assert any(isinstance(c, ConfusionMatrixCard) for c in page._chart_cards)
    assert any(isinstance(c, FeatureImportanceCard) for c in page._chart_cards)

    page.set_theme_mode(ThemeMode.DARK)
    assert page._mode == ThemeMode.DARK
    assert page._verdict_banner._mode == ThemeMode.DARK
    assert page._ai_banner._mode == ThemeMode.DARK

    page.set_theme_mode(ThemeMode.LIGHT)
    assert page._mode == ThemeMode.LIGHT
    assert page._history_delegate._mode == ThemeMode.LIGHT
