"""Tests for redesigned 5-step TrainPage wizard, Progress modal, and AutoML dialog."""

from __future__ import annotations

import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import create_container
from ml_studio.app.theme import ThemeMode
from ml_studio.core.training.automl import LeaderboardEntry
from ml_studio.core.training.task import TaskType
from ml_studio.gui.dialogs.automl_leaderboard import AutoMLLeaderboardDialog
from ml_studio.gui.pages.train_page import TrainPage
from ml_studio.gui.widgets.task_progress import TaskProgressPanel


@pytest.fixture()
def train_page(qtbot):
    page = TrainPage(create_container(AppConfig()))
    qtbot.addWidget(page)
    return page


def _entries() -> list[LeaderboardEntry]:
    return [
        LeaderboardEntry(1, "ridge", "Ridge", 0.5824, 0.0254, 0.6253, 0.02, 0.0008),
        LeaderboardEntry(2, "linear_regression", "Linear Regression", 0.5821, 0.0258, 0.6252, 0.01, 0.0009),
        LeaderboardEntry(3, "knn_regressor", "KNN Regressor", -0.0993, 0.0150, -0.0218, 0.01, 0.0031),
    ]


def test_task_cards_sync_and_suggestion_banner(train_page):
    train_page.set_dataset("housing", ["a", "b", "price"], "price", TaskType.REGRESSION)
    assert train_page.get_task() == TaskType.REGRESSION
    assert not train_page._task_panel._cards["REGRESSION"]._badge.isHidden()
    assert "price" in train_page._task_panel._banner.text()

    train_page._task_panel.task_selected.emit(TaskType.CLASSIFICATION.value)
    assert train_page.get_task() == TaskType.CLASSIFICATION


def test_data_step_feature_chips_select_all_and_clear(train_page):
    train_page.set_dataset("housing", ["a", "b", "c", "price"], "price", TaskType.REGRESSION)
    assert len(train_page._data_panel._chips) == 3
    assert "3 OF 3 SELECTED" in train_page._data_panel._feat_eyebrow.text()

    train_page._data_panel._bulk_set_features(False)
    assert "0 OF 3 SELECTED" in train_page._data_panel._feat_eyebrow.text()
    assert train_page.build_config() is None

    train_page._data_panel._bulk_set_features(True)
    assert "3 OF 3 SELECTED" in train_page._data_panel._feat_eyebrow.text()
    assert train_page.build_config().feature_columns == ["a", "b", "c"]


def test_model_step_slider_tune_cards_and_sidebar_visibility(train_page):
    train_page.set_dataset("housing", ["a", "b", "price"], "price", TaskType.REGRESSION)
    train_page._model_panel.set_row_count(1000)
    train_page._test_spin.setValue(0.25)
    assert "750 train rows" in train_page._model_panel._rows_hint.text()

    train_page._tune_panel.tune_selected.emit("Optuna")
    assert train_page._tune_trials.isEnabled()

    train_page._goto_step(0)
    assert not train_page._setup_sidebar.isHidden()
    assert train_page._setup_sidebar._val_labels["target"].text() == "—"

    train_page._goto_step(4)
    assert train_page._setup_sidebar.isHidden()
    assert train_page._next_btn.text() == "Start training"


def test_task_progress_automl_slots_and_activity_log(qtbot):
    panel = TaskProgressPanel()
    qtbot.addWidget(panel)
    panel.begin("AutoML leaderboard", "REGRESSION · 3-fold CV")
    panel.update(15, "[1/3] ElasticNet — starting 3-fold CV on 2,400 rows…")
    assert len(panel._slots) == 3
    assert panel._step.text() == "Model 1 of 3"
    assert panel._pct_lbl.text() == "15%"

    panel.update(45, "[1/3] ElasticNet done — CV=0.4038±0.0067 test=0.4466 (0.1s)")
    assert panel._slots[0]._icon._state == "done"
    assert "CV 0.4038" in panel._slots[0]._detail_lbl.text()
    panel.end()


def test_automl_leaderboard_dialog_recommendation_and_theme_roundtrip(qtbot, train_page):
    dlg = AutoMLLeaderboardDialog(_entries(), [])
    qtbot.addWidget(dlg)
    assert dlg._table.rowCount() == 3
    assert dlg._train_btn.text() == "Train Ridge"

    dlg._table.selectRow(1)
    dlg._sync_train_button()
    assert dlg._train_btn.text() == "Train Linear Regression"

    train_page.show_automl_leaderboard(_entries())
    assert train_page._automl_table.rowCount() == 3
    assert train_page._automl_tune_btn.isEnabled()

    train_page.set_theme_mode(ThemeMode.LIGHT)
    train_page.set_theme_mode(ThemeMode.DARK)


def test_compact_window_preserves_algo_heights_and_non_overlapping_step5(qtbot, train_page):
    train_page.set_dataset("iris", ["a", "b", "c", "d", "target"], "target", TaskType.CLASSIFICATION)
    train_page.resize(840, 620)
    train_page.show()
    train_page._goto_step(2)
    qtbot.wait(20)
    for btn in train_page._model_panel._algo_btns.values():
        assert btn.height() >= 30

    train_page._goto_step(4)
    qtbot.wait(20)
    assert train_page._sum_model.height() >= 16
    assert train_page._automl_tune_btn.y() >= train_page._automl_table.geometry().bottom()
