"""Tests for redesigned first-launch Welcome and returning-user Pipeline Home screens."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest
from PyQt6.QtCore import Qt

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.app.theme import ThemeMode, build_stylesheet
from ml_studio.core.experiments import ExperimentRun
from ml_studio.gui.main_window import MainWindow
from ml_studio.gui.pages.home import HomePage
from ml_studio.gui.pages.home_state import sample_dataset_path


def _make_sample_runs() -> list[ExperimentRun]:
    reg_run = ExperimentRun(
        run_id="r1",
        model_name="Linear Regression",
        model_id="linear_regression",
        task="REGRESSION",
        dataset_name="california_housing",
        target="MedHouseVal",
        metrics={"r2": 0.5758, "mae": 0.5332, "rmse": 0.7456, "median_ae": 0.4102},
        cv_mean=0.6115,
        cv_std=0.02,
        duration_sec=0.6,
        train_rows=16512,
        test_rows=4128,
        timestamp=datetime(2026, 11, 22, 10, 46, 15, tzinfo=timezone.utc),
        verdict={"level": "good"},
    )
    anom_run = ExperimentRun(
        run_id="r2",
        model_name="Isolation Forest",
        model_id="isolation_forest",
        task="ANOMALY_DETECTION",
        dataset_name="california_housing",
        target="MedHouseVal",
        metrics={},
        cv_mean=None,
        cv_std=None,
        duration_sec=0.9,
        train_rows=20640,
        test_rows=0,
        timestamp=datetime(2026, 11, 22, 10, 45, 16, tzinfo=timezone.utc),
        verdict={},
    )
    return [reg_run, anom_run]


def test_home_stylesheet_contains_home_selectors():
    for mode in (ThemeMode.DARK, ThemeMode.LIGHT):
        qss = build_stylesheet(mode)
        for selector in (
            "#HomeSampleCard",
            "#WelcomeStepCard",
            "#SupportedTasksBar",
            "#PipelineCanvas",
            "#SuggestedNextPill",
            "#HomeTelemetryCard",
            "#HomeMetricBox",
        ):
            assert selector in qss


def test_home_first_launch_welcome_view(qtbot):
    container = AppContainer(AppConfig())
    page = HomePage(container)
    qtbot.addWidget(page)
    controller = MagicMock()
    controller.current_dataset = None
    controller.predictor = None
    controller.registry.list_models.return_value = []
    page.refresh_stats(controller, {})

    assert page._stack.currentIndex() == 0
    labels = [lbl.text() for lbl in page._welcome_view.findChildren(type(page._compat_project))]
    joined = " | ".join(labels)
    assert "WELCOME TO ML STUDIO" in joined
    assert "Try the sample dataset" in joined
    assert "WHAT YOU WILL DO" in joined
    assert "SUPPORTED TASKS" in joined

    emitted = []
    page.load_sample_requested.connect(lambda: emitted.append("sample"))
    qtbot.mouseClick(page._welcome_view.load_sample_btn, Qt.MouseButton.LeftButton)
    assert emitted == ["sample"]


def test_home_returning_user_pipeline_view(qtbot):
    container = AppContainer(AppConfig())
    page = HomePage(container)
    qtbot.addWidget(page)

    cols = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude", "MedHouseVal",
    ]
    ds = MagicMock()
    ds.name = "california_housing"
    ds.row_count = 20640
    ds.column_count = 9
    ds.target_column = "MedHouseVal"
    ds.dataframe = pd.DataFrame([{c: 1.0 for c in cols}])

    schema = MagicMock()
    schema.target.return_value = "MedHouseVal"
    schema.roles = {c: ("target" if c == "MedHouseVal" else "feature") for c in cols}

    m1 = MagicMock(name="Linear Regression", version=1, tags=[])
    m1.name = "Linear Regression"
    m2 = MagicMock(name="Isolation Forest", version=1, tags=[])
    m2.name = "Isolation Forest"

    controller = MagicMock()
    controller.current_dataset = ds
    controller.session_schema = schema
    controller.predictor = MagicMock()
    controller.registry.list_models.return_value = [m1, m2]

    eval_page = MagicMock()
    eval_page.get_runs.return_value = _make_sample_runs()
    prepare_page = MagicMock()
    prepare_page.pipeline.steps = []
    models_page = MagicMock()
    models_page._serve_process = None

    page.refresh_stats(controller, {"evaluate": eval_page, "prepare": prepare_page, "models": models_page})
    assert page._stack.currentIndex() == 1

    pv = page._pipeline_view
    assert pv._title_lbl.text() == "California housing price model"
    assert pv._meta_target.text() == "MedHouseVal"
    assert "20,640 rows × 9 columns" in pv._stages._data_dims.text()
    assert "8 features · 1 target" in pv._stages._data_roles_lbl.text()
    assert "0 pipeline steps" in pv._stages._prepare_count.text()
    assert not pv._canvas.suggested_pill.isHidden()
    assert "2 experiments" in pv._stages._train_count.text()
    assert pv._stages.gauge._value_text == "0.576"
    assert pv._stages.gauge._sub_text == "R²"
    assert "0.6115" in pv._stages._eval_cv.text()
    assert pv._stages._eval_verdict.text() == "Good"
    assert pv._stages._predict_status.text() == "ready"
    assert "Linear Regression v1" in pv._stages._predict_model.text()
    assert "2 registered models, both active. Local API is stopped." == pv._api_summary.text()

    # Check data/predict tab routing & theme switch
    tabs_hit = []
    page.predict_tab_requested.connect(tabs_hit.append)
    page.data_tab_requested.connect(lambda i: tabs_hit.append(("data", i)))
    pv._stages.predict_card.findChildren(type(pv.new_btn))[2].click()  # Forecast chip
    assert 2 in tabs_hit

    page.set_theme_mode(ThemeMode.LIGHT)
    assert page._mode == ThemeMode.LIGHT


def test_home_prepare_configured_hides_suggested_pill(qtbot):
    container = AppContainer(AppConfig())
    page = HomePage(container)
    qtbot.addWidget(page)
    ds = MagicMock()
    ds.name = "demo"
    ds.row_count = 100
    ds.column_count = 4
    ds.target_column = "y"
    ds.dataframe = pd.DataFrame({"a": [1], "b": [2], "c": [3], "y": [0]})
    controller = MagicMock()
    controller.current_dataset = ds
    controller.session_schema = None
    controller.predictor = None
    controller.registry.list_models.return_value = []
    prepare_page = MagicMock()
    prepare_page.pipeline.steps = [MagicMock()]
    page.refresh_stats(controller, {"prepare": prepare_page})
    assert page._pipeline_view._canvas.suggested_pill.isHidden()
    assert page._pipeline_view._stages.add_step_btn.text() == "Edit steps"


def test_sample_dataset_path_exists():
    assert sample_dataset_path().exists()


def test_main_window_home_wires_actions(qtbot):
    win = MainWindow(AppContainer(AppConfig()))
    qtbot.addWidget(win)
    assert win._theme == ThemeMode.DARK
    home = win._pages["home"]
    assert home._stack.currentIndex() == 0
    win._open_data_tab(1)
    assert win._current_page == "data"
    win._open_predict_tab(3)
    assert win._current_page == "predict"
