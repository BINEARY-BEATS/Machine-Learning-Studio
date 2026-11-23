"""Tests for the redesigned PredictPage UI, tabs, banners, charts, and theme toggling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtWidgets import QGridLayout, QLabel

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.app.theme import ThemeMode
from ml_studio.core.dataset import Dataset
from ml_studio.core.persistence.serializer import InferencePipeline
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.core.training.task import TaskType
from ml_studio.gui.pages.predict_page import PredictPage


@pytest.fixture
def container() -> AppContainer:
    return AppContainer(AppConfig())


def _mock_housing_predictor():
    schema = {
        "MedInc": {"kind": "numeric", "min": 0.5, "max": 15.0, "ref": 8.32, "nullable": False},
        "HouseAge": {"kind": "numeric", "min": 1.0, "max": 52.0, "ref": 41.0, "nullable": False},
        "AveRooms": {"kind": "numeric", "min": 1.0, "max": 20.0, "ref": 6.5, "nullable": False},
        "Population": {"kind": "numeric", "min": 5.0, "max": 9000.0, "ref": 1167.0, "nullable": False},
    }
    cols = list(schema.keys())

    def _coerce(row):
        errs = {k: "Required value is missing." for k, v in row.items() if str(v).strip() == ""}
        if errs:
            raise ValueError(errs)
        return {k: float(v) for k, v in row.items()}

    pipe = MagicMock(spec=InferencePipeline)
    pipe.estimator = type("LinearRegression", (), {})()
    pipe.feature_schema = schema
    pipe.feature_columns = cols
    pipe.input_feature_columns = cols
    pipe.target_column = "MedHouseVal"
    pipe.default_horizon = 14
    pipe.coerce_row.side_effect = _coerce

    pred = MagicMock()
    pred.pipeline = pipe
    pred.predict_single.return_value = SimpleNamespace(prediction=4.2185, probabilities=None, explanation=None)
    return pred, cols


def test_header_badge_combo_and_forecast_time_series_chip(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    assert page._model_badge.property("loaded") == "false"
    assert page._empty.isVisibleTo(page) is False or not page._empty.isHidden()

    pred, cols = _mock_housing_predictor()
    page.bind_predictor(pred, cols, TaskType.REGRESSION)

    assert page._model_badge.property("loaded") == "true"
    assert "Model loaded" in page._model_badge.text()
    assert page._model_combo.count() >= 1
    badges = [lbl.text() for lbl in page._tabs.findChildren(QLabel) if lbl.objectName() == "PredTabBadge"]
    assert "time series" in badges


def test_single_two_column_grid_typical_values_and_error_banner(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    pred, cols = _mock_housing_predictor()
    page.bind_predictor(pred, cols, TaskType.REGRESSION)

    assert isinstance(page._inputs_layout, QGridLayout)
    assert page._inputs_layout.columnCount() == 2

    page._run_single()
    assert not page._single_alert.isHidden()
    assert page._single_alert._details_lbl.isHidden()
    page._single_alert._details_btn.click()
    assert not page._single_alert._details_lbl.isHidden()
    assert page._inputs["MedInc"].property("error") is True

    page._fill_typical_btn.click()
    assert page._inputs["MedInc"].text() == "8.32"
    assert page._single_alert.isHidden()

    page._run_single()
    assert page._result_hero.text() == "4.2185"
    assert "Prediction: 4.2185" in page._result_label.text()


def test_batch_dropzone_and_required_column_chips(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    pred, cols = _mock_housing_predictor()
    page.bind_predictor(pred, cols, TaskType.REGRESSION)

    assert not page._batch_run.isEnabled()
    chips = [lbl.text() for lbl in page._batch_chips_host.findChildren(QLabel) if lbl.objectName() == "PredColumnChip"]
    assert chips == cols
    assert "MedHouseVal" in page._batch_target_hint.text()

    page._batch_dropzone.file_dropped.emit("C:/tmp/batch_input.csv")
    assert page._batch_path.text().endswith("batch_input.csv")
    assert page._batch_run.isEnabled()


def test_forecast_warning_banner_and_empty_chart_stack(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    pred, cols = _mock_housing_predictor()
    page.bind_predictor(pred, cols, TaskType.REGRESSION)

    assert not page._forecast_warn.isHidden()
    assert page._forecast_chart_stack.currentIndex() == 0

    page.bind_predictor(pred, cols, TaskType.TIME_SERIES)
    assert page._forecast_warn.isHidden()


def test_explain_checklist_and_importance_bar_chart_with_narrative(qtbot, container):
    rng = np.random.default_rng(7)
    x1 = rng.normal(0, 1, size=60)
    x2 = rng.normal(0, 1, size=60)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": 3.0 * x1 + 0.05 * x2 + rng.normal(0, 0.1, size=60)})
    ds = Dataset(_dataframe=df, name="synth_ds", target_column="y")

    cfg = TrainingConfig(task=TaskType.REGRESSION, model_id="linear_regression", target_column="y", feature_columns=["x1", "x2"])
    res = Trainer().train(df, cfg)
    from ml_studio.core.inference.predictor import Predictor
    from ml_studio.core.persistence.model_registry import _pipeline_from_result

    page = PredictPage(container)
    qtbot.addWidget(page)
    page._resolve_controller = lambda: SimpleNamespace(registry=None, current_dataset=ds, current_result=res)
    page.bind_predictor(Predictor(_pipeline_from_result(res)), ["x1", "x2"], TaskType.REGRESSION)

    assert page._explain_stack.currentIndex() == 0
    assert "Model loaded" in page._explain_chk_model.text()
    assert "synth_ds" in page._explain_chk_data.text()
    assert "y" in page._explain_chk_target.text()

    page._run_importance()
    assert page._explain_stack.currentIndex() == 1
    assert len(page._importance_chart._items) == 2
    assert page._importance_table.rowCount() == 2
    assert "x1" in page._explain_insights.text()


def test_drift_error_banner_legend_and_theme_roundtrip(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    pred, cols = _mock_housing_predictor()
    page.bind_predictor(pred, cols, TaskType.REGRESSION)

    page._run_drift()
    assert not page._drift_error_banner.isHidden()
    assert page._drift_path.property("error") is True
    assert len(page._drift_legend_lbls) == 3

    page.set_theme_mode(ThemeMode.DARK)
    assert page._mode == ThemeMode.DARK
    assert page._single_alert._mode == ThemeMode.DARK
    page.set_theme_mode(ThemeMode.LIGHT)
    assert page._mode == ThemeMode.LIGHT
    assert page._importance_chart._mode == ThemeMode.LIGHT
