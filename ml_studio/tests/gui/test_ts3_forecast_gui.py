"""TS3 — Offscreen GUI tests for Time-Series Train controls, Evaluate Backtest tab, and Predict Forecast tab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.core.forecast.engine import fit_forecaster
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.gui.pages.evaluate_page import EvaluatePage
from ml_studio.gui.pages.predict_page import PredictPage
from ml_studio.gui.pages.train_page import TrainPage
from ml_studio.transforms.timeseries import CalendarFeatures, LagFeatures, RollingStats
from scripts.make_demo_data import OUT_PATH, generate_sales_demo


@pytest.fixture
def container():
    return AppContainer(AppConfig())


def _sample_sales(n: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    idx = np.arange(n, dtype=float)
    y = 150.0 + 0.3 * idx + 15.0 * np.sin(2 * np.pi * idx / 7.0)
    return pd.DataFrame({"date": dates, "promo": ((idx % 7) == 0).astype(float), "sales": y})


def test_train_page_requires_time_index_role_and_shows_horizon_in_summary(qtbot, container):
    page = TrainPage(container)
    qtbot.addWidget(page)
    page.set_dataset("sales_demo", ["date", "promo", "sales"], "sales", TaskType.TIME_SERIES)

    # Without time_index role, advancing to Model step (2) is blocked
    err = page.validate_step(2)
    assert err is not None and "time_index" in err
    assert page.build_config() is None

    # Applying time_index role unlocks TIME_SERIES training and populates summary card
    page.apply_roles({"date": "time_index", "promo": "feature", "sales": "target"})
    page._horizon_spin.setValue(21)
    page._backtest_spin.setValue(4)
    assert page.validate_step(2) is None
    cfg = page.build_config()
    assert cfg is not None
    assert cfg.task == TaskType.TIME_SERIES
    assert cfg.time_column == "date"
    assert cfg.horizon == 21
    assert cfg.backtest_windows == 4
    assert "horizon=21" in page._sum_forecast.text()
    assert "4 windows" in page._sum_forecast.text()


def test_evaluate_page_backtest_tab_populates_table_and_chart(qtbot, container):
    df = _sample_sales(120)
    pipe = Pipeline(
        [
            CalendarFeatures(column="date"),
            LagFeatures(columns=["sales"], lags=[1, 7]),
            RollingStats(columns=["sales"], windows=[7], stats=["mean"]),
        ]
    )
    cfg = TrainingConfig(
        task=TaskType.TIME_SERIES,
        model_id="ridge",
        target_column="sales",
        feature_columns=["promo"],
        time_column="date",
        is_time_series=True,
        test_size=0.15,
        cv_splits=3,
        horizon=7,
        backtest_windows=3,
    )
    result = Trainer().train(df, cfg, preprocessing=pipe)
    assert "backtest" in result.eval_artifacts

    eval_page = EvaluatePage(container)
    qtbot.addWidget(eval_page)
    eval_page.add_run(result, "Ridge", "sales_demo")
    assert eval_page._backtest_table.rowCount() == 3


def test_predict_page_forecast_tab_plot_has_3_series_and_csv_export(qtbot, container, tmp_path: Path):
    df = _sample_sales(90)
    pipe = Pipeline(
        [
            CalendarFeatures(column="date"),
            LagFeatures(columns=["sales"], lags=[1, 7]),
            RollingStats(columns=["sales"], windows=[7], stats=["mean"]),
        ]
    )
    cfg = TrainingConfig(
        task=TaskType.TIME_SERIES,
        model_id="ridge",
        target_column="sales",
        feature_columns=["promo"],
        time_column="date",
        is_time_series=True,
        horizon=10,
    )
    fc = fit_forecaster(df, cfg, preprocessing=pipe, horizon=10, residuals=[-3.0, -1.0, 1.0, 3.0])

    pred_page = PredictPage(container)
    qtbot.addWidget(pred_page)
    pred_page.bind_forecaster(fc)
    pred_page._forecast_horizon.setValue(12)
    out_df = pred_page.run_forecast()
    assert out_df is not None and len(out_df) == 12
    assert pred_page._forecast_table.rowCount() == 12

    # Verify pyqtgraph plot has the 3 forecast series (History, Forecast, 80% Interval)
    pw = pred_page._forecast_chart._layout.itemAt(0).widget()
    data_items = pw.getPlotItem().listDataItems()
    # History + lo + hi + Forecast => >= 3 series (3 named legend series: History, 80% Interval, Forecast)
    named_series = [item.name() for item in data_items if item.name()]
    assert len(named_series) == 3
    assert set(named_series) == {"History", "80% Interval", "Forecast"}

    csv_path = tmp_path / "forecast_out.csv"
    pred_page.export_forecast_csv(csv_path)
    exported = pd.read_csv(csv_path)
    assert len(exported) == 12
    assert list(exported.columns) == ["ts", "yhat", "lo", "hi"]


def test_sales_demo_csv_exists_and_generator_works(tmp_path: Path):
    assert OUT_PATH.exists()
    out = generate_sales_demo(tmp_path / "sales_demo.csv", n_days=400)
    assert len(out) == 400
    assert {"date", "promotion", "is_holiday", "sales"}.issubset(out.columns)
