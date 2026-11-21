"""TS2 — Forecast engine tests: walk-forward backtest, recursive forecast, intervals, validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_studio.core.forecast.engine import Forecaster, backtest, fit_forecaster
from ml_studio.core.forecast.validation import detect_season_length, validate_history
from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.transforms.timeseries import CalendarFeatures, LagFeatures, RollingStats


def _trend_weekly_frame(n: int = 220, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    t = np.arange(n, dtype=float)
    weekly = 18.0 * np.sin(2 * np.pi * t / 7.0) - 9.0 * np.cos(2 * np.pi * t / 7.0)
    y = 120.0 + 0.45 * t + weekly + rng.normal(0.0, 1.5, size=n)
    return pd.DataFrame({"date": dates, "y": y})


def _ts_pipeline() -> Pipeline:
    return Pipeline(
        [
            CalendarFeatures(column="date"),
            LagFeatures(columns=["y"], lags=[1, 7, 14]),
            RollingStats(columns=["y"], windows=[7, 14], stats=["mean", "std"]),
        ]
    )


def _ts_config() -> TrainingConfig:
    return TrainingConfig(
        task=TaskType.TIME_SERIES,
        model_id="ridge",
        target_column="y",
        feature_columns=[],
        time_column="date",
        is_time_series=True,
        test_size=0.15,
        cv_splits=3,
        horizon=14,
        season_length=0,  # let autocorrelation detect 7
    )


def test_backtest_mase_below_one_and_interval_coverage():
    df = _trend_weekly_frame(240, seed=19)
    pipe = _ts_pipeline()
    cfg = _ts_config()

    report = backtest(df, cfg, horizon=14, n_windows=5, preprocessing=pipe)
    assert report.n_windows == 5
    assert report.season_length == 7
    # Forecast beats both naive and seasonal-naive baselines (MASE < 1)
    assert report.summary["mase"] < 1.0
    assert report.summary["mase_seasonal"] < 1.0
    for w in report.windows:
        assert len(w.y_true) == 14
        assert len(w.y_pred) == 14
        assert w.mae > 0

    # Nominal 80% prediction interval coverage across 8 held-out 10-step rollouts
    covered = 0
    total = 0
    for split in range(150, 230, 10):
        train_slice = df.iloc[:split].copy()
        test_slice = df.iloc[split : split + 10].copy()
        fc = fit_forecaster(
            train_slice, cfg, preprocessing=_ts_pipeline(), horizon=10, residuals=report.residuals
        )
        fc_df = fc.forecast(train_slice, horizon=10, quantiles=(0.10, 0.90))
        y_true = test_slice["y"].to_numpy()
        inside = (y_true >= fc_df["lo"].to_numpy()) & (y_true <= fc_df["hi"].to_numpy())
        covered += int(inside.sum())
        total += len(y_true)
    coverage = covered / total
    assert 0.70 <= coverage <= 0.95, f"Expected 70-95% coverage, got {coverage:.2%}"
    # Interval width widens with sqrt(step)
    widths = (fc_df["hi"] - fc_df["lo"]).to_numpy()
    assert widths[-1] > widths[0]
    assert widths[3] / widths[0] == pytest.approx(np.sqrt(4), rel=1e-3)


def test_recursive_forecast_feeds_previous_predictions_into_next_step():
    df = _trend_weekly_frame(60, seed=3)

    class _SpyEstimator:
        """Returns 1000 + step*100 and records every feature vector passed to predict."""

        def __init__(self) -> None:
            self.seen_inputs: list[pd.DataFrame] = []
            self._call = 0

        def predict(self, X: pd.DataFrame):
            self.seen_inputs.append(X.copy())
            self._call += 1
            return np.array([1000.0 + self._call * 100.0])

    pipe = Pipeline(
        [
            LagFeatures(columns=["y"], lags=[1, 2], time_column="date"),
            RollingStats(columns=["y"], windows=[2], stats=["mean"], time_column="date"),
        ]
    )
    X_fit = df[["date", "y"]].copy()
    pipe.fit(X_fit)
    spy = _SpyEstimator()
    fc = Forecaster(
        estimator=spy,
        preprocessing=pipe,
        feature_columns=["y_lag1", "y_lag2", "y_roll2_mean"],
        target_column="y",
        time_column="date",
        default_horizon=3,
        residuals=[-2.0, -1.0, 1.0, 2.0],
    )
    out = fc.forecast(df, horizon=3)
    assert len(out) == 3
    assert out["yhat"].tolist() == [1100.0, 1200.0, 1300.0]
    # Step 2 must see step 1's prediction (1100.0) as y_lag1
    assert spy.seen_inputs[1]["y_lag1"].iloc[0] == pytest.approx(1100.0)
    # Step 3 must see step 2's prediction (1200.0) as y_lag1, step 1's (1100.0) as y_lag2,
    # and their mean (1150.0) as y_roll2_mean
    assert spy.seen_inputs[2]["y_lag1"].iloc[0] == pytest.approx(1200.0)
    assert spy.seen_inputs[2]["y_lag2"].iloc[0] == pytest.approx(1100.0)
    assert spy.seen_inputs[2]["y_roll2_mean"].iloc[0] == pytest.approx(1150.0)


def test_validation_errors_on_duplicates_irregular_gaps_and_short_history():
    df = _trend_weekly_frame(40)
    # 1. Duplicate timestamps
    dup_df = pd.concat([df.iloc[:10], df.iloc[[5]], df.iloc[10:]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate timestamps"):
        validate_history(dup_df, "date", "y", min_history=5)

    # 2. Irregular gaps (drop 2 non-consecutive days -> reports gap count)
    gapped = df.drop(index=[10, 22]).reset_index(drop=True)
    with pytest.raises(ValueError, match=r"Irregular gaps.*2 irregular gap"):
        validate_history(gapped, "date", "y", min_history=5)

    # 3. History shorter than max lag + window
    pipe = _ts_pipeline()  # max lag 14 + max window 14 = 28
    fc = fit_forecaster(df, _ts_config(), preprocessing=pipe, horizon=5)
    assert fc.min_history == 28
    with pytest.raises(ValueError, match="History too short"):
        fc.forecast(df.tail(20), horizon=5)


def test_inference_pipeline_stores_forecast_metadata_and_roundtrips(tmp_path: Path):
    df = _trend_weekly_frame(120)
    cfg = _ts_config()
    result = Trainer().train(df, cfg, preprocessing=_ts_pipeline())
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.register(result, name="SalesForecaster")
    loaded = reg.load_pipeline(mv.model_id)

    assert loaded.time_column == "date"
    assert loaded.freq == "D"
    assert loaded.target == "y"
    assert loaded.default_horizon == 14
    fc_df = loaded.forecast(horizon=7)
    assert len(fc_df) == 7
    assert {"ts", "yhat", "lo", "hi"}.issubset(fc_df.columns)


def test_detect_season_length_autocorrelation():
    t = np.arange(140, dtype=float)
    y = np.sin(2 * np.pi * t / 7.0)
    assert detect_season_length(y, configured=None) == 7
    assert detect_season_length(y, configured=12) == 12
