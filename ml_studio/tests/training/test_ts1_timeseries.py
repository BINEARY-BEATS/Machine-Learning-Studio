"""TS1 — Time-series transforms (lags, shifted rolling, calendar, holidays) + chronological training."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from ml_studio.core.pipeline import Pipeline
from ml_studio.core.recipes import apply_recipe
from ml_studio.core.serialization import to_jsonable
from ml_studio.core.training.cv_runner import apply_roles_attrs, split_data
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.transforms.timeseries import (
    CalendarFeatures,
    HolidayFlags,
    LagFeatures,
    RollingStats,
)


def _seasonal_frame(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    t = pd.date_range("2025-01-01", periods=n, freq="D")
    idx = np.arange(n, dtype=float)
    seasonal = 20.0 * np.sin(2 * np.pi * idx / 7.0) + 8.0 * np.cos(2 * np.pi * idx / 7.0)
    promo = ((idx % 14) == 0).astype(float)
    noise = rng.normal(0.0, 0.8, size=n)
    y = 100.0 + 0.35 * idx + seasonal + 15.0 * promo + noise
    return pd.DataFrame({"date": t, "promo": promo, "y": y})


def test_rolling_stats_strictly_excludes_current_row():
    vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 1000.0])
    df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=len(vals), freq="D"),
            "x": vals,
        }
    )
    roll = RollingStats(columns=["x"], windows=[3], stats=["mean", "max"], drop_warmup=False)
    out = roll.fit_transform(df)
    # At row t=5 (value 1000), window=3 must average rows 2,3,4 -> (30+40+50)/3 = 40, NOT include 1000.
    assert out.loc[5, "x_roll3_mean"] == pytest.approx(40.0)
    assert out.loc[5, "x_roll3_max"] == pytest.approx(50.0)
    # Changing row t's value must not change row t's rolling features.
    df_perturbed = df.copy()
    df_perturbed.loc[5, "x"] = -999999.0
    out_p = RollingStats(columns=["x"], windows=[3], stats=["mean", "max"], drop_warmup=False).fit_transform(
        df_perturbed
    )
    assert out_p.loc[5, "x_roll3_mean"] == pytest.approx(out.loc[5, "x_roll3_mean"])
    assert out_p.loc[5, "x_roll3_max"] == pytest.approx(out.loc[5, "x_roll3_max"])


def test_lag_and_rolling_sort_by_time_and_respect_groups_and_align_y():
    # Build two groups interleaved and shuffled out of chronological order
    rows = []
    for g, base in [("store_a", 10.0), ("store_b", 500.0)]:
        for d in range(10):
            rows.append(
                {
                    "date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=d),
                    "store": g,
                    "x": base + d,
                    "y": (base + d) * 2.0,
                }
            )
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=3)
    X = apply_roles_attrs(
        df[["date", "store", "x"]],
        {"date": "time_index", "store": "group", "x": "feature"},
    )
    y = df["y"]

    lag = LagFeatures(columns=["x"], lags=[1, 2])
    Xt = lag.fit_transform(X, y)
    y_aligned = y.loc[Xt.index]
    assert len(Xt) == len(y_aligned) == 2 * (10 - 2)
    # Within each group, x - x_lag1 must equal 1.0 and never cross store_a (10s) with store_b (500s)
    assert np.allclose(Xt["x"] - Xt["x_lag1"], 1.0)
    assert np.allclose(Xt["x"] - Xt["x_lag2"], 2.0)


def test_calendar_and_holiday_flags_with_and_without_package(monkeypatch):
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-03-23", "2025-03-24", "2025-03-31"]),
            "x": [1.0, 2.0, 3.0],
        }
    )
    X = apply_roles_attrs(df, {"date": "time_index", "x": "feature"})
    cal = CalendarFeatures()
    Xc = cal.fit_transform(X)
    for expected in (
        "date_dow",
        "date_week",
        "date_month",
        "date_quarter",
        "date_is_month_end",
        "date_is_weekend",
        "date_dow_sin",
        "date_dow_cos",
        "date_month_sin",
        "date_month_cos",
    ):
        assert expected in Xc.columns
    assert Xc.loc[0, "date_is_weekend"] == 1.0  # 2025-03-23 is Sunday
    assert Xc.loc[2, "date_is_month_end"] == 1.0

    # Without `holidays` installed -> skips gracefully, does not raise
    monkeypatch.setitem(sys.modules, "holidays", None)
    hf_missing = HolidayFlags(country="PK")
    Xh_missing = hf_missing.fit_transform(X)
    assert "date_is_holiday" not in Xh_missing.columns

    # With a stubbed `holidays` module -> marks 2025-03-23 (Pakistan Day)
    fake_mod = types.SimpleNamespace(
        country_holidays=lambda country: {pd.Timestamp("2025-03-23").date()}
    )
    monkeypatch.setitem(sys.modules, "holidays", fake_mod)
    hf = HolidayFlags(country="PK")
    Xh = hf.fit_transform(X)
    assert Xh["date_is_holiday"].tolist() == [1.0, 0.0, 0.0]


def test_timeseries_transforms_json_roundtrip():
    df = _seasonal_frame(40)
    X = apply_roles_attrs(df[["date", "promo", "y"]], {"date": "time_index", "promo": "feature", "y": "target"})
    for step in (
        LagFeatures(columns=["y"], lags=[1, 7]),
        RollingStats(columns=["y"], windows=[7], stats=["mean", "std"]),
        CalendarFeatures(),
        HolidayFlags(country="PK"),
    ):
        step.fit(X)
        payload = to_jsonable(step.to_dict())
        json.dumps(payload)
        restored = type(step).from_dict(payload)
        assert restored._is_fitted
        pd.testing.assert_frame_equal(step.transform(X.copy()), restored.transform(X.copy()))


def test_chronological_split_and_cv_gap_and_beats_seasonal_naive_on_mase():
    df = _seasonal_frame(180)
    # Shuffle input rows to verify Trainer sorts chronologically by time_column
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    pipe = Pipeline(
        [
            CalendarFeatures(),
            LagFeatures(columns=["y"], lags=[1, 7, 14]),
            RollingStats(columns=["y"], windows=[7, 14], stats=["mean", "std"]),
        ]
    )
    cfg = TrainingConfig(
        task=TaskType.TIME_SERIES,
        model_id="ridge",
        target_column="y",
        feature_columns=["promo"],
        time_column="date",
        is_time_series=True,
        test_size=0.2,
        cv_splits=3,
        horizon=7,
        season_length=7,
        random_state=42,
    )
    # Chronological split property
    Xtr, Xte, _, _ = split_data(shuffled[["promo"]], shuffled["y"], cfg, time_index=shuffled["date"])
    assert shuffled.loc[Xtr.index, "date"].max() < shuffled.loc[Xte.index, "date"].min()

    result = Trainer().train(shuffled, cfg, preprocessing=pipe)
    # Raw target y must NOT leak as a direct model feature (only lagged/rolling features allowed)
    assert "y" not in result.feature_columns
    assert any(c.startswith("y_lag") for c in result.feature_columns)
    assert any(c.startswith("y_roll") for c in result.feature_columns)
    # Test set kept full length thanks to train history tail in LagFeatures/RollingStats
    assert result.test_size == int(round(len(df) * cfg.test_size))
    # Beats seasonal-naive baseline on MASE (MASE < 1 and < seasonal_naive_mase)
    assert "mase" in result.metrics
    assert result.metrics["mase"] < 1.0
    assert result.metrics["mase"] < result.metrics["seasonal_naive_mase"]


def test_timeseries_ready_recipe_builds_and_runs():
    df = _seasonal_frame(80)
    schema = {
        "date": {"role": "time_index", "kind": "datetime"},
        "promo": {"role": "feature", "kind": "numeric"},
        "y": {"role": "target", "kind": "numeric"},
    }
    pipe = apply_recipe("timeseries_ready", schema)
    names = [type(s).__name__ for s in pipe.steps]
    assert "CalendarFeatures" in names
    assert "LagFeatures" in names
    assert "RollingStats" in names
    X = apply_roles_attrs(df[["date", "promo"]], {"date": "time_index", "promo": "feature"})
    Xt = pipe.fit_transform(X, df["y"])
    assert len(Xt) > 0
    assert "promo_lag1" in Xt.columns
