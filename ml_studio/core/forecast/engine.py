"""Forecast engine: walk-forward backtest, recursive Forecaster, empirical intervals (no Qt)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml_studio.core.forecast.validation import (
    detect_season_length,
    infer_time_frequency,
    next_timestamp,
    pipeline_min_history,
    validate_history,
    window_metrics,
)
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.session_schema import roles_map_for_training
from ml_studio.core.training.cv_runner import (
    append_auto_encode,
    apply_roles_attrs,
    fit_preprocessing,
    prepare_time_series_inputs,
)
from ml_studio.core.training.registry import get_model


@dataclass
class BacktestWindow:
    window: int
    train_size: int
    cutoff: Any
    mae: float
    rmse: float
    smape: float
    mase: float
    mase_naive: float
    mase_seasonal: float
    seasonal_naive_mae: float
    timestamps: list[Any] = field(default_factory=list)
    y_true: list[float] = field(default_factory=list)
    y_pred: list[float] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window, "train_size": self.train_size, "cutoff": str(self.cutoff),
            "mae": self.mae, "rmse": self.rmse, "smape": self.smape,
            "mase": self.mase, "mase_naive": self.mase_naive,
            "mase_seasonal": self.mase_seasonal, "seasonal_naive_mae": self.seasonal_naive_mae,
            "timestamps": [str(t) for t in self.timestamps],
            "y_true": list(self.y_true), "y_pred": list(self.y_pred),
        }


@dataclass
class BacktestReport:
    horizon: int
    n_windows: int
    season_length: int
    windows: list[BacktestWindow] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)
    residuals: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon, "n_windows": self.n_windows,
            "season_length": self.season_length,
            "windows": [w.to_dict() for w in self.windows],
            "summary": dict(self.summary), "residuals": list(self.residuals),
        }


class Forecaster:
    """Recursive multi-step forecaster wrapping a fitted estimator + feature pipeline."""

    def __init__(
        self,
        estimator: Any,
        preprocessing: Pipeline | None,
        feature_columns: list[str],
        target_column: str,
        time_column: str,
        *,
        input_feature_columns: list[str] | None = None,
        freq: str | None = None,
        default_horizon: int = 14,
        residuals: list[float] | np.ndarray | None = None,
        quantiles: tuple[float, float] = (0.10, 0.90),
        history_tail: pd.DataFrame | None = None,
    ) -> None:
        self.estimator = estimator
        self.preprocessing = preprocessing
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.time_column = time_column
        self.input_feature_columns = list(input_feature_columns or [])
        self.freq = freq
        self.default_horizon = max(1, int(default_horizon or 14))
        self.residuals = (
            np.asarray(residuals, dtype=float) if residuals is not None else np.array([], dtype=float)
        )
        self.quantiles = quantiles
        self.history_tail = history_tail.copy() if history_tail is not None else None
        self.min_history = pipeline_min_history(preprocessing)

    def forecast(
        self,
        history_df: pd.DataFrame | None = None,
        horizon: int | None = None,
        quantiles: tuple[float, float] | None = None,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Recursively predict ``horizon`` future steps with empirical prediction intervals."""
        src = history_df if history_df is not None else self.history_tail
        if src is None:
            raise ValueError("Forecaster requires history_df or a stored training history_tail.")
        h = max(1, int(horizon if horizon is not None else self.default_horizon))
        clean = validate_history(src, self.time_column, self.target_column, self.min_history)
        freq_str, delta = infer_time_frequency(clean[self.time_column])
        use_freq = self.freq or freq_str
        q_lo, q_hi = self._interval_offsets(quantiles or self.quantiles)
        pred_pipe = self._StepPipeline(self.preprocessing)
        buf = clean.tail(max(self.min_history + 4, 32)).copy().reset_index(drop=True)
        last_ts = buf[self.time_column].iloc[-1]
        rows: list[dict[str, Any]] = []
        for step in range(1, h + 1):
            ts = next_timestamp(last_ts, step, use_freq, delta)
            next_row = self._make_step_row(buf, ts, step - 1, future_exog)
            buf = pd.concat([buf, pd.DataFrame([next_row])], ignore_index=True)
            x_step = pred_pipe.transform_last(buf, self.feature_columns)
            yhat = float(np.asarray(self.estimator.predict(x_step)).ravel()[0])
            buf.loc[buf.index[-1], self.target_column] = yhat
            scale = float(np.sqrt(step))
            rows.append({
                "ts": ts, self.time_column: ts,
                "yhat": yhat, "lo": yhat + q_lo * scale, "hi": yhat + q_hi * scale,
            })
        return pd.DataFrame(rows)

    def _make_step_row(self, buf: pd.DataFrame, ts: Any, idx: int, exog: pd.DataFrame | None) -> dict:
        row = buf.iloc[-1].to_dict()
        row[self.time_column] = ts
        row[self.target_column] = np.nan
        if exog is not None and idx < len(exog):
            for col in exog.columns:
                if col not in (self.time_column, self.target_column):
                    row[col] = exog.iloc[idx][col]
        return row

    def _interval_offsets(self, quantiles: tuple[float, float]) -> tuple[float, float]:
        lo_q, hi_q = float(quantiles[0]), float(quantiles[1])
        res = self.residuals[~np.isnan(self.residuals)] if len(self.residuals) else np.array([])
        if len(res) >= 4:
            q_lo = float(np.quantile(res, lo_q))
            q_hi = float(np.quantile(res, hi_q))
            if q_lo > 0:
                q_lo = -abs(q_lo)
            if q_hi < 0:
                q_hi = abs(q_hi)
            if q_hi - q_lo > 1e-9:
                return q_lo, q_hi
        fallback = float(np.std(res)) if len(res) >= 2 else 1.0
        z = 1.2816  # nominal 80% normal quantile
        return -z * max(fallback, 1e-6), z * max(fallback, 1e-6)

    class _StepPipeline:
        """Runs the fitted preprocessing pipeline without warm-up dropping or fixed train tail."""

        def __init__(self, pipeline: Pipeline | None) -> None:
            self.steps = []
            for step in (pipeline.steps if pipeline else []):
                if not getattr(step, "enabled", True):
                    continue
                self.steps.append(step)

        def transform_last(self, buf: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
            work = buf.copy()
            for step in self.steps:
                saved_hist = getattr(step, "history_", None)
                saved_drop = getattr(step, "drop_warmup", None)
                try:
                    if hasattr(step, "history_"):
                        step.history_ = None
                    if hasattr(step, "drop_warmup"):
                        step.drop_warmup = False
                    work = step.transform(work)
                finally:
                    if saved_hist is not None:
                        step.history_ = saved_hist
                    if saved_drop is not None:
                        step.drop_warmup = saved_drop
            last = work.iloc[[-1]].copy()
            for col in feature_columns:
                if col not in last.columns:
                    last[col] = 0.0
            return last[feature_columns].fillna(0.0)


def fit_forecaster(
    df: pd.DataFrame,
    config: Any,
    preprocessing: Pipeline | None = None,
    *,
    horizon: int = 14,
    residuals: list[float] | np.ndarray | None = None,
) -> Forecaster:
    """Fit preprocessing + estimator on ``df`` and return a ready ``Forecaster``."""
    time_col = config.time_column or next(
        (c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None
    )
    if not time_col:
        raise ValueError("Time-series forecasting requires a time_column.")
    min_hist = pipeline_min_history(preprocessing)
    clean = validate_history(df, time_col, config.target_column, min_hist)
    X_raw, y_raw, prep, schema_cols = prepare_time_series_inputs(clean, config, preprocessing)
    roles = roles_map_for_training(
        schema_cols, target=config.target_column, group=config.group_column,
        weight=config.weight_column, time_col=time_col,
    )
    X_raw = apply_roles_attrs(X_raw, roles)
    fitted_prep, X_tr, y_tr = fit_preprocessing(prep, X_raw, y_raw)
    fitted_prep, X_tr, y_tr, _, _ = append_auto_encode(fitted_prep, X_tr, y_tr)
    model = get_model(config.model_id, **dict(config.hyperparameters or {}))
    model.fit(X_tr, y_tr)
    freq_str, _ = infer_time_frequency(clean[time_col])
    tail = clean.tail(max(min_hist + 8, 64)).copy()
    return Forecaster(
        estimator=model, preprocessing=fitted_prep,
        feature_columns=list(X_tr.columns), target_column=config.target_column,
        time_column=time_col, input_feature_columns=schema_cols,
        freq=freq_str, default_horizon=horizon, residuals=residuals,
        history_tail=tail,
    )


def backtest(
    df: pd.DataFrame,
    config: Any,
    horizon: int,
    n_windows: int = 5,
    preprocessing: Pipeline | None = None,
) -> BacktestReport:
    """Walk-forward expanding-window backtest using recursive multi-step forecasting."""
    time_col = config.time_column or next(
        (c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None
    )
    if not time_col:
        raise ValueError("backtest requires config.time_column or a datetime column.")
    h = max(1, int(horizon))
    min_hist = pipeline_min_history(preprocessing)
    clean = validate_history(df, time_col, config.target_column, min_hist + h + 2)
    season = detect_season_length(clean[config.target_column], getattr(config, "season_length", None))
    cutoffs = _expanding_cutoffs(len(clean), h, int(n_windows), max(min_hist + 5, h))
    windows: list[BacktestWindow] = []
    all_residuals: list[float] = []
    for w_idx, cutoff in enumerate(cutoffs, 1):
        win = _run_backtest_window(w_idx, cutoff, h, time_col, clean, config, preprocessing, season)
        windows.append(win)
        all_residuals.extend(win.residuals)
    return BacktestReport(
        horizon=h, n_windows=len(windows), season_length=season,
        windows=windows, summary=_summarize_windows(windows), residuals=all_residuals,
    )


def _run_backtest_window(w_idx, cutoff, h, time_col, clean, config, preprocessing, season) -> BacktestWindow:
    train_df = clean.iloc[:cutoff].copy()
    test_df = clean.iloc[cutoff : cutoff + h].copy()
    fc = fit_forecaster(train_df, config, preprocessing, horizon=h)
    exog_cols = [c for c in config.feature_columns if c in test_df.columns]
    exog = test_df[exog_cols].reset_index(drop=True) if exog_cols else None
    pred_df = fc.forecast(train_df, horizon=len(test_df), future_exog=exog)
    y_true = test_df[config.target_column].to_numpy(dtype=float)
    y_pred = pred_df["yhat"].to_numpy(dtype=float)
    res = (y_true - y_pred).tolist()
    m = window_metrics(train_df[config.target_column].to_numpy(dtype=float), y_true, y_pred, season)
    return BacktestWindow(
        window=w_idx, train_size=len(train_df), cutoff=train_df[time_col].iloc[-1],
        mae=m["mae"], rmse=m["rmse"], smape=m["smape"], mase=m["mase"],
        mase_naive=m["mase_naive"], mase_seasonal=m["mase_seasonal"],
        seasonal_naive_mae=m["seasonal_naive_mae"], timestamps=test_df[time_col].tolist(),
        y_true=y_true.tolist(), y_pred=y_pred.tolist(), residuals=res,
    )


def _expanding_cutoffs(n_total: int, horizon: int, n_windows: int, min_train: int) -> list[int]:
    max_w = max(1, (n_total - min_train) // horizon)
    k = max(1, min(int(n_windows), max_w))
    start = n_total - k * horizon
    return [start + i * horizon for i in range(k)]


def _summarize_windows(windows: list[BacktestWindow]) -> dict[str, float]:
    if not windows:
        return {}
    keys = ("mae", "rmse", "smape", "mase", "mase_naive", "mase_seasonal", "seasonal_naive_mae")
    return {k: float(np.nanmean([getattr(w, k) for w in windows])) for k in keys}
