"""Time-series validation, frequency detection, seasonality, and forecast metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_studio.core.pipeline import Pipeline


def pipeline_min_history(pipeline: Pipeline | None) -> int:
    """Required history rows = max_lag + max_window across active TS steps (min 1)."""
    if pipeline is None or not getattr(pipeline, "steps", None):
        return 1
    max_lag, max_win = 0, 0
    for step in pipeline.steps:
        if not getattr(step, "enabled", True):
            continue
        lags = getattr(step, "lags", None)
        if lags:
            max_lag = max(max_lag, max(int(v) for v in lags))
        wins = getattr(step, "windows", None)
        if wins:
            max_win = max(max_win, max(int(v) for v in wins))
    return max(1, max_lag + max_win)


def infer_time_frequency(times: pd.Series) -> tuple[str, Any]:
    """Infer frequency string (pd.infer_freq else most common delta) and step delta."""
    s = pd.Series(times).dropna()
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
        ordered = np.sort(s.to_numpy(dtype=float))
        step = float(pd.Series(np.diff(ordered)).mode().iloc[0]) if len(ordered) > 1 else 1.0
        step = step if step > 0 else 1.0
        return f"{int(step) if step.is_integer() else step}", step
    ts = pd.to_datetime(s, errors="coerce").dropna().sort_values()
    if len(ts) < 2:
        return "D", pd.Timedelta(days=1)
    freq = None
    if len(ts) >= 3:
        try:
            freq = pd.infer_freq(pd.DatetimeIndex(ts))
        except (ValueError, TypeError):
            freq = None
    diffs = ts.diff().dropna()
    delta = diffs.mode().iloc[0] if len(diffs) else pd.Timedelta(days=1)
    if delta <= pd.Timedelta(0):
        delta = pd.Timedelta(days=1)
    if not freq:
        freq = _delta_to_freq_str(delta)
    return str(freq), delta


def _delta_to_freq_str(delta: pd.Timedelta) -> str:
    seconds = delta.total_seconds()
    if seconds % 86400 == 0:
        days = int(round(seconds / 86400))
        return "D" if days == 1 else f"{days}D"
    if seconds % 3600 == 0:
        hours = int(round(seconds / 3600))
        return "h" if hours == 1 else f"{hours}h"
    return str(delta)


def next_timestamp(last_ts: Any, step_index: int, freq: str | None, delta: Any) -> Any:
    """Advance ``last_ts`` by ``step_index`` steps."""
    if isinstance(last_ts, (int, float, np.integer, np.floating)) and not isinstance(
        last_ts, (pd.Timestamp, np.datetime64)
    ):
        num_step = float(delta) if isinstance(delta, (int, float, np.number)) else 1.0
        val = float(last_ts) + num_step * step_index
        return int(round(val)) if float(val).is_integer() else val
    ts = pd.Timestamp(last_ts)
    if freq:
        try:
            offset = pd.tseries.frequencies.to_offset(freq)
            return ts + offset * step_index
        except (ValueError, TypeError):
            pass
    td = delta if isinstance(delta, pd.Timedelta) else pd.Timedelta(days=1)
    return ts + td * step_index


def validate_history(
    df: pd.DataFrame,
    time_column: str,
    target_column: str | None = None,
    min_history: int = 1,
) -> pd.DataFrame:
    """Validate timestamps (duplicates, irregular gaps) and minimum history length."""
    if time_column not in df.columns:
        raise ValueError(f"Missing time_column '{time_column}' in history DataFrame.")
    if target_column and target_column not in df.columns:
        raise ValueError(f"Missing target_column '{target_column}' in history DataFrame.")
    if len(df) < max(1, int(min_history)):
        raise ValueError(
            f"History too short: got {len(df)} rows, need at least {int(min_history)} "
            f"(max lag + window)."
        )
    work = df.copy()
    raw_t = work[time_column]
    is_num = pd.api.types.is_numeric_dtype(raw_t) and not pd.api.types.is_datetime64_any_dtype(raw_t)
    parsed = raw_t.astype(float) if is_num else pd.to_datetime(raw_t, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"Column '{time_column}' contains invalid or missing timestamps.")
    work["__ts_key__"] = parsed
    work = work.sort_values("__ts_key__", kind="mergesort").reset_index(drop=True)
    dups = int(work["__ts_key__"].duplicated().sum())
    if dups > 0:
        raise ValueError(f"Duplicate timestamps in '{time_column}': {dups} duplicate(s) found.")
    _check_irregular_gaps(work["__ts_key__"], time_column, is_num)
    return work.drop(columns=["__ts_key__"])


def _check_irregular_gaps(sorted_t: pd.Series, time_column: str, is_num: bool) -> None:
    if len(sorted_t) < 3:
        return
    diffs = sorted_t.diff().dropna()
    mode_delta = diffs.mode().iloc[0]
    if is_num:
        irregular = int((np.abs(diffs - mode_delta) > 1e-9).sum())
    else:
        irregular = int((diffs != mode_delta).sum())
    if irregular > 0:
        raise ValueError(
            f"Irregular gaps in '{time_column}': {irregular} irregular gap(s) detected "
            f"(expected step {mode_delta})."
        )


def detect_season_length(y: pd.Series | np.ndarray, configured: int | None = None) -> int:
    """Return configured season length if > 0, else autocorrelation peak in [2, min(60, n//3)]."""
    if configured is not None and int(configured) > 0:
        return int(configured)
    arr = np.asarray(y, dtype=float)
    arr = arr[~np.isnan(arr)]
    max_lag = min(60, len(arr) // 3)
    if max_lag < 2:
        return 1
    centered = arr - np.mean(arr)
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        return 1
    best_lag, best_acf = 1, -1.0
    for lag in range(2, max_lag + 1):
        acf = float(np.dot(centered[:-lag], centered[lag:]) / denom)
        if acf > best_acf:
            best_acf, best_lag = acf, lag
    return best_lag if best_acf > 0.15 else 1


def window_metrics(
    y_train: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, season_length: int
) -> dict[str, float]:
    """Compute MAE, RMSE, sMAPE, and MASE vs naive (m=1) and seasonal-naive (m=season_length)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ytr = np.asarray(y_train, dtype=float)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.abs(yt) + np.abs(yp)
    smape = float(np.mean(np.where(denom > 1e-12, 2.0 * np.abs(err) / denom, 0.0)))
    naive_scale = float(np.mean(np.abs(np.diff(ytr)))) if len(ytr) > 1 else 0.0
    m = max(1, int(season_length))
    if len(ytr) <= m:
        m = 1
    s_scale = float(np.mean(np.abs(ytr[m:] - ytr[:-m]))) if len(ytr) > m else naive_scale
    mase_naive = float(mae / naive_scale) if naive_scale > 1e-12 else float("nan")
    mase_seasonal = float(mae / s_scale) if s_scale > 1e-12 else mase_naive
    s_pred = np.resize(ytr[-m:], len(yt))
    s_naive_mae = float(np.mean(np.abs(yt - s_pred)))
    return {
        "mae": mae,
        "rmse": rmse,
        "smape": smape,
        "mase": mase_naive,
        "mase_naive": mase_naive,
        "mase_seasonal": mase_seasonal,
        "seasonal_naive_mae": s_naive_mae,
    }
