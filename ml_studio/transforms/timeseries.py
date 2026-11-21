"""Time-series feature transforms: lags, shifted rolling stats, calendar, holidays.

All transforms sort by the ``time_index`` role column (or an explicit
``time_column``) and are group-aware when a ``group`` role exists. Lag and
rolling features are strictly backward-looking: the value at row *t* never uses
the source value at *t*. Leading warm-up rows (not enough history) are dropped
so that ``y`` can be re-aligned with ``y.loc[X_t.index]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_studio.transforms.base import BaseTransform, mark_fitted
from ml_studio.transforms import ts_common as tsc

_ROLL_STATS = ("mean", "std", "min", "max", "sum", "median")
_CAL_FEATURES = ("dow", "week", "month", "quarter", "is_month_end", "is_weekend")


class _HistoryMixin:
    """Shared fit/transform/state logic for history-based value transforms."""

    reads_protected_columns = True
    is_time_series_transform = True
    uses_value_history = True
    _PARAM_KEYS: tuple[str, ...] = ()

    def _warmup(self) -> int:
        raise NotImplementedError

    def _features(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def _fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        self.time_col_ = tsc.resolve_time_column(X, self.time_column)
        self.group_col_ = tsc.resolve_group_column(X, self.group_column)
        skip = [self.time_col_, self.group_col_]
        cols = list(self.columns) if self.columns else tsc.default_value_columns(X, skip)
        self.source_columns_ = [c for c in cols if c in X.columns]
        self.fitted_columns_ = []
        self.history_ = tsc.snapshot_history(
            X, self.source_columns_, self.time_col_, self.group_col_, self._warmup()
        )

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.source_columns_:
            return X
        frame = tsc.build_work_frame(
            X, self.source_columns_, self.time_col_, self.group_col_, self.history_
        )
        feats = self._features(frame)
        return tsc.merge_back(
            X, frame, feats, self._warmup(), self.group_col_, bool(self.drop_warmup)
        )

    def to_dict(self) -> dict:
        d = dict(self.params)
        d["source_columns_"] = list(getattr(self, "source_columns_", []))
        d["time_col_"] = getattr(self, "time_col_", None)
        d["group_col_"] = getattr(self, "group_col_", None)
        d["history_"] = getattr(self, "history_", None)
        return d

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls(**{k: d[k] for k in cls._PARAM_KEYS if k in d})
        obj.source_columns_ = list(d.get("source_columns_") or [])
        obj.time_col_ = d.get("time_col_")
        obj.group_col_ = d.get("group_col_")
        obj.history_ = d.get("history_")
        obj.fitted_columns_ = []
        mark_fitted(obj, "source_columns_" in d)
        return obj


def _common_schema(extra: dict) -> dict:
    props = {
        "columns": {"type": "array", "items": {"type": "string"}, "default": None},
        "time_column": {"type": "string", "default": None},
        "group_column": {"type": "string", "default": None},
        "drop_warmup": {"type": "boolean", "default": True},
    }
    props.update(extra)
    return {"type": "object", "properties": props}


class LagFeatures(_HistoryMixin, BaseTransform):
    """Lagged copies of columns (value at t-lag), sorted by time, per group."""

    _PARAM_KEYS = ("columns", "lags", "time_column", "group_column", "drop_warmup")

    def __init__(self, columns=None, lags=None, time_column=None, group_column=None,
                 drop_warmup=True):
        lags = [int(v) for v in (lags if lags is not None else [1, 7, 14])]
        super().__init__(columns=columns, lags=lags, time_column=time_column,
                         group_column=group_column, drop_warmup=drop_warmup)
        self.columns, self.lags = columns, lags
        self.time_column, self.group_column = time_column, group_column
        self.drop_warmup = drop_warmup
        if any(v < 1 for v in lags):
            raise ValueError("LagFeatures lags must be >= 1 (lag 0 would leak the current value).")

    @classmethod
    def get_schema(cls) -> dict:
        return _common_schema({
            "lags": {"type": "array", "items": {"type": "integer"}, "default": [1, 7, 14]},
        })

    def _warmup(self) -> int:
        return max(self.lags) if self.lags else 0

    def _features(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        feats: dict[str, np.ndarray] = {}
        for col in self.source_columns_:
            series = tsc.grouped(frame, col, self.group_col_)
            for lag in self.lags:
                feats[f"{col}_lag{lag}"] = series.shift(lag).to_numpy()
        return feats

    def get_output_columns(self, input_columns: list[str]) -> list[str]:
        cols = getattr(self, "source_columns_", None) or self.columns or []
        return list(input_columns) + [f"{c}_lag{lag}" for c in cols for lag in self.lags]


class RollingStats(_HistoryMixin, BaseTransform):
    """Rolling window stats over PAST values only (shifted by one step)."""

    _PARAM_KEYS = ("columns", "windows", "stats", "time_column", "group_column", "drop_warmup")

    def __init__(self, columns=None, windows=None, stats=None, time_column=None,
                 group_column=None, drop_warmup=True):
        windows = [int(v) for v in (windows if windows is not None else [7, 28])]
        stats = list(stats if stats is not None else ["mean", "std", "min", "max"])
        super().__init__(columns=columns, windows=windows, stats=stats, time_column=time_column,
                         group_column=group_column, drop_warmup=drop_warmup)
        self.columns, self.windows, self.stats = columns, windows, stats
        self.time_column, self.group_column = time_column, group_column
        self.drop_warmup = drop_warmup
        bad = [s for s in stats if s not in _ROLL_STATS]
        if bad or any(w < 1 for w in windows):
            raise ValueError(f"RollingStats: invalid stats {bad} or window < 1.")

    @classmethod
    def get_schema(cls) -> dict:
        return _common_schema({
            "windows": {"type": "array", "items": {"type": "integer"}, "default": [7, 28]},
            "stats": {
                "type": "array",
                "items": {"type": "string", "enum": list(_ROLL_STATS)},
                "default": ["mean", "std", "min", "max"],
            },
        })

    def _warmup(self) -> int:
        return max(self.windows) if self.windows else 0

    def _features(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        feats: dict[str, np.ndarray] = {}
        g = self.group_col_
        for col in self.source_columns_:
            past = tsc.grouped(frame, col, g).shift(1)
            for w in self.windows:
                roll = past.groupby(frame[g], sort=False).rolling(w, min_periods=w) if g \
                    else past.rolling(w, min_periods=w)
                for stat in self.stats:
                    vals = getattr(roll, stat)()
                    if g:
                        vals = vals.reset_index(level=0, drop=True).reindex(frame.index)
                    feats[f"{col}_roll{w}_{stat}"] = vals.to_numpy()
        return feats

    def get_output_columns(self, input_columns: list[str]) -> list[str]:
        cols = getattr(self, "source_columns_", None) or self.columns or []
        extra = [f"{c}_roll{w}_{s}" for c in cols for w in self.windows for s in self.stats]
        return list(input_columns) + extra


class CalendarFeatures(BaseTransform):
    """Calendar parts of the time column, with optional cyclical sin/cos encoding."""

    reads_protected_columns = True
    is_time_series_transform = True

    def __init__(self, column=None, features=None, cyclical=True):
        features = list(features if features is not None else _CAL_FEATURES)
        super().__init__(column=column, features=features, cyclical=cyclical)
        self.column, self.features, self.cyclical = column, features, cyclical

    @classmethod
    def get_schema(cls) -> dict:
        return {
            "type": "object",
            "properties": {
                "column": {"type": "string", "default": None},
                "features": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(_CAL_FEATURES)},
                    "default": list(_CAL_FEATURES),
                },
                "cyclical": {"type": "boolean", "default": True},
            },
        }

    def _fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        self.time_col_ = tsc.resolve_time_column(X, self.column)
        self.fitted_columns_ = [self.time_col_] if self.time_col_ else []

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        col = self.time_col_
        if not col:
            return X
        t = pd.to_datetime(tsc.as_time(X[col]), errors="coerce")
        week = t.dt.isocalendar().week.to_numpy(dtype=float, na_value=np.nan)
        parts = {
            "dow": t.dt.dayofweek, "week": pd.Series(week, index=X.index),
            "month": t.dt.month, "quarter": t.dt.quarter,
            "is_month_end": t.dt.is_month_end.astype(float),
            "is_weekend": (t.dt.dayofweek >= 5).astype(float),
        }
        for name in self.features:
            X[f"{col}_{name}"] = parts[name].astype(float).to_numpy()
        if self.cyclical:
            for name, period in (("dow", 7.0), ("month", 12.0)):
                angle = 2 * np.pi * parts[name].astype(float) / period
                X[f"{col}_{name}_sin"] = np.sin(angle).to_numpy()
                X[f"{col}_{name}_cos"] = np.cos(angle).to_numpy()
        return X

    def to_dict(self) -> dict:
        d = dict(self.params)
        d["time_col_"] = getattr(self, "time_col_", None)
        d["fitted_columns_"] = list(self.fitted_columns_)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CalendarFeatures":
        obj = cls(column=d.get("column"), features=d.get("features"),
                  cyclical=d.get("cyclical", True))
        obj.time_col_ = d.get("time_col_")
        obj.fitted_columns_ = list(d.get("fitted_columns_") or [])
        mark_fitted(obj, "time_col_" in d)
        return obj


class HolidayFlags(BaseTransform):
    """Public-holiday flag for the time column (optional ``holidays`` package)."""

    reads_protected_columns = True
    is_time_series_transform = True

    def __init__(self, column=None, country="PK"):
        super().__init__(column=column, country=country)
        self.column, self.country = column, country

    @classmethod
    def get_schema(cls) -> dict:
        return {
            "type": "object",
            "properties": {
                "column": {"type": "string", "default": None},
                "country": {"type": "string", "default": "PK"},
            },
        }

    def _fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        self.time_col_ = tsc.resolve_time_column(X, self.column)
        self.fitted_columns_ = [self.time_col_] if self.time_col_ else []
        self.available_ = _holiday_calendar(self.country) is not None

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cal = _holiday_calendar(self.country) if self.available_ else None
        if cal is None or not self.time_col_:
            return X
        t = pd.to_datetime(tsc.as_time(X[self.time_col_]), errors="coerce")
        flags = [float(ts.date() in cal) if not pd.isna(ts) else np.nan for ts in t]
        X[f"{self.time_col_}_is_holiday"] = flags
        return X

    def to_dict(self) -> dict:
        d = dict(self.params)
        d["time_col_"] = getattr(self, "time_col_", None)
        d["available_"] = bool(getattr(self, "available_", False))
        d["fitted_columns_"] = list(self.fitted_columns_)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HolidayFlags":
        obj = cls(column=d.get("column"), country=d.get("country", "PK"))
        obj.time_col_ = d.get("time_col_")
        obj.available_ = bool(d.get("available_", False))
        obj.fitted_columns_ = list(d.get("fitted_columns_") or [])
        mark_fitted(obj, "time_col_" in d)
        return obj


def _holiday_calendar(country: str):
    """Return a lazily-expanding holiday calendar, or None when unavailable."""
    try:
        import holidays
    except ImportError:
        _warn("HolidayFlags skipped: install the optional 'holidays' package.")
        return None
    try:
        return holidays.country_holidays(country)
    except (NotImplementedError, KeyError, AttributeError):
        _warn(f"HolidayFlags skipped: no holiday calendar for country '{country}'.")
        return None


def _warn(message: str) -> None:
    from ml_studio.app.logger import get_logger

    get_logger("transforms.timeseries").warning(message)


class DropContext(BaseTransform):
    """Drop context columns (raw target / time / group) after TS features exist.

    Appended automatically by the Trainer so the model never sees the current
    target value. Hidden from the GUI picker.
    """

    reads_protected_columns = True

    def __init__(self, columns=None):
        super().__init__(columns=list(columns or []))
        self.columns = list(columns or [])

    @classmethod
    def get_schema(cls) -> dict:
        return {
            "type": "object",
            "properties": {
                "columns": {"type": "array", "items": {"type": "string"}, "default": []},
            },
        }

    def _fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> None:
        self.fitted_columns_ = []

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        drop = [c for c in self.columns if c in X.columns]
        return X.drop(columns=drop) if drop else X

    def get_output_columns(self, input_columns: list[str]) -> list[str]:
        return [c for c in input_columns if c not in self.columns]

    def to_dict(self) -> dict:
        return {"columns": list(self.columns)}

    @classmethod
    def from_dict(cls, d: dict) -> "DropContext":
        obj = cls(columns=d.get("columns"))
        mark_fitted(obj, True)
        return obj
