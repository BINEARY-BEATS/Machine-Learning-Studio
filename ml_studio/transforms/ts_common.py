"""Shared helpers for time-series transforms: context resolution, ordering, history.

Time-series transforms sort by the ``time_index`` role column and are group-aware
when a ``group`` role exists. To avoid losing the first rows of a validation /
test / inference frame, each value transform keeps a short *history tail* of the
TRAINING data (learned at fit time). The tail is prepended only when the new
frame starts strictly after the stored history and is contiguous with it, so
training rows never see their own future.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_studio.core.serialization import to_jsonable

NEW_FLAG = "__ts_new__"
POS_COL = "__ts_pos__"
_EXCLUDED_ROLES = ("id", "weight", "group", "time_index")


def roles_of(X: pd.DataFrame) -> dict[str, str]:
    return dict((getattr(X, "attrs", None) or {}).get("roles") or {})


def _first_with_role(roles: dict[str, str], role: str, X: pd.DataFrame) -> str | None:
    for col, r in roles.items():
        if r == role and col in X.columns:
            return col
    return None


def resolve_time_column(X: pd.DataFrame, explicit: str | None) -> str | None:
    """Explicit param → ``time_index`` role → first datetime column → None."""
    if explicit:
        return explicit if explicit in X.columns else None
    col = _first_with_role(roles_of(X), "time_index", X)
    if col:
        return col
    for c in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[c]):
            return c
    return None


def resolve_group_column(X: pd.DataFrame, explicit: str | None) -> str | None:
    if explicit:
        return explicit if explicit in X.columns else None
    return _first_with_role(roles_of(X), "group", X)


def default_value_columns(X: pd.DataFrame, skip: list[str | None]) -> list[str]:
    """Numeric columns that are not id/weight/group/time context."""
    roles = roles_of(X)
    out = []
    for c in X.columns:
        if c in skip or roles.get(c) in _EXCLUDED_ROLES:
            continue
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            out.append(c)
    return out


def as_time(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_numeric_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce")


def snapshot_history(
    X: pd.DataFrame, cols: list[str], time_col: str | None, group_col: str | None, depth: int
) -> dict[str, Any] | None:
    """Keep the last ``depth`` rows (per group) of TRAINING data as JSON-safe state."""
    if time_col is None or depth <= 0:
        return None
    keep = _unique([*cols, time_col, group_col])
    frame = X[[c for c in keep if c in X.columns]].copy()
    frame[time_col] = as_time(frame[time_col])
    keys = [k for k in (group_col, time_col) if k]
    frame = frame.sort_values(keys, kind="mergesort")
    tail = frame.groupby(group_col, sort=False).tail(depth) if group_col else frame.tail(depth)
    is_dt = bool(pd.api.types.is_datetime64_any_dtype(tail[time_col]))
    data = {c: to_jsonable(tail[c].tolist()) for c in tail.columns}
    return {"columns": list(tail.columns), "data": data, "time_is_datetime": is_dt}


def history_frame(state: dict[str, Any] | None, time_col: str | None) -> pd.DataFrame | None:
    if not state or not time_col:
        return None
    frame = pd.DataFrame({c: state["data"][c] for c in state["columns"]})
    if state.get("time_is_datetime"):
        frame[time_col] = pd.to_datetime(frame[time_col])
    return frame


def _contiguous(new_times: pd.Series, hist_times: pd.Series) -> bool:
    new_t, hist_t = as_time(new_times).dropna(), as_time(hist_times).dropna()
    if not len(new_t) or not len(hist_t):
        return False
    first_new, last_hist = new_t.min(), hist_t.max()
    if not first_new > last_hist:
        return False
    uniq = pd.Series(np.sort(hist_t.unique()))
    if len(uniq) < 2:
        return True
    step = uniq.diff().dropna().median()
    return bool((first_new - last_hist) <= step * 1.5)


def build_work_frame(
    X: pd.DataFrame,
    cols: list[str],
    time_col: str | None,
    group_col: str | None,
    history: dict[str, Any] | None,
) -> pd.DataFrame:
    """Sorted frame of (history +) new rows; missing source columns become NaN."""
    need = _unique([*cols, time_col, group_col])
    src = pd.DataFrame(
        {c: (X[c].to_numpy() if c in X.columns else np.nan) for c in need},
        index=pd.RangeIndex(len(X)),
    )
    src[NEW_FLAG] = True
    src[POS_COL] = np.arange(len(X))
    hist = history_frame(history, time_col)
    if hist is not None and time_col in X.columns and _contiguous(X[time_col], hist[time_col]):
        hist = hist.reindex(columns=need)
        hist[NEW_FLAG] = False
        hist[POS_COL] = -1
        src = pd.concat([hist, src], ignore_index=True)
    keys = [k for k in (group_col, time_col) if k]
    if keys:
        sort_frame = src.copy()
        if time_col:
            sort_frame[time_col] = as_time(sort_frame[time_col])
        src = src.loc[sort_frame.sort_values(keys, kind="mergesort").index]
    return src.reset_index(drop=True)


def grouped(frame: pd.DataFrame, col: str, group_col: str | None):
    """Series or SeriesGroupBy so shift/rolling stay inside each group."""
    s = pd.to_numeric(frame[col], errors="coerce").astype(float)
    return s.groupby(frame[group_col], sort=False) if group_col else s


def position_in_group(frame: pd.DataFrame, group_col: str | None) -> np.ndarray:
    if group_col:
        return frame.groupby(group_col, sort=False).cumcount().to_numpy()
    return np.arange(len(frame))


def merge_back(
    X: pd.DataFrame, frame: pd.DataFrame, feats: dict[str, np.ndarray], warmup: int,
    group_col: str | None, drop_warmup: bool,
) -> pd.DataFrame:
    """Attach features to X in its original order; optionally drop warm-up rows."""
    out_feats = pd.DataFrame(feats, index=frame.index)
    out_feats["__pig__"] = position_in_group(frame, group_col)
    new_mask = frame[NEW_FLAG].astype(bool).to_numpy()
    new_rows = out_feats.loc[new_mask].copy()
    new_rows.index = frame.loc[new_mask, POS_COL].astype(int).to_numpy()
    new_rows = new_rows.sort_index()
    new_rows.index = X.index
    result = X.copy()
    for name in feats:
        result[name] = new_rows[name].to_numpy()
    if drop_warmup and warmup > 0:
        result = result.loc[new_rows["__pig__"].to_numpy() >= warmup]
    return result


def _unique(items: list[str | None]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen
