"""Leak-free train/test split, preprocessing, and cross-validation (no Qt)."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from ml_studio.core.inference.schema_coerce import needs_auto_encode
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.data_prep import EncodingBundle
from ml_studio.core.training.task import TaskType
from ml_studio.transforms.auto_encode import AutoEncode


def apply_roles_attrs(X: pd.DataFrame, roles: dict[str, str] | None) -> pd.DataFrame:
    """Attach roles to X.attrs for Pipeline._validate_roles."""
    out = X.copy()
    attrs = dict(getattr(out, "attrs", None) or {})
    attrs["roles"] = dict(roles or {})
    out.attrs = attrs
    return out


def fit_with_weights(model, X, y, sample_weight=None):
    """Call model.fit, passing sample_weight when the estimator supports it."""
    kwargs: dict[str, Any] = {}
    if sample_weight is not None:
        try:
            if "sample_weight" in inspect.signature(model.fit).parameters:
                kwargs["sample_weight"] = np.asarray(sample_weight)
        except (TypeError, ValueError):
            pass
    model.fit(X, y, **kwargs)
    return model


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    config: Any,
    groups: pd.Series | None = None,
    time_index: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split RAW data. Supports group holdout and chronological time splits."""
    if time_index is not None and len(time_index):
        return _chronological_split(X, y, time_index, float(config.test_size))
    if groups is not None and len(groups):
        return _group_split(X, y, groups, float(config.test_size), config.random_state)

    is_ts = bool(getattr(config, "is_time_series", False))
    task = getattr(config, "task", None)
    if is_ts or task == TaskType.TIME_SERIES:
        return _tail_split(X, y, float(config.test_size))
    stratify = None
    if task == TaskType.CLASSIFICATION and y is not None:
        counts = y.value_counts()
        if y.nunique() <= 20 and int(counts.min()) >= 2:
            stratify = y
    return train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=stratify
    )


def _chronological_split(X, y, time_index, test_size: float):
    ordered = time_index.loc[X.index].sort_values(kind="mergesort").index
    Xo, yo = X.loc[ordered], y.loc[ordered]
    return _tail_split(Xo, yo, test_size)


def _tail_split(X: pd.DataFrame, y: pd.Series, test_size: float):
    n_test = max(1, int(round(len(X) * float(test_size))))
    n_train = max(1, len(X) - n_test)
    return X.iloc[:n_train], X.iloc[n_train:], y.iloc[:n_train], y.iloc[n_train:]


def prepare_time_series_inputs(
    df: pd.DataFrame, config: Any, preprocessing: Pipeline | None
) -> tuple[pd.DataFrame, pd.Series | None, Pipeline | None, list[str]]:
    """Order rows by time (per group), attach context columns for TS steps, append DropContext."""
    steps = [s for s in (preprocessing.steps if preprocessing else []) if getattr(s, "enabled", True)]
    has_ts_step = any(getattr(s, "is_time_series_transform", False) for s in steps)
    is_ts = config.task == TaskType.TIME_SERIES or config.is_time_series or bool(config.time_column)
    work = df
    if is_ts or has_ts_step:
        t_col = config.time_column or next(
            (c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None
        )
        keys = [c for c in (config.group_column, t_col) if c and c in df.columns]
        if keys:
            work = df.sort_values(keys, kind="mergesort")
    cols, extra = list(config.feature_columns), []
    if has_ts_step:
        for col in (config.time_column, config.group_column):
            if col and col in work.columns and col not in cols:
                cols.append(col)
                extra.append(col)
        if any(getattr(s, "uses_value_history", False) and (not s.columns or config.target_column in s.columns) for s in steps):
            if config.target_column in work.columns and config.target_column not in cols:
                cols.append(config.target_column)
                extra.append(config.target_column)
    prep = preprocessing
    if extra and prep is not None:
        from ml_studio.transforms.timeseries import DropContext

        prep = prep.clone_unfitted().add(DropContext(columns=extra))
    y = None if config.target_column not in work.columns else work[config.target_column].copy()
    return work[cols].copy(), y, prep, list(config.feature_columns)


def _group_split(X, y, groups, test_size: float, random_state: int):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tr, te = next(gss.split(X, y, groups.loc[X.index]))
    return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]


def fit_preprocessing(
    pipeline: Pipeline | None,
    X_train: pd.DataFrame,
    y_train: pd.Series | None,
) -> tuple[Pipeline | None, pd.DataFrame, pd.Series | None]:
    """Clone, fit_transform on TRAIN only, align y to surviving row index."""
    if pipeline is None or not getattr(pipeline, "steps", None):
        y_out = y_train.copy() if y_train is not None else None
        return None, X_train.copy(), y_out

    fitted = pipeline.clone_unfitted()
    if y_train is not None:
        X_t = fitted.fit_transform(X_train, y_train)
        y_aligned = y_train.loc[X_t.index]
    else:
        X_t = fitted.fit_transform(X_train)
        y_aligned = None
    return fitted, X_t, y_aligned


def apply_preprocessing(
    fitted: Pipeline | None,
    X: pd.DataFrame,
    y: pd.Series | None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Transform only; align y to surviving row index."""
    if fitted is None or not getattr(fitted, "steps", None):
        X_t = X.copy()
    else:
        X_t = fitted.transform(X)
    y_aligned = y.loc[X_t.index] if y is not None else None
    return X_t, y_aligned


def append_auto_encode(
    fitted: Pipeline | None,
    X_train: pd.DataFrame,
    y_train: pd.Series | None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> tuple[Pipeline, pd.DataFrame, pd.Series | None, pd.DataFrame | None, pd.Series | None]:
    """If non-numeric/NaN remain, fit AutoEncode on train and append to pipeline."""
    pipe = fitted if fitted is not None else Pipeline(steps=[])
    if not needs_auto_encode(X_train):
        return fitted if fitted is not None else pipe, X_train, y_train, X_test, y_test
    if pipe.steps and type(pipe.steps[-1]).__name__ == "AutoEncode":
        ae = pipe.steps[-1]
        X_tr = ae.transform(X_train)
    else:
        ae = AutoEncode()
        X_tr = ae.fit_transform(X_train, y_train)
        pipe.add(ae)
    y_tr = y_train.loc[X_tr.index] if y_train is not None else None
    X_te, y_te = X_test, y_test
    if X_test is not None and len(X_test):
        X_te = ae.transform(X_test)
        y_te = y_test.loc[X_te.index] if y_test is not None else None
    return pipe, X_tr, y_tr, X_te, y_te


def _align_dropna(
    X: pd.DataFrame,
    y: pd.Series | None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    if y is None:
        return X.dropna(), None
    mask = X.notna().all(axis=1) & y.notna()
    return X.loc[mask], y.loc[mask]


def _encode_fold(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    task: TaskType | None,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    pipe, X_tr, y_tr, X_va, y_va = append_auto_encode(None, X_tr, y_tr, X_va, y_va)
    del pipe  # fold-local AutoEncode only
    if task is None:
        return X_tr, y_tr, X_va, y_va
    enc = EncodingBundle().fit(X_tr, y_tr, task, target_column)
    y_tr = enc.transform_target(y_tr)
    y_va = enc.transform_target(y_va)
    X_tr, y_tr = _align_dropna(X_tr, y_tr)
    X_va, y_va = _align_dropna(X_va, y_va)
    return X_tr, y_tr, X_va, y_va


def cross_val_score_leakfree(
    model_factory: Callable[[], Any],
    preprocessing: Pipeline | None,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: Any,
    scoring: str,
    *,
    task: TaskType | None = None,
    target_column: str = "",
    groups: pd.Series | None = None,
    sample_weight: pd.Series | None = None,
) -> np.ndarray:
    """Per fold: clone prep → fit fold-train → AutoEncode → transform fold-val → score."""
    scorer = get_scorer(scoring)
    scores: list[float] = []
    split_args = (X_train, y_train) if groups is None else (X_train, y_train, groups)
    for tr_idx, va_idx in cv.split(*split_args):
        X_tr = X_train.iloc[tr_idx]
        y_tr = y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]
        y_va = y_train.iloc[va_idx]
        w_tr = sample_weight.iloc[tr_idx] if sample_weight is not None else None
        fitted, X_tr_t, y_tr_a = fit_preprocessing(preprocessing, X_tr, y_tr)
        X_va_t, y_va_a = apply_preprocessing(fitted, X_va, y_va)
        assert y_tr_a is not None and y_va_a is not None
        X_tr_t, y_tr_a, X_va_t, y_va_a = _encode_fold(
            X_tr_t, y_tr_a, X_va_t, y_va_a, task, target_column
        )
        if not len(X_tr_t) or not len(X_va_t):
            continue
        if w_tr is not None:
            w_tr = w_tr.loc[X_tr_t.index]
        model = model_factory()
        fit_with_weights(model, X_tr_t, y_tr_a, w_tr)
        scores.append(float(scorer(model, X_va_t, y_va_a)))
    return np.asarray(scores, dtype=float)



def populate_forecast_metadata(
    result: Any, config: Any, bundles: dict[str, Any], preds: Any, y_eval: Any
) -> None:
    """Populate reference_stats and forecast metadata on result."""
    _populate_reference_stats(result, bundles)
    is_ts = config.task == TaskType.TIME_SERIES or config.is_time_series or bool(config.time_column)
    if not is_ts:
        return
    from ml_studio.core.forecast.validation import infer_time_frequency

    X_tr = bundles.get("X_train_raw")
    t_col = config.time_column
    if not t_col and X_tr is not None:
        t_col = next((c for c in X_tr.columns if pd.api.types.is_datetime64_any_dtype(X_tr[c])), None)
    result.time_column = t_col
    result.default_horizon = max(1, int(getattr(config, "horizon", 14) or 14))
    if t_col and X_tr is not None and t_col in X_tr.columns:
        result.freq, _ = infer_time_frequency(X_tr[t_col])
    if y_eval is not None and preds is not None:
        res = np.asarray(y_eval, dtype=float) - np.asarray(preds, dtype=float)
        result.forecast_residuals = [float(v) for v in res if not np.isnan(v)]
    if X_tr is not None and bundles.get("y_train_raw") is not None:
        tail = X_tr.copy()
        if config.target_column and config.target_column not in tail.columns:
            tail[config.target_column] = bundles["y_train_raw"]
        result.history_tail = tail.tail(64).reset_index(drop=True)
    _attach_backtest_artifact(result, config, bundles)


def _attach_backtest_artifact(result: Any, config: Any, bundles: dict[str, Any]) -> None:
    n_win = int(getattr(config, "backtest_windows", 0) or 0)
    raw_df = bundles.get("raw_df")
    if config.task != TaskType.TIME_SERIES or n_win < 1 or raw_df is None or not result.time_column:
        return
    try:
        from ml_studio.core.forecast.engine import backtest

        prep = result.preprocessing.clone_unfitted() if result.preprocessing else None
        rep = backtest(raw_df, config, result.default_horizon, n_windows=n_win, preprocessing=prep)
        result.eval_artifacts["backtest"] = rep.to_dict()
        if rep.residuals:
            result.forecast_residuals = list(rep.residuals)
    except Exception:
        pass



def _populate_reference_stats(result: Any, bundles: dict[str, Any]) -> None:
    X_tr_raw = bundles.get("X_train_raw")
    if X_tr_raw is None or not len(X_tr_raw):
        return
    try:
        from ml_studio.core.monitoring.drift import build_reference_stats

        cols = [c for c in (result.input_feature_columns or list(X_tr_raw.columns)) if c in X_tr_raw.columns]
        train_preds = None
        if result.estimator is not None and bundles.get("X_train") is not None and len(bundles["X_train"]):
            try:
                train_preds = result.estimator.predict(bundles["X_train"])
            except Exception:
                train_preds = None
        result.reference_stats = build_reference_stats(X_tr_raw[cols], predictions=train_preds)
    except Exception:
        result.reference_stats = {}
