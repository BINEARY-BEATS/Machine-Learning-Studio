"""Controlled AutoML leaderboard with leak-free CV (no Qt)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.cv import recommend_cv_strategy
from ml_studio.core.training.cv_runner import (
    append_auto_encode,
    apply_preprocessing,
    cross_val_score_leakfree,
    fit_preprocessing,
)
from ml_studio.core.training.data_prep import EncodingBundle
from ml_studio.core.training.registry import MODEL_REGISTRY, get_model
from ml_studio.core.training.task import TaskType

_COST_RANK = {"low": 0, "medium": 1, "high": 2}

_AUTOML_FAST_PARAMS: dict[str, dict[str, Any]] = {
    "random_forest_classifier": {"n_estimators": 40, "n_jobs": 2},
    "random_forest_regressor": {"n_estimators": 40, "n_jobs": 2},
    "extra_trees_classifier": {"n_estimators": 40, "n_jobs": 2},
    "extra_trees_regressor": {"n_estimators": 40, "n_jobs": 2},
    "hist_gb_classifier": {"max_iter": 40},
    "hist_gb_regressor": {"max_iter": 40},
    "xgboost_classifier": {"n_estimators": 50, "n_jobs": 2},
    "xgboost_regressor": {"n_estimators": 50, "n_jobs": 2},
    "lightgbm_classifier": {"n_estimators": 50, "n_jobs": 2},
    "lightgbm_regressor": {"n_estimators": 50, "n_jobs": 2},
}


@dataclass
class LeaderboardEntry:
    rank: int
    model_id: str
    model_name: str
    cv_score: float
    cv_std: float = 0.0
    validation_score: float | None = None
    training_time: float = 0.0
    inference_time: float = 0.0
    parameters: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class AutoMLResult:
    entries: list[LeaderboardEntry] = field(default_factory=list)
    failures: list[LeaderboardEntry] = field(default_factory=list)
    best_model_id: str = ""
    best_estimator: Any = None


ProgressCb = Callable[[int, str], None]


class AutoMLRunner:
    def __init__(
        self,
        task: TaskType,
        max_models: int = 5,
        max_trials_per_model: int = 1,
        max_runtime_seconds: float = 300,
        n_cv_splits: int = 3,
        random_state: int = 42,
    ) -> None:
        self.task = task
        self.max_models = max_models
        self.max_trials = max_trials_per_model
        self.max_runtime = max_runtime_seconds
        self.n_cv_splits = n_cv_splits
        self.random_state = int(random_state)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _model_task(self) -> TaskType:
        if self.task == TaskType.TIME_SERIES:
            return TaskType.REGRESSION
        return self.task

    def _candidate_models(self) -> list[tuple[str, Any]]:
        task = self._model_task()
        items = [
            (mid, meta)
            for mid, meta in MODEL_REGISTRY.items()
            if task in meta.task_types
        ]
        items.sort(key=lambda x: (_COST_RANK.get(x[1].cost, 9), x[0]))
        return items[: self.max_models]

    def _scoring(self) -> str:
        return "r2" if self._model_task() == TaskType.REGRESSION else "f1_weighted"

    def run(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        preprocessing: Pipeline | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        progress_callback: ProgressCb | Callable[[str], None] | None = None,
        *,
        target_column: str = "",
        groups: pd.Series | None = None,
    ) -> AutoMLResult:
        if self.task in (TaskType.CLUSTERING, TaskType.ANOMALY_DETECTION):
            raise ValueError(
                "AutoML leaderboard supports supervised tasks only "
                "(classification, regression, time series)."
            )
        candidates = self._candidate_models()
        scoring = self._scoring()
        cv = self._make_cv(y_train, groups)
        entries: list[LeaderboardEntry] = []
        failures: list[LeaderboardEntry] = []
        start_total = time.time()
        best_score = float("-inf")
        best_model_id = ""
        best_estimator = None
        n = max(len(candidates), 1)
        tgt = target_column or str(y_train.name or "")

        def _emit(pct: int, msg: str) -> None:
            if progress_callback is None:
                return
            try:
                progress_callback(pct, msg)  # type: ignore[call-arg]
            except TypeError:
                progress_callback(msg)  # type: ignore[misc]

        for i, (model_id, meta) in enumerate(candidates):
            if self._cancelled or time.time() - start_total > self.max_runtime:
                _emit(int(100 * i / n), "AutoML stopped (cancelled or time limit).")
                break
            base_pct = int(100 * i / n)
            _emit(
                base_pct,
                f"[{i + 1}/{len(candidates)}] {meta.name} — starting "
                f"{self.n_cv_splits}-fold CV on {len(X_train):,} rows…",
            )
            fast = dict(_AUTOML_FAST_PARAMS.get(model_id, {}))
            params = {**(meta.default_params or {}), **fast}
            t0 = time.time()
            try:
                entry, est = self._evaluate_model(
                    model_id, meta.name, params, fast, preprocessing,
                    X_train, y_train, X_val, y_val, cv, scoring, tgt, groups,
                )
            except InterruptedError:
                break
            except Exception as exc:
                failures.append(
                    LeaderboardEntry(
                        rank=0, model_id=model_id, model_name=meta.name,
                        cv_score=float("nan"), parameters=params, error=str(exc),
                    )
                )
                _emit(base_pct, f"[{i + 1}/{len(candidates)}] {meta.name} failed ({exc})")
                continue
            entry.training_time = time.time() - t0
            entries.append(entry)
            _emit(
                int(100 * (i + 1) / n),
                f"[{i + 1}/{len(candidates)}] {meta.name} done — "
                f"CV={entry.cv_score:.4f}±{entry.cv_std:.4f}"
                + (
                    f" test={entry.validation_score:.4f}"
                    if entry.validation_score is not None else ""
                )
                + f" ({entry.training_time:.1f}s)",
            )
            if entry.cv_score > best_score:
                best_score = entry.cv_score
                best_model_id = model_id
                best_estimator = est

        entries.sort(key=lambda e: e.cv_score, reverse=True)
        for rank, entry in enumerate(entries, 1):
            entry.rank = rank
        _emit(100, f"Leaderboard ready — {len(entries)} model(s)")
        return AutoMLResult(
            entries=entries, failures=failures,
            best_model_id=best_model_id, best_estimator=best_estimator,
        )

    def _make_cv(self, y_train: pd.Series, groups: pd.Series | None):
        n_classes = None
        if self._model_task() == TaskType.CLASSIFICATION:
            n_classes = int(y_train.nunique())
        return recommend_cv_strategy(
            self.task,
            len(y_train),
            n_classes=n_classes,
            has_groups=groups is not None,
            is_time_series=self.task == TaskType.TIME_SERIES,
            n_splits=self.n_cv_splits,
            n_groups=int(groups.nunique()) if groups is not None else None,
        )

    def _evaluate_model(
        self, model_id, model_name, params, fast, prep, X_train, y_train,
        X_val, y_val, cv, scoring, target_column, groups,
    ) -> tuple[LeaderboardEntry, Any]:
        if self._cancelled:
            raise InterruptedError("cancelled")

        def factory():
            return get_model(model_id, **fast)

        scores = cross_val_score_leakfree(
            factory, prep, X_train, y_train, cv, scoring,
            task=self.task, target_column=target_column, groups=groups,
        )
        if self._cancelled:
            raise InterruptedError("cancelled")
        cv_mean = float(np.mean(scores)) if len(scores) else 0.0
        cv_std = float(np.std(scores)) if len(scores) else 0.0
        model, val_score, infer_time = _fit_holdout(
            model_id, fast, prep, X_train, y_train, X_val, y_val,
            self.task, target_column, scoring,
        )
        return LeaderboardEntry(
            rank=0, model_id=model_id, model_name=model_name,
            cv_score=cv_mean, cv_std=cv_std, validation_score=val_score,
            inference_time=infer_time, parameters=params,
        ), model


def _fit_holdout(
    model_id, fast, prep, X_train, y_train, X_val, y_val, task, target_column, scoring,
):
    fitted_prep, X_tr_t, y_tr_a = fit_preprocessing(prep, X_train, y_train)
    assert y_tr_a is not None
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_va_t, y_va_a = apply_preprocessing(fitted_prep, X_val, y_val)
    else:
        X_va_t, y_va_a = X_tr_t, y_tr_a
    X_tr_e, y_tr_e, X_va_e, y_va_e = _prepare_xy(
        X_tr_t, y_tr_a, X_va_t, y_va_a, task, target_column
    )
    model = get_model(model_id, **fast)
    model.fit(X_tr_e, y_tr_e)
    val_score = None
    if has_val:
        val_score = float(get_scorer(scoring)(model, X_va_e, y_va_e))
        infer_x = X_va_e.head(min(100, len(X_va_e)))
    else:
        infer_x = X_tr_e.head(min(100, len(X_tr_e)))
    t1 = time.time()
    try:
        _ = model.predict(infer_x)
    except Exception:
        pass
    return model, val_score, time.time() - t1


def _prepare_xy(X_tr, y_tr, X_va, y_va, task, target_column):
    _, X_tr, y_tr, X_va, y_va = append_auto_encode(None, X_tr, y_tr, X_va, y_va)
    enc = EncodingBundle().fit(X_tr, y_tr, task, target_column)
    y_tr = enc.transform_target(y_tr)
    y_va = enc.transform_target(y_va)
    return X_tr, y_tr, X_va, y_va
