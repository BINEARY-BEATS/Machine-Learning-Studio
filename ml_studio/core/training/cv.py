"""Cross-validation strategies."""

from __future__ import annotations

from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from ml_studio.core.training.task import TaskType


def recommend_cv_strategy(
    task: TaskType,
    n_samples: int,
    n_classes: int | None = None,
    has_groups: bool = False,
    is_time_series: bool = False,
    n_splits: int = 5,
    n_groups: int | None = None,
    gap: int = 0,
):
    if is_time_series or task == TaskType.TIME_SERIES:
        safe_gap = max(0, int(gap or 0))
        if n_samples > 0 and safe_gap >= max(1, n_samples // (n_splits + 1)):
            safe_gap = max(0, (n_samples // (n_splits + 1)) - 1)
        return TimeSeriesSplit(n_splits=n_splits, gap=safe_gap)
    if has_groups and (n_groups is None or n_groups >= 2):
        g_splits = n_splits if n_groups is None else min(n_splits, n_groups)
        return GroupKFold(n_splits=max(2, g_splits))
    if task == TaskType.CLASSIFICATION and n_classes and n_classes >= 2:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)


def get_cv_strategy(name: str, n_splits: int = 5, **kwargs):
    strategies = {
        "kfold": KFold(n_splits=n_splits, shuffle=True, random_state=42),
        "stratified": StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
        "group": GroupKFold(n_splits=n_splits),
        "timeseries": TimeSeriesSplit(n_splits=n_splits),
    }
    if name not in strategies:
        raise ValueError(f"Unknown CV strategy: {name}")
    return strategies[name]
