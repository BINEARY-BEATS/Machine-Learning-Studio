"""AutoML worker — leak-free leaderboard off the UI thread."""

from __future__ import annotations

import pandas as pd

from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.automl import AutoMLRunner
from ml_studio.core.training.cv_runner import split_data
from ml_studio.core.training.trainer import TrainingConfig
from ml_studio.gui.workers.base_worker import WorkerBase


class AutoMLWorker(WorkerBase):
    """Split RAW data, then run AutoMLRunner with live progress."""

    def __init__(
        self,
        df: pd.DataFrame,
        config: TrainingConfig,
        preprocessing: Pipeline | None = None,
        *,
        max_models: int = 5,
        max_runtime_seconds: float = 180,
    ):
        super().__init__()
        self.df = df
        self.config = config
        self.preprocessing = preprocessing
        self.max_models = max_models
        self.max_runtime_seconds = max_runtime_seconds
        self._runner: AutoMLRunner | None = None

    def cancel(self) -> None:
        super().cancel()
        if self._runner is not None:
            self._runner.cancel()

    def do_work(self):
        config = self.config
        df = self.df
        self.progress.emit(5, "Preparing AutoML split…")
        if self.is_cancelled:
            raise RuntimeError("AutoML cancelled")

        max_rows = 3_000
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=config.random_state).reset_index(
                drop=True
            )
            self.progress.emit(8, f"AutoML using a {max_rows:,}-row sample for speed…")

        X = df[config.feature_columns]
        y = df[config.target_column]
        groups = None
        if config.group_column and config.group_column in df.columns:
            groups = df[config.group_column]
        time_index = None
        if config.time_column and config.time_column in df.columns:
            time_index = df[config.time_column]

        X_tr, X_va, y_tr, y_va = split_data(
            X, y, config, groups=groups, time_index=time_index
        )
        g_tr = groups.loc[X_tr.index] if groups is not None else None
        prep = None
        if self.preprocessing is not None and getattr(self.preprocessing, "steps", None):
            prep = self.preprocessing.clone_unfitted()

        self._runner = AutoMLRunner(
            config.task,
            max_models=self.max_models,
            max_runtime_seconds=self.max_runtime_seconds,
            n_cv_splits=min(3, max(2, int(config.cv_splits))),
            random_state=int(config.random_state),
        )

        def on_progress(pct: int, msg: str) -> None:
            if self.is_cancelled:
                self._runner.cancel()
            mapped = 15 + int(0.80 * max(0, min(100, pct)))
            self.progress.emit(mapped, msg)

        self.progress.emit(15, f"AutoML: comparing up to {self.max_models} models…")
        result = self._runner.run(
            X_tr,
            y_tr,
            preprocessing=prep,
            X_val=X_va,
            y_val=y_va,
            progress_callback=on_progress,
            target_column=config.target_column,
            groups=g_tr,
        )
        if self.is_cancelled:
            raise RuntimeError("AutoML cancelled")
        self.progress.emit(100, f"AutoML complete — {len(result.entries)} model(s)")
        return result
