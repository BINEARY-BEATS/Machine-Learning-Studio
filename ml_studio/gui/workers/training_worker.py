"""Training worker — selects columns then trains off the UI thread."""

from __future__ import annotations

import pandas as pd

from ml_studio.core.training.data_prep import prepare_for_training
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.gui.workers.base_worker import WorkerBase


class TrainingWorker(WorkerBase):
    def __init__(
        self,
        df: pd.DataFrame,
        config: TrainingConfig,
        preprocessing=None,
        *,
        prepare_data: bool = True,
    ):
        super().__init__()
        self.df = df
        self.config = config
        self.preprocessing = preprocessing
        self.prepare_data = prepare_data
        self._trainer = Trainer()
        self.prep_meta: dict = {}

    def do_work(self):
        def progress(pct, msg):
            if self.is_cancelled:
                self._trainer.cancel()
            self.progress.emit(pct, msg)

        df = self.df
        config = self.config
        if self.prepare_data:
            progress(5, "Selecting training columns…")
            if self.is_cancelled:
                raise RuntimeError("Training cancelled")
            prepared_df, target, features, meta = prepare_for_training(
                df,
                config.task,
                target_column=config.target_column,
                feature_columns=config.feature_columns or None,
            )
            for col in (config.time_column, config.group_column, config.weight_column):
                if col and col in df.columns and col not in prepared_df.columns:
                    prepared_df[col] = df.loc[prepared_df.index, col]
            self.prep_meta = meta
            config.target_column = target
            config.feature_columns = features
            df = prepared_df
            progress(15, "Starting model training…")

        return self._trainer.train(
            df, config, self.preprocessing, progress_callback=progress
        )
