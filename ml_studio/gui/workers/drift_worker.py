"""Background worker for feature & prediction drift computation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ml_studio.core.monitoring.drift import DriftReport, build_reference_stats, compute_drift
from ml_studio.gui.workers.base_worker import WorkerBase


class DriftWorker(WorkerBase):
    """Loads a batch CSV/Parquet file and runs compute_drift against reference_stats."""

    def __init__(
        self,
        reference: dict[str, Any] | pd.DataFrame,
        batch_path: str | Path | None = None,
        batch_df: pd.DataFrame | None = None,
        pipeline: Any = None,
    ) -> None:
        super().__init__()
        self.reference = reference
        self.batch_path = Path(batch_path) if batch_path else None
        self.batch_df = batch_df
        self.pipeline = pipeline

    def do_work(self) -> DriftReport:
        self.progress.emit(10, "Loading batch file for drift analysis…")
        new_df = self.batch_df
        if new_df is None and self.batch_path is not None:
            from ml_studio.core.ingestion import LocalFileSource

            new_df = LocalFileSource(self.batch_path).load()
        if new_df is None:
            raise ValueError("Provide a batch CSV/Parquet file or DataFrame.")

        self.progress.emit(45, "Computing PSI, KS, and Chi² drift metrics…")
        ref = self.reference
        if isinstance(ref, pd.DataFrame):
            ref = build_reference_stats(ref)
        new_preds = None
        if self.pipeline is not None and hasattr(self.pipeline, "predict"):
            try:
                new_preds = self.pipeline.predict(new_df.head(2000))
            except Exception:
                new_preds = None
        report = compute_drift(ref, new_df, new_predictions=new_preds)
        self.progress.emit(100, "Drift analysis complete")
        return report
