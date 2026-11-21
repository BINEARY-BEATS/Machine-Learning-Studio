"""Background worker for recursive time-series forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ml_studio.gui.workers.base_worker import WorkerBase


class ForecastWorker(WorkerBase):
    """Runs Forecaster.forecast on optional fresh history CSV or training tail."""

    def __init__(
        self,
        forecaster_or_pipeline: Any,
        horizon: int,
        history_df: pd.DataFrame | None = None,
        history_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._target = forecaster_or_pipeline
        self.horizon = max(1, int(horizon))
        self.history_df = history_df
        self.history_path = Path(history_path) if history_path else None

    def do_work(self) -> dict[str, Any]:
        self.progress.emit(10, "Preparing forecast history…")
        fc = self._resolve_forecaster()
        hist = self.history_df
        if hist is None and self.history_path is not None:
            from ml_studio.core.ingestion import LocalFileSource

            hist = LocalFileSource(self.history_path).load()
        if hist is None:
            hist = getattr(fc, "history_tail", None)
        self.progress.emit(40, f"Forecasting {self.horizon} steps ahead…")
        forecast_df = fc.forecast(hist, horizon=self.horizon)
        hist_y = []
        if hist is not None and fc.target_column in hist.columns:
            tail = hist.tail(min(60, len(hist)))
            hist_y = pd.to_numeric(tail[fc.target_column], errors="coerce").dropna().tolist()
        self.progress.emit(100, "Forecast complete")
        return {
            "forecast_df": forecast_df,
            "history_y": hist_y,
            "horizon": self.horizon,
        }

    def _resolve_forecaster(self):
        if hasattr(self._target, "forecast") and hasattr(self._target, "target_column") and not hasattr(
            self._target, "forecaster"
        ):
            return self._target
        if hasattr(self._target, "forecaster"):
            return self._target.forecaster()
        pipe = getattr(self._target, "pipeline", None)
        if pipe is not None and hasattr(pipe, "forecaster"):
            return pipe.forecaster()
        raise ValueError("Bound model does not support time-series forecasting.")
