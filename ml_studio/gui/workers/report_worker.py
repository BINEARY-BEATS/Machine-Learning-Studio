"""Background PDF report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_studio.gui.workers.base_worker import WorkerBase


class ReportWorker(WorkerBase):
    def __init__(
        self,
        model_version: Any,
        out_path: str | Path,
        *,
        eval_artifacts: dict | None = None,
        verdict: dict | None = None,
        dataset_profile: dict | None = None,
    ):
        super().__init__()
        self.model_version = model_version
        self.out_path = Path(out_path)
        self.eval_artifacts = eval_artifacts
        self.verdict = verdict
        self.dataset_profile = dataset_profile

    def do_work(self):
        from ml_studio.core.reporting.model_report import build_pdf

        self.progress.emit(10, "Building PDF report…")
        if self.is_cancelled:
            raise RuntimeError("Report cancelled")
        path = build_pdf(
            self.model_version,
            self.out_path,
            eval_artifacts=self.eval_artifacts,
            verdict=self.verdict,
            dataset_profile=self.dataset_profile,
        )
        self.progress.emit(100, "Report ready")
        return str(path)
