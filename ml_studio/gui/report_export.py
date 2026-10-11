"""Shared PDF report export helpers for Evaluate/Models pages."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PyQt6.QtWidgets import QFileDialog


def choose_report_path(parent, default_name: str = "model_report") -> Path | None:
    path, _ = QFileDialog.getSaveFileName(
        parent, "Export report (PDF)", f"{default_name}.pdf", "PDF (*.pdf)"
    )
    if not path:
        return None
    if not path.lower().endswith(".pdf"):
        path += ".pdf"
    return Path(path)


def load_eval_artifacts(artifact_dir: str | Path | None) -> dict:
    if not artifact_dir:
        return {}
    path = Path(artifact_dir) / "eval_artifacts.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def version_from_run(run) -> SimpleNamespace:
    """Adapt ExperimentRun to a ModelVersion-like object for build_pdf."""
    from ml_studio.core.training.task import TaskType

    try:
        task = TaskType(run.task)
    except Exception:
        task = run.task
    return SimpleNamespace(
        name=run.model_name,
        task=task,
        metrics=dict(run.metrics or {}),
        hyperparameters={
            "dataset_name": run.dataset_name,
            "training_config": {
                "target_column": run.target,
                "cv_splits": None,
            },
        },
        dataset_id=run.dataset_name,
        dataset_version=1,
        pipeline_hash="",
        training_timestamp=getattr(run, "timestamp", None),
    )


def dataset_profile_from_controller(controller) -> dict:
    ds = getattr(controller, "current_dataset", None)
    if ds is None:
        return {}
    return {
        "row_count": getattr(ds, "row_count", None),
        "column_count": getattr(ds, "column_count", None),
        "issues": [],
    }
