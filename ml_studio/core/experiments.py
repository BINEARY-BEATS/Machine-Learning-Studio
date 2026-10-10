"""Experiment run records — core (no Qt), persisted with projects."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ExperimentRun:
    run_id: str
    model_name: str
    model_id: str
    task: str
    dataset_name: str
    target: str
    metrics: dict
    cv_mean: float | None
    cv_std: float | None
    duration_sec: float
    train_rows: int
    test_rows: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    registry_id: str = ""
    y_true: object | None = None
    y_pred: object | None = None
    eval_artifacts: dict = field(default_factory=dict)
    verdict: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        metrics = dict(self.metrics or {})
        metrics.pop("confusion_matrix", None)
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "model_id": self.model_id,
            "task": self.task,
            "dataset_name": self.dataset_name,
            "target": self.target,
            "metrics": {
                k: (float(v) if hasattr(v, "item") else v)
                for k, v in metrics.items()
                if not hasattr(v, "shape") or getattr(v, "ndim", 0) == 0
            },
            "cv_mean": self.cv_mean,
            "cv_std": self.cv_std,
            "duration_sec": self.duration_sec,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "timestamp": self.timestamp.isoformat()
            if hasattr(self.timestamp, "isoformat")
            else str(self.timestamp),
            "registry_id": self.registry_id,
            "eval_artifacts": self.eval_artifacts or {},
            "verdict": self.verdict
            or metrics.get("verdict")
            or {},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentRun:
        ts = data.get("timestamp")
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts)
            except ValueError:
                ts = datetime.now(timezone.utc)
        elif not isinstance(ts, datetime):
            ts = datetime.now(timezone.utc)
        return cls(
            run_id=data.get("run_id", ""),
            model_name=data.get("model_name", ""),
            model_id=data.get("model_id", ""),
            task=data.get("task", ""),
            dataset_name=data.get("dataset_name", ""),
            target=data.get("target", ""),
            metrics=data.get("metrics", {}),
            cv_mean=data.get("cv_mean"),
            cv_std=data.get("cv_std"),
            duration_sec=float(data.get("duration_sec", 0)),
            train_rows=int(data.get("train_rows", 0)),
            test_rows=int(data.get("test_rows", 0)),
            timestamp=ts,
            registry_id=data.get("registry_id", ""),
            eval_artifacts=data.get("eval_artifacts") or {},
            verdict=data.get("verdict")
            or (data.get("metrics") or {}).get("verdict")
            or {},
        )


class ExperimentStore:
    """JSON experiment ledger next to a project file or inside a workspace dir."""

    def __init__(self, project_path: Path) -> None:
        self.project_path = Path(project_path)
        if self.project_path.suffix == ".mlstudio":
            self._path = self.project_path.with_suffix(".experiments.json")
        elif self.project_path.name == "experiments.json":
            self._path = self.project_path
        elif self.project_path.is_dir():
            # staging/extract: prefer experiments/experiments.json
            nested = self.project_path / "experiments" / "experiments.json"
            flat = self.project_path / "experiments.json"
            self._path = nested if nested.exists() or not flat.exists() else flat
            if not self._path.parent.exists():
                self._path = nested
        else:
            self._path = self.project_path.parent / "experiments.json"

    @property
    def path(self) -> Path:
        return self._path

    def save_runs(self, runs: list[ExperimentRun | Any]) -> Path:
        payload = {
            "runs": [
                r.to_dict() if hasattr(r, "to_dict") else ExperimentStore._legacy_dict(r)
                for r in runs
            ]
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return self._path

    def load_runs(self) -> list[ExperimentRun]:
        if not self._path.exists():
            return []
        data = json.loads(self._path.read_text(encoding="utf-8"))
        return [ExperimentRun.from_dict(item) for item in data.get("runs", [])]

    @staticmethod
    def _legacy_dict(run: Any) -> dict[str, Any]:
        return ExperimentRun(
            run_id=getattr(run, "run_id", ""),
            model_name=getattr(run, "model_name", ""),
            model_id=getattr(run, "model_id", ""),
            task=getattr(run, "task", ""),
            dataset_name=getattr(run, "dataset_name", ""),
            target=getattr(run, "target", ""),
            metrics=dict(getattr(run, "metrics", {}) or {}),
            cv_mean=getattr(run, "cv_mean", None),
            cv_std=getattr(run, "cv_std", None),
            duration_sec=float(getattr(run, "duration_sec", 0) or 0),
            train_rows=int(getattr(run, "train_rows", 0) or 0),
            test_rows=int(getattr(run, "test_rows", 0) or 0),
            timestamp=getattr(run, "timestamp", datetime.now(timezone.utc)),
            registry_id=getattr(run, "registry_id", ""),
            eval_artifacts=dict(getattr(run, "eval_artifacts", None) or {}),
            verdict=dict(getattr(run, "verdict", None) or {}),
        ).to_dict()
