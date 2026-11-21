"""Model registry for versioned model storage."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ml_studio.app.logger import get_logger
from ml_studio.core.persistence.serializer import InferencePipeline, ModelVersion
from ml_studio.core.training.trainer import TrainingResult

logger = get_logger("model_registry")


def _pipeline_from_result(result: TrainingResult) -> InferencePipeline:
    return InferencePipeline(
        estimator=result.estimator,
        preprocessing=result.preprocessing,
        feature_columns=result.feature_columns,
        target_column=result.target_column,
        task=result.task,
        feature_schema=getattr(result, "feature_schema", None) or {},
        target_classes=getattr(result, "target_classes", None),
        encoding=getattr(result, "encoding", None),
        input_feature_columns=getattr(result, "input_feature_columns", None)
        or list(result.feature_columns),
        time_column=getattr(result, "time_column", None),
        freq=getattr(result, "freq", None),
        default_horizon=int(getattr(result, "default_horizon", 14) or 14),
        forecast_residuals=list(getattr(result, "forecast_residuals", None) or []),
        history_tail=getattr(result, "history_tail", None),
        reference_stats=dict(getattr(result, "reference_stats", None) or {}),
    )


def _pipeline_hash(result: TrainingResult) -> str:
    if result.preprocessing is None or not hasattr(result.preprocessing, "hash"):
        return ""
    try:
        return str(result.preprocessing.hash())
    except Exception:
        return ""


def _write_eval_artifacts(artifact_dir: Path, artifacts: dict | None) -> None:
    if not artifacts:
        return
    from ml_studio.core.serialization import to_jsonable

    with (artifact_dir / "eval_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(artifacts), f, indent=2)


class ModelRegistry:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.base_dir / "registry.json"
        self._models: dict[str, ModelVersion] = {}
        self._load_index()

    def rebind(self, base_dir: Path) -> None:
        """Point at a new directory and reload the index (project open / save-as)."""
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.base_dir / "registry.json"
        self._models = {}
        self._load_index()

    def _load_index(self) -> None:
        if not self._index_path.exists():
            return
        with self._index_path.open(encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("models", []):
            mv = ModelVersion.from_dict(item)
            # Always resolve artifacts relative to this registry root (portable projects)
            mv.artifact_dir = str(self.base_dir / mv.model_id)
            self._models[mv.model_id] = mv

    def _save_index(self) -> None:
        payload = []
        for m in self._models.values():
            d = m.to_dict()
            # Persist portable relative artifact location
            d["artifact_dir"] = m.model_id
            payload.append(d)
        with self._index_path.open("w", encoding="utf-8") as f:
            json.dump({"models": payload}, f, indent=2)

    def register(
        self,
        result: TrainingResult,
        name: str,
        dataset_id: str = "",
        dataset_version: int = 1,
        tags: list[str] | None = None,
        notes: str = "",
        hyperparameters: dict[str, Any] | None = None,
    ) -> ModelVersion:
        artifact_dir = self.base_dir / result.experiment_id
        _pipeline_from_result(result).save(artifact_dir)
        _write_eval_artifacts(artifact_dir, getattr(result, "eval_artifacts", None))
        pipe_hash = _pipeline_hash(result)
        hp = dict(hyperparameters or {})
        hp.setdefault("model_id", result.model_id)
        if pipe_hash:
            hp["pipeline_hash"] = pipe_hash
        version = ModelVersion(
            model_id=result.experiment_id,
            name=name,
            task=result.task,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            feature_schema=getattr(result, "feature_schema", None) or {},
            target_classes=getattr(result, "target_classes", None),
            metrics=result.metrics,
            hyperparameters=hp,
            training_duration=result.training_duration,
            tags=tags or [],
            notes=notes,
            artifact_dir=str(artifact_dir),
            pipeline_hash=pipe_hash,
        )
        self._models[version.model_id] = version
        self._save_index()
        logger.info("Registered model %s v%d", name, version.version)
        return version

    def load_pipeline(self, model_id: str) -> InferencePipeline:
        mv = self._models.get(model_id)
        if not mv:
            raise KeyError(f"Model not found: {model_id}")
        return InferencePipeline.load(Path(mv.artifact_dir))

    def list_models(self) -> list[ModelVersion]:
        return sorted(self._models.values(), key=lambda m: m.training_timestamp, reverse=True)

    def get(self, model_id: str) -> ModelVersion | None:
        return self._models.get(model_id)

    def archive(self, model_id: str) -> None:
        if model_id in self._models:
            self._models[model_id].tags.append("archived")
            self._save_index()

    def update_meta(
        self,
        model_id: str,
        *,
        name: str | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
    ) -> ModelVersion | None:
        mv = self._models.get(model_id)
        if not mv:
            return None
        if name is not None:
            mv.name = name
        if notes is not None:
            mv.notes = notes
        if tags is not None:
            mv.tags = list(tags)
        self._save_index()
        return mv

    def delete(self, model_id: str) -> bool:
        mv = self._models.pop(model_id, None)
        if mv is None:
            return False
        artifact = Path(mv.artifact_dir)
        if artifact.exists() and artifact.is_dir():
            shutil.rmtree(artifact, ignore_errors=True)
        self._save_index()
        return True

    def copy_tree_to(self, dest: Path) -> Path:
        """Copy all artifacts + index into dest (used when archiving a project)."""
        dest = Path(dest)
        self._save_index()
        dest.mkdir(parents=True, exist_ok=True)
        if self.base_dir.resolve() == dest.resolve():
            return dest
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.base_dir, dest)
        return dest
