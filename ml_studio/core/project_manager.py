"""Project lifecycle: create, open, save, autosave, recent projects."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Callable

from ml_studio.app.config import AppConfig
from ml_studio.app.logger import get_logger
from ml_studio.core.persistence.registry_paths import (
    resolve_registry_dir,
    scratch_models_dir,
)
from ml_studio.core.persistence.session_io import read_session, write_session
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.project import Project, ProjectMetadata
from ml_studio.core.security import safe_extract_zip

logger = get_logger("project_manager")

RECENT_FILE = "recent_projects.json"
MANIFEST = "manifest.json"


class ProjectManager:
    """Manages project files (.mlstudio versioned archives)."""

    SUPPORTED_FORMAT_VERSION = 2

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.current: Project | None = None
        self._recent_path = Path.home() / ".mlstudio" / RECENT_FILE
        self._listeners: list[Callable[[Project | None], None]] = []

    def subscribe(self, callback: Callable[[Project | None], None]) -> None:
        self._listeners.append(callback)

    def _notify(self) -> None:
        for cb in self._listeners:
            cb(self.current)

    def new_project(self, name: str = "Untitled Project") -> Project:
        meta = ProjectMetadata(name=name, format_version=self.SUPPORTED_FORMAT_VERSION)
        models = scratch_models_dir(meta.id)
        models.mkdir(parents=True, exist_ok=True)
        project = Project(metadata=meta, models_dir=models)
        self.current = project
        self._notify()
        logger.info("Created new project: %s", name)
        return project

    def open_project(self, path: Path) -> Project:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Project not found: {path}")
        if path.suffix != self.config.project_extension:
            raise ValueError(f"Expected {self.config.project_extension} file")
        with tempfile.TemporaryDirectory(prefix="mlstudio_open_") as tmp_str:
            extract_dir = safe_extract_zip(path, Path(tmp_str))
            manifest = _load_manifest(extract_dir, self.SUPPORTED_FORMAT_VERSION)
            project = Project(metadata=ProjectMetadata.from_dict(manifest), path=path)
            _apply_session(project, extract_dir)
        project.mark_clean()
        self.current = project
        self._add_recent(path)
        self._notify()
        logger.info("Opened project: %s", path)
        return project

    def save_project(
        self,
        path: Path | None = None,
        *,
        registry_dir: Path | None = None,
        experiment_runs: list | None = None,
    ) -> Path:
        if self.current is None:
            raise RuntimeError("No project open")
        save_path = Path(path) if path else self.current.path
        if save_path is None:
            raise ValueError("No save path specified")
        save_path = Path(save_path)
        if save_path.suffix != self.config.project_extension:
            save_path = save_path.with_suffix(self.config.project_extension)

        live_registry = registry_dir or self.current.models_dir or resolve_registry_dir(
            self.current
        )
        runs = (
            experiment_runs
            if experiment_runs is not None
            else list(self.current.experiment_runs or [])
        )
        staging = self._write_staging(save_path, live_registry, runs)
        try:
            _zip_dir(staging, save_path)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        cache_models = _sync_models_cache(live_registry, scratch_models_dir(self.current.metadata.id))
        self.current.path = save_path
        self.current.models_dir = cache_models
        self.current.experiment_runs = runs
        self.current.mark_clean()
        self._add_recent(save_path)
        self._notify()
        logger.info("Saved project: %s", save_path)
        return save_path

    def _write_staging(self, save_path: Path, live_registry: Path, runs: list) -> Path:
        staging = save_path.parent / f".{save_path.stem}_staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for sub in ("datasets", "models", "experiments", "pipelines"):
            (staging / sub).mkdir(exist_ok=True)
        self.current.metadata.format_version = self.SUPPORTED_FORMAT_VERSION
        with (staging / MANIFEST).open("w", encoding="utf-8") as f:
            json.dump(self.current.metadata.to_dict(), f, indent=2)
        with (staging / "settings.json").open("w", encoding="utf-8") as f:
            json.dump(self.current.metadata.settings, f, indent=2)
        write_session(
            staging,
            dataset=self.current.dataset,
            pipeline=self.current.pipeline,
            schema_overrides=self.current.schema_overrides,
            registry_dir=live_registry,
            experiment_runs=runs,
        )
        return staging

    def close_project(self) -> None:
        self.current = None
        self._notify()

    def get_recent_projects(self, limit: int = 10) -> list[Path]:
        if not self._recent_path.exists():
            return []
        with self._recent_path.open(encoding="utf-8") as f:
            data = json.load(f)
        valid = [Path(p) for p in data if Path(p).exists()]
        return valid[:limit]

    def _add_recent(self, path: Path) -> None:
        self._recent_path.parent.mkdir(parents=True, exist_ok=True)
        recent = self.get_recent_projects(limit=50)
        path = path.resolve()
        recent = [p for p in recent if p.resolve() != path]
        recent.insert(0, path)
        with self._recent_path.open("w", encoding="utf-8") as f:
            json.dump([str(p) for p in recent[:20]], f, indent=2)


def _zip_dir(staging: Path, save_path: Path) -> None:
    with zipfile.ZipFile(save_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in staging.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(staging))


def _sync_models_cache(live_registry: Path | None, cache_models: Path) -> Path:
    src = Path(live_registry) if live_registry else None
    if src is not None and src.exists():
        if cache_models.exists() and cache_models.resolve() != src.resolve():
            shutil.rmtree(cache_models)
        if not cache_models.exists():
            shutil.copytree(src, cache_models)
    else:
        cache_models.mkdir(parents=True, exist_ok=True)
    return cache_models


def _load_manifest(extract_dir: Path, supported: int) -> dict:
    manifest_path = extract_dir / MANIFEST
    if not manifest_path.exists():
        raise ValueError("Invalid project: missing manifest.json")
    with manifest_path.open(encoding="utf-8") as f:
        manifest = json.load(f)
    fmt = manifest.get("format_version", 0)
    if fmt > supported:
        raise ValueError(
            f"Project format v{fmt} is newer than supported v{supported}. "
            "Please upgrade Machine Learning Studio."
        )
    return manifest


def _apply_session(project: Project, extract_dir: Path) -> None:
    target_models = scratch_models_dir(project.metadata.id)
    try:
        session = read_session(extract_dir)
        project.dataset = session.get("dataset")
        project.pipeline = session.get("pipeline") or Pipeline()
        project.schema_overrides = session.get("schema_overrides") or {}
        project.experiment_runs = list(session.get("experiment_runs") or [])
        extracted_models = session.get("models_dir") or (extract_dir / "models")
        project.models_dir = _sync_models_cache(extracted_models, target_models)
    except Exception as exc:
        logger.warning("Could not fully restore session from %s: %s", project.path, exc)
        project.pipeline = Pipeline()
        target_models.mkdir(parents=True, exist_ok=True)
        project.models_dir = target_models
