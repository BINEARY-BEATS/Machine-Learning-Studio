"""Resolve project-scoped model registry directories."""

from __future__ import annotations

from pathlib import Path

from ml_studio.core.project import Project


def scratch_models_dir(project_id: str) -> Path:
    return Path.home() / ".mlstudio" / "scratch" / project_id / "models"


def project_cache_dir(project_path: Path) -> Path:
    path = Path(project_path)
    return path.parent / f".{path.stem}_cache"


def resolve_registry_dir(project: Project | None) -> Path:
    """Live registry: project.models_dir when set, else scratch/<id>/models."""
    if project is None:
        return Path.home() / ".mlstudio" / "models"
    if getattr(project, "models_dir", None) is not None:
        return Path(project.models_dir)
    return scratch_models_dir(project.metadata.id)
