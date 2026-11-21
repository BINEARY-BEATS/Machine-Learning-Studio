"""Export a registered model as a standalone FastAPI microservice (no PyQt6 dependency)."""

from __future__ import annotations

import json
import secrets
import shutil
from pathlib import Path
from string import Template
from typing import Any

from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.persistence.serializer import InferencePipeline, ModelVersion
from ml_studio.core.serialization import to_jsonable

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_ML_STUDIO_ROOT = Path(__file__).resolve().parents[2]

_VENDORED_FILES = (
    "app/logger.py",
    "core/pipeline.py",
    "core/schema.py",
    "core/security.py",
    "core/serialization.py",
    "core/session_schema.py",
    "core/persistence/serializer.py",
    "core/inference/schema_coerce.py",
    "core/training/task.py",
    "core/training/data_prep.py",
    "core/training/unsupervised.py",
    "core/training/registry.py",
    "core/training/cv_runner.py",
    "core/evaluation/local_explain.py",
    "core/forecast/engine.py",
    "core/forecast/validation.py",
)

_VENDORED_PACKAGES = (
    "",
    "app",
    "core",
    "core/persistence",
    "core/inference",
    "core/training",
    "core/evaluation",
    "core/forecast",
    "transforms",
)


def build_api_schema(pipeline: InferencePipeline) -> dict[str, Any]:
    """Build Appendix B /schema JSON payload from an InferencePipeline."""
    raw_schema = dict(pipeline.feature_schema or {})
    cols = list(raw_schema.keys()) or list(pipeline.input_feature_columns or pipeline.feature_columns)
    features = [_feature_entry(name, dict(raw_schema.get(name) or {})) for name in cols]
    task_val = pipeline.task.value if hasattr(pipeline.task, "value") else str(pipeline.task)
    payload: dict[str, Any] = {
        "task": task_val,
        "target": pipeline.target_column,
        "target_classes": list(pipeline.target_classes) if pipeline.target_classes else None,
        "features": features,
    }
    if task_val == "TIME_SERIES":
        payload["time"] = {
            "column": pipeline.time_column or "date",
            "freq": pipeline.freq or "D",
            "default_horizon": int(pipeline.default_horizon or 14),
        }
    return to_jsonable(payload)


def _feature_entry(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    kind = str(spec.get("kind") or "numeric")
    nullable = bool(spec.get("nullable", True))
    entry: dict[str, Any] = {"name": str(name), "kind": kind, "required": not nullable, "nullable": nullable}
    if kind == "numeric":
        for k, out_k in (("min", "min"), ("max", "max"), ("ref", "example")):
            if spec.get(k) is not None:
                entry[out_k] = spec[k]
    elif kind == "categorical":
        entry["categories"] = list(spec.get("categories") or [])
        if spec.get("ref") is not None:
            entry["example"] = spec["ref"]
    return to_jsonable(entry)


def export_service(
    model_id: str,
    registry: ModelRegistry,
    out_dir: str | Path,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Export model artifact + FastAPI service + vendored Qt-free ml_studio runtime into ``out_dir``."""
    mv = registry.get(model_id)
    if mv is None:
        raise KeyError(f"Model '{model_id}' not found in registry.")
    pipeline = registry.load_pipeline(model_id)
    key = api_key or secrets.token_urlsafe(24)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    schema = build_api_schema(pipeline)
    _write_model_bundle(dest / "model", mv, pipeline, schema)
    _vendor_minimal_runtime(dest / "ml_studio")
    _render_service_files(dest, mv, schema, key)
    return {
        "out_dir": dest,
        "api_key": key,
        "model_id": mv.model_id,
        "model_name": mv.name or mv.model_id,
        "schema": schema,
    }


def _write_model_bundle(
    model_dir: Path, mv: ModelVersion, pipeline: InferencePipeline, schema: dict[str, Any]
) -> None:
    from ml_studio.core.security import sha256_file

    artifact_path = pipeline.save(model_dir)
    meta_path = model_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update(
        {
            "model_id": mv.model_id,
            "name": mv.name or mv.model_id,
            "version": mv.version,
            "sha256": sha256_file(artifact_path),
        }
    )
    meta_path.write_text(json.dumps(to_jsonable(meta), indent=2), encoding="utf-8")
    (model_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")


def _vendor_minimal_runtime(target_pkg: Path) -> None:
    if target_pkg.exists():
        shutil.rmtree(target_pkg)
    for rel_pkg in _VENDORED_PACKAGES:
        pkg_dir = target_pkg / rel_pkg if rel_pkg else target_pkg
        pkg_dir.mkdir(parents=True, exist_ok=True)
        init_file = pkg_dir / "__init__.py"
        if not init_file.exists():
            init_file.write_text('"""Minimal vendored ml_studio runtime (no PyQt6)."""\n', encoding="utf-8")
    transforms_src = _ML_STUDIO_ROOT / "transforms"
    for py_file in transforms_src.glob("*.py"):
        shutil.copy2(py_file, target_pkg / "transforms" / py_file.name)
    for rel_path in _VENDORED_FILES:
        src = _ML_STUDIO_ROOT / rel_path
        dst = target_pkg / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _render_service_files(
    dest: Path, mv: ModelVersion, schema: dict[str, Any], api_key: str
) -> None:
    ctx = _build_template_context(mv, schema, api_key)
    mapping = {
        "app.py.tpl": "app.py",
        "requirements.txt.tpl": "requirements.txt",
        "Dockerfile.tpl": "Dockerfile",
        "README.md.tpl": "README.md",
        "env.example.tpl": ".env.example",
    }
    for tpl_name, out_name in mapping.items():
        raw = (_TEMPLATES_DIR / tpl_name).read_text(encoding="utf-8")
        rendered = Template(raw).safe_substitute(ctx)
        (dest / out_name).write_text(rendered, encoding="utf-8")


def _build_template_context(
    mv: ModelVersion, schema: dict[str, Any], api_key: str
) -> dict[str, str]:
    import joblib
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn

    example_feats = {
        f["name"]: (
            f.get("example")
            if f.get("example") is not None
            else ((f.get("categories") or ["value"])[0] if f["kind"] == "categorical" else 1.0)
        )
        for f in schema.get("features", [])
    }
    return {
        "MODEL_ID": mv.model_id,
        "MODEL_NAME": mv.name or mv.model_id,
        "DEFAULT_API_KEY": api_key,
        "API_KEY": api_key,
        "TASK": schema.get("task", "REGRESSION"),
        "TARGET": schema.get("target", ""),
        "EXAMPLE_FEATURES": json.dumps(example_feats),
        "FASTAPI_VERSION": "0.110.0",
        "UVICORN_VERSION": "0.27.0",
        "SKLEARN_VERSION": sklearn.__version__,
        "PANDAS_VERSION": pd.__version__,
        "NUMPY_VERSION": np.__version__,
        "SCIPY_VERSION": scipy.__version__,
        "JOBLIB_VERSION": joblib.__version__,
    }
