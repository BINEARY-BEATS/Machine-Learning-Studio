"""Serialize / deserialize project session artifacts (dataset + pipeline + models)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from ml_studio.app.logger import get_logger
from ml_studio.core.dataset import DataSourceType, Dataset
from ml_studio.core.experiments import ExperimentRun, ExperimentStore
from ml_studio.core.pipeline import Pipeline

logger = get_logger("session_io")

SESSION_FILE = "session.json"
DATASET_META = "datasets/meta.json"
DATASET_PARQUET = "datasets/data.parquet"
DATASET_CSV_GZ = "datasets/data.csv.gz"
PIPELINE_FILE = "pipelines/prepare.json"
EXPERIMENTS_FILE = "experiments/experiments.json"
MODELS_DIR = "models"


def write_session(
    staging: Path,
    *,
    dataset: Dataset | None,
    pipeline: Pipeline | None,
    schema_overrides: dict[str, str] | None,
    registry_dir: Path | None = None,
    experiment_runs: list[ExperimentRun] | None = None,
) -> None:
    """Write session files into a staging directory before zipping."""
    for sub in ("datasets", "pipelines", "experiments", MODELS_DIR):
        (staging / sub).mkdir(parents=True, exist_ok=True)
    dataset_format = _write_dataset(staging, dataset)
    _write_pipeline(staging, pipeline)
    if registry_dir is not None and Path(registry_dir).exists():
        dest = staging / MODELS_DIR
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(registry_dir, dest)
    if experiment_runs is not None:
        ExperimentStore(staging / EXPERIMENTS_FILE).save_runs(experiment_runs)
    session = {
        "schema_overrides": schema_overrides or {},
        "has_dataset": dataset_format is not None,
        "has_pipeline": bool(pipeline and pipeline.steps),
        "dataset_format": dataset_format,
        "has_models": bool(registry_dir and Path(registry_dir).exists()),
        "has_experiments": bool(experiment_runs),
    }
    with (staging / SESSION_FILE).open("w", encoding="utf-8") as f:
        json.dump(session, f, indent=2)


def read_session(extract_dir: Path) -> dict[str, Any]:
    """Load session: dataset, pipeline, schema_overrides, experiment_runs, models_dir."""
    session: dict[str, Any] = {}
    session_path = extract_dir / SESSION_FILE
    if session_path.exists():
        with session_path.open(encoding="utf-8") as f:
            session = json.load(f) or {}
    schema_overrides = dict(session.get("schema_overrides") or {})
    dataset = _read_dataset(extract_dir, session)
    pipeline = None
    pipeline_path = extract_dir / PIPELINE_FILE
    if pipeline_path.exists():
        with pipeline_path.open(encoding="utf-8") as f:
            pipeline = Pipeline.from_dict(json.load(f))
    models_dir = extract_dir / MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    return {
        "dataset": dataset,
        "pipeline": pipeline,
        "schema_overrides": schema_overrides,
        "experiment_runs": _load_experiments(extract_dir),
        "models_dir": models_dir,
    }


def _write_dataset(staging: Path, dataset: Dataset | None) -> str | None:
    if dataset is None or dataset.dataframe.empty:
        return None
    dataset_format = _write_dataframe(staging, dataset.dataframe)
    meta = dataset.to_dict()
    meta["dataframe_format"] = dataset_format
    with (staging / DATASET_META).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return dataset_format


def _write_pipeline(staging: Path, pipeline: Pipeline | None) -> None:
    if pipeline is None or not pipeline.steps:
        return
    from ml_studio.core.serialization import to_jsonable

    with (staging / PIPELINE_FILE).open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(pipeline.to_dict(include_state=False)), f, indent=2)


def _read_dataset(extract_dir: Path, session: dict[str, Any]) -> Dataset | None:
    meta_path = extract_dir / DATASET_META
    if not meta_path.exists():
        return None
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    fmt = meta.get("dataframe_format") or session.get("dataset_format")
    df = _read_dataframe(extract_dir, fmt)
    if df is None:
        return None
    return Dataset(
        id=meta.get("id") or __import__("uuid").uuid4().hex,
        name=meta.get("name", "Dataset"),
        source=meta.get("source", ""),
        source_type=DataSourceType(meta.get("source_type", "memory")),
        version=int(meta.get("version", 1)),
        _dataframe=df,
        schema_id=meta.get("schema_id", ""),
        target_column=meta.get("target_column"),
    )


def _load_experiments(extract_dir: Path) -> list[ExperimentRun]:
    nested = extract_dir / EXPERIMENTS_FILE
    flat = extract_dir / "experiments.json"
    for path in (nested, flat):
        if path.exists():
            return ExperimentStore(path).load_runs()
    return []


def _write_dataframe(staging: Path, df: pd.DataFrame) -> str:
    parquet_path = staging / DATASET_PARQUET
    try:
        df.to_parquet(parquet_path, index=False)
        return "parquet"
    except Exception as exc:
        logger.info("Parquet save unavailable (%s); falling back to gzip CSV (no joblib)", exc)
        df.to_csv(staging / DATASET_CSV_GZ, index=False, compression="gzip")
        return "csv.gz"


def _read_dataframe(extract_dir: Path, fmt: str | None) -> pd.DataFrame | None:
    parquet_path = extract_dir / DATASET_PARQUET
    csv_gz_path = extract_dir / DATASET_CSV_GZ

    if fmt == "parquet" or (fmt is None and parquet_path.exists()):
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)
    if fmt == "csv.gz" or csv_gz_path.exists():
        if csv_gz_path.exists():
            return pd.read_csv(csv_gz_path, compression="gzip")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return None
