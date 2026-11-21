"""H1 — Security tests: URL credential masking, gzip CSV fallback, SHA-256 model manifest, zip-slip, SQLite table whitelist."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_studio.app.config import AppConfig
from ml_studio.core.dataset import DataSourceType, Dataset
from ml_studio.core.ingestion import LocalFileSource
from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.persistence.serializer import InferencePipeline
from ml_studio.core.persistence.session_io import read_session, write_session
from ml_studio.core.project_manager import ProjectManager
from ml_studio.core.security import PICKLE_TRUST_WARNING, mask_url, safe_extract_zip
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig


def test_mask_url_strips_passwords_and_dataset_to_dict_never_persists_password():
    raw_url = "postgresql://admin:SuperSecret123!@db.internal.example.com:5432/prod_warehouse?sslmode=require"
    masked = mask_url(raw_url)
    assert "SuperSecret123!" not in masked
    assert masked == "postgresql://admin:***@db.internal.example.com:5432/prod_warehouse?sslmode=require"

    ds = Dataset(name="warehouse", source=raw_url, source_type=DataSourceType.SQL, _raw_source_uri=raw_url)
    meta = ds.to_dict()
    assert "SuperSecret123!" not in json.dumps(meta)
    assert "admin:***@db.internal.example.com" in meta["source"]


def test_session_io_falls_back_to_gzip_csv_never_joblib(tmp_path: Path, monkeypatch):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    ds = Dataset(name="demo", _dataframe=df)

    def _fail_parquet(*_a, **_k):
        raise ImportError("pyarrow unavailable")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _fail_parquet)
    staging = tmp_path / "staging"
    write_session(staging, dataset=ds, pipeline=None, schema_overrides={"a": "feature"})

    assert (staging / "datasets" / "data.csv.gz").exists()
    assert not (staging / "datasets" / "data.joblib").exists()
    loaded = read_session(staging)
    assert loaded["dataset"] is not None
    pd.testing.assert_frame_equal(loaded["dataset"].dataframe, df)


def test_model_artifact_sha256_manifest_verified_and_tamper_rejected(tmp_path: Path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "y": rng.normal(size=60)})
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="y",
        feature_columns=["x"],
    )
    res = Trainer().train(df, cfg)
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.register(res, name="SecureRidge")
    artifact_dir = Path(mv.artifact_dir)

    meta = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "sha256" in meta and len(meta["sha256"]) == 64

    # Untampered load succeeds
    loaded = InferencePipeline.load(artifact_dir)
    assert loaded.target_column == "y"

    # Tamper with pipeline.joblib -> InferencePipeline.load refuses to unpickle
    joblib_path = artifact_dir / "pipeline.joblib"
    joblib_path.write_bytes(joblib_path.read_bytes() + b"TAMPERED")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        InferencePipeline.load(artifact_dir)
    assert "Models are Python pickles" in PICKLE_TRUST_WARNING


def test_open_project_cleans_cache_and_blocks_zip_slip(tmp_path: Path):
    pm = ProjectManager(AppConfig())
    pm._recent_path = tmp_path / "recent.json"
    proj = pm.new_project("CleanCache")
    proj.dataset = Dataset(name="d", _dataframe=pd.DataFrame({"x": [1, 2], "y": [3, 4]}))
    archive_path = tmp_path / "clean.mlstudio"
    pm.save_project(archive_path)

    pm.open_project(archive_path)
    # No .<stem>_cache directory left beside the project file
    sibling_cache = tmp_path / ".clean_cache"
    assert not sibling_cache.exists()

    # Craft a zip-slip archive with "../escaped.txt"
    evil_zip = tmp_path / "evil.mlstudio"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escaped.txt", "pwned")
    with pytest.raises(ValueError, match="zip-slip"):
        safe_extract_zip(evil_zip, tmp_path / "target")
    assert not (tmp_path / "escaped.txt").exists()


def test_sqlite_validates_table_against_sqlite_master(tmp_path: Path):
    db_path = tmp_path / "test.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE sales (id INTEGER, amount REAL)")
        conn.execute("INSERT INTO sales VALUES (1, 42.5)")
        conn.commit()
    finally:
        conn.close()

    # Valid table loads cleanly
    df = LocalFileSource(db_path, table="sales").load()
    assert len(df) == 1

    # Unlisted / injection table name is rejected before building SQL
    with pytest.raises(ValueError, match="Invalid SQLite table"):
        LocalFileSource(db_path, table='sales"; DROP TABLE sales; --').load()
