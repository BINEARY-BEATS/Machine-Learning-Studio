"""F3 — project-scoped registry + experiment round-trip."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.datasets import make_regression

from ml_studio.app.config import AppConfig
from ml_studio.core.dataset import Dataset
from ml_studio.core.experiments import ExperimentRun, ExperimentStore
from ml_studio.core.inference.predictor import Predictor
from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.persistence.registry_paths import resolve_registry_dir
from ml_studio.core.project_manager import ProjectManager
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.gui.pages.models_actions import dataset_label


@pytest.fixture
def pm(tmp_path):
    manager = ProjectManager(AppConfig())
    manager._recent_path = tmp_path / "recent_projects.json"
    return manager


def _train_reg(df):
    return Trainer().train(
        df,
        TrainingConfig(
            task=TaskType.REGRESSION,
            model_id="ridge",
            target_column="y",
            feature_columns=["f0", "f1", "f2"],
            test_size=0.25,
            random_state=3,
            cv_splits=3,
        ),
    )


def _make_run(result, mv, ds_name: str) -> ExperimentRun:
    return ExperimentRun(
        run_id=result.experiment_id,
        model_name="Ridge",
        model_id=result.model_id,
        task=result.task.value,
        dataset_name=ds_name,
        target="y",
        metrics=dict(result.metrics),
        cv_mean=(result.cv_scores or {}).get("mean"),
        cv_std=(result.cv_scores or {}).get("std"),
        duration_sec=result.training_duration,
        train_rows=result.train_size,
        test_rows=result.test_size,
        registry_id=mv.model_id,
        verdict=dict(result.verdict or {}),
    )


def test_train_save_open_restores_experiments_and_models(pm, tmp_path):
    project = pm.new_project("F3 Roundtrip")
    X, y = make_regression(n_samples=120, n_features=3, noise=5.0, random_state=3)
    df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    df["y"] = y
    ds = Dataset(_dataframe=df, name="synth_reg", target_column="y")
    project.dataset = ds
    reg_dir = resolve_registry_dir(project)
    result = _train_reg(df)
    mv = ModelRegistry(reg_dir).register(
        result,
        name="Ridge",
        dataset_id=ds.id,
        dataset_version=ds.version,
        hyperparameters={"model_id": "ridge", "dataset_name": ds.name},
    )
    assert dataset_label(mv) == "synth_reg"
    path = tmp_path / "f3.mlstudio"
    pm.save_project(path, registry_dir=reg_dir, experiment_runs=[_make_run(result, mv, ds.name)])
    pm2 = ProjectManager(AppConfig())
    pm2._recent_path = tmp_path / "recent2.json"
    opened = pm2.open_project(path)
    assert opened.experiment_runs[0].dataset_name == "synth_reg"
    reg2 = ModelRegistry(opened.models_dir)
    models = reg2.list_models()
    assert dataset_label(models[0]) == "synth_reg" and models[0].dataset_id == ds.id
    pred = Predictor(reg2.load_pipeline(models[0].model_id)).predict_single(
        {"f0": 0.1, "f1": -0.2, "f2": 0.3}
    )
    assert pred.prediction is not None


def test_experiment_store_roundtrip_core(tmp_path):
    run = ExperimentRun(
        run_id="r1",
        model_name="M",
        model_id="ridge",
        task="REGRESSION",
        dataset_name="d",
        target="y",
        metrics={"r2": 0.9},
        cv_mean=0.88,
        cv_std=0.01,
        duration_sec=1.2,
        train_rows=100,
        test_rows=25,
    )
    store = ExperimentStore(tmp_path / "experiments" / "experiments.json")
    store.save_runs([run])
    loaded = store.load_runs()
    assert len(loaded) == 1
    assert loaded[0].to_dict()["dataset_name"] == "d"
