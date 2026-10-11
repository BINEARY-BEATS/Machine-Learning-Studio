"""F5 — PDF model report acceptance."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from ml_studio.core.reporting.model_report import build_pdf, pdf_page_count
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig


pytest.importorskip("reportlab")
pytest.importorskip("matplotlib")


def _train_clf(tmp_path):
    X, y = make_classification(
        n_samples=120,
        n_features=5,
        n_informative=3,
        n_redundant=1,
        n_repeated=0,
        random_state=1,
    )
    cols = [f"f{i}" for i in range(5)]
    df = pd.DataFrame(X, columns=cols)
    df["y"] = y
    result = Trainer().train(
        df,
        TrainingConfig(
            task=TaskType.CLASSIFICATION,
            model_id="logistic_regression",
            target_column="y",
            feature_columns=cols,
            test_size=0.25,
            random_state=1,
            cv_splits=3,
        ),
    )
    return result


def _train_reg():
    X, y = make_regression(n_samples=100, n_features=3, noise=8.0, random_state=2)
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["y"] = y
    return Trainer().train(
        df,
        TrainingConfig(
            task=TaskType.REGRESSION,
            model_id="ridge",
            target_column="y",
            feature_columns=["a", "b", "c"],
            test_size=0.25,
            random_state=2,
            cv_splits=3,
        ),
    )


def _version_from_result(result, name: str):
    return SimpleNamespace(
        name=name,
        task=result.task,
        metrics=dict(result.metrics),
        hyperparameters={
            "dataset_name": "synth",
            "training_config": {
                "target_column": result.target_column,
                "test_size": 0.25,
                "cv_splits": 3,
                "random_state": 1,
            },
            "pipeline_hash": "abc",
        },
        dataset_id="synth",
        dataset_version=1,
        pipeline_hash="abc",
    )


def test_pdf_classification_headless(tmp_path):
    result = _train_clf(tmp_path)
    out = tmp_path / "clf.pdf"
    build_pdf(
        _version_from_result(result, "LogReg"),
        out,
        eval_artifacts=result.eval_artifacts,
        verdict=result.verdict,
        dataset_profile={"row_count": 120, "column_count": 5, "issues": ["demo issue"]},
    )
    assert out.exists()
    assert out.stat().st_size > 10_000
    assert pdf_page_count(out) >= 2


def test_pdf_regression_and_missing_artifacts(tmp_path):
    result = _train_reg()
    out = tmp_path / "reg.pdf"
    build_pdf(
        _version_from_result(result, "Ridge"),
        out,
        eval_artifacts=None,
        verdict=result.verdict,
        dataset_profile={"rows": 100, "cols": 4},
    )
    assert out.exists()
    assert out.stat().st_size > 2_000
    assert pdf_page_count(out) >= 2


def test_missing_reportlab_message(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name.startswith("reportlab"):
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    with pytest.raises(ImportError, match="reportlab"):
        build_pdf(SimpleNamespace(name="x", metrics={}, hyperparameters={}), Path("x.pdf"))
