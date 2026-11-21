"""Drift metric unit tests."""

import numpy as np
import pandas as pd

from ml_studio.core.evaluation.drift import drift_report, ks_statistic, psi


def test_psi_identical_near_zero():
    rng = np.random.RandomState(0)
    x = rng.randn(500)
    assert psi(x, x.copy()) < 0.05


def test_psi_shifted_higher():
    rng = np.random.RandomState(0)
    a = rng.randn(500)
    b = rng.randn(500) + 2.0
    assert psi(a, b) > psi(a, a.copy())


def test_drift_report_flags_shift():
    ref = pd.DataFrame({"x": np.random.randn(200), "y": np.random.randn(200)})
    cur = pd.DataFrame({"x": np.random.randn(200) + 3, "y": np.random.randn(200)})
    report = drift_report(ref, cur, columns=["x", "y"])
    assert report["n_columns"] == 2
    assert report["overall"] in ("stable", "shift", "drift")
    assert any(r["column"] == "x" for r in report["columns"])


def test_ks_statistic_range():
    a = np.random.randn(100)
    b = np.random.randn(100) + 1
    k = ks_statistic(a, b)
    assert 0 <= k <= 1



def test_d1_identical_data_all_ok():
    from ml_studio.core.monitoring.drift import build_reference_stats, compute_drift

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "age": rng.normal(35.0, 8.0, size=200),
            "city": rng.choice(["Lahore", "Karachi", "Islamabad"], size=200),
        }
    )
    ref = build_reference_stats(df, predictions=rng.normal(0.5, 0.1, size=200))
    rep = compute_drift(ref, df.copy())
    assert rep.overall == "ok"
    assert not rep.schema_issues
    assert all(f.status == "ok" for f in rep.per_feature)
    assert all((f.psi or 0.0) < 0.05 for f in rep.per_feature)


def test_d1_shifted_mean_triggers_alert():
    from ml_studio.core.monitoring.drift import build_reference_stats, compute_drift

    rng = np.random.default_rng(1)
    ref_df = pd.DataFrame(
        {
            "income": rng.normal(50.0, 5.0, size=300),
            "city": rng.choice(["Lahore", "Karachi"], size=300, p=[0.8, 0.2]),
        }
    )
    new_df = pd.DataFrame(
        {
            "income": rng.normal(75.0, 5.0, size=300),  # large mean shift
            "city": rng.choice(["Lahore", "Karachi"], size=300, p=[0.8, 0.2]),
        }
    )
    rep = compute_drift(build_reference_stats(ref_df), new_df)
    assert rep.overall == "alert"
    income = next(f for f in rep.per_feature if f.name == "income")
    assert income.status == "alert"
    assert income.psi is not None and income.psi > 0.25
    assert income.ks_pvalue is not None and income.ks_pvalue < 0.001


def test_d1_new_category_and_schema_issues():
    from ml_studio.core.monitoring.drift import build_reference_stats, compute_drift

    rng = np.random.default_rng(2)
    ref_df = pd.DataFrame(
        {
            "age": rng.normal(30.0, 5.0, size=100),
            "city": rng.choice(["Lahore", "Karachi"], size=100),
        }
    )
    new_df = pd.DataFrame(
        {
            "age": rng.normal(30.0, 5.0, size=100),
            "city": rng.choice(["Lahore", "Multan"], size=100),  # 'Multan' unseen
            "extra_col": np.ones(100),
        }
    )
    rep = compute_drift(build_reference_stats(ref_df), new_df)
    assert any("Unseen category in 'city': Multan" in s for s in rep.schema_issues)
    assert any("New column: 'extra_col'" in s for s in rep.schema_issues)
    city = next(f for f in rep.per_feature if f.name == "city")
    assert "Multan" in city.unseen_categories
    assert city.chi2_pvalue is not None


def test_d1_fewer_than_30_rows_insufficient_data():
    from ml_studio.core.monitoring.drift import build_reference_stats, compute_drift

    rng = np.random.default_rng(3)
    ref_df = pd.DataFrame({"x": rng.normal(size=100), "c": rng.choice(["a", "b"], size=100)})
    small_df = pd.DataFrame({"x": rng.normal(size=18), "c": rng.choice(["a", "b"], size=18)})
    rep = compute_drift(build_reference_stats(ref_df), small_df)
    assert rep.overall == "insufficient data"
    assert all(f.status == "insufficient data" for f in rep.per_feature)


def test_d1_registry_persists_reference_stats(tmp_path):
    from ml_studio.core.persistence.model_registry import ModelRegistry
    from ml_studio.core.training.task import TaskType
    from ml_studio.core.training.trainer import Trainer, TrainingConfig

    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {
            "num": rng.normal(10.0, 2.0, size=120),
            "cat": rng.choice(["A", "B", "C"], size=120),
            "y": rng.normal(5.0, 1.0, size=120),
        }
    )
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="y",
        feature_columns=["num", "cat"],
    )
    res = Trainer().train(df, cfg)
    assert "num" in res.reference_stats.get("features", {})
    assert "cat" in res.reference_stats.get("features", {})
    reg = ModelRegistry(tmp_path / "models")
    mv = reg.register(res, name="DriftModel")
    loaded = reg.load_pipeline(mv.model_id)
    assert "num" in loaded.reference_stats.get("features", {})
    assert loaded.reference_stats["features"]["num"]["kind"] == "numeric"
    assert loaded.reference_stats["features"]["cat"]["kind"] == "categorical"
