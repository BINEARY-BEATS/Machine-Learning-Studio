"""E1 — Optional AI explainer tests: fake provider, canary privacy check, caching, and GUI buttons."""

from __future__ import annotations

import pandas as pd
import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.core.ai.explainer import (
    ExplainerService,
    PromptBuilder,
    get_stored_api_key,
    set_stored_api_key,
)
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import Trainer, TrainingConfig
from ml_studio.gui.pages.evaluate_page import EvaluatePage
from ml_studio.gui.pages.predict_page import PredictPage
from ml_studio.gui.pages.settings_page import SettingsPage


class _FakeProvider:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def explain(self, prompt: str) -> str:
        self.calls.append(prompt)
        return "Summary: Model beats baseline.\n- Step 1\n- Step 2\n- Step 3"


def test_prompt_builder_canary_never_appears_in_prompt():
    canary = "CANARY_SECRET_ROW_VALUE_987654321"
    df = pd.DataFrame(
        {
            "customer_note": [canary, "normal_row", canary],
            "income": [50000.0, 62000.0, 71000.0],
            "churn": ["yes", "no", "yes"],
        }
    )
    eval_prompt = PromptBuilder.build_evaluation_prompt(
        task="CLASSIFICATION",
        metrics={"f1": 0.88, "accuracy": 0.90, "baseline_score": 0.55},
        verdict={"level": "good", "reasons": ["Beats baseline by 0.35"]},
        feature_importance=[("income", 0.42), ("customer_note", 0.11)],
        quality_issues=["1 column has high cardinality"],
        drift_summary={"overall": "ok", "schema_issues": []},
        dataframe=df,
    )
    assert canary not in eval_prompt
    assert "0.88" in eval_prompt
    assert "income" in eval_prompt

    # Prediction prompt without include_values=True must also omit raw feature values & canary
    pred_prompt = PromptBuilder.build_prediction_prompt(
        task="CLASSIFICATION",
        prediction=canary,
        top_factors=[{"feature": "income", "impact": 0.25}, {"feature": "customer_note", "impact": -0.08}],
        include_values=False,
        feature_values={"customer_note": canary, "income": 999999},
        dataframe=df,
    )
    assert canary not in pred_prompt
    assert "999999" not in pred_prompt

    # When user explicitly ticks include_values=True, feature_values are included
    pred_with_vals = PromptBuilder.build_prediction_prompt(
        task="CLASSIFICATION",
        prediction="yes",
        top_factors=[{"feature": "income", "impact": 0.25}],
        include_values=True,
        feature_values={"income": 77777},
    )
    assert "77777" in pred_with_vals


def test_explainer_service_caches_by_context_hash():
    fake = _FakeProvider()
    svc = ExplainerService(fake)
    prompt = PromptBuilder.build_evaluation_prompt(
        task="REGRESSION",
        metrics={"r2": 0.81, "baseline_score": 0.0},
        verdict={"level": "good", "reasons": ["Beats baseline"]},
    )
    out1 = svc.explain(prompt)
    out2 = svc.explain(prompt)
    assert out1 == out2
    assert len(fake.calls) == 1


def test_keyring_storage_helper():
    set_stored_api_key("sk-ant-test-key-12345", account="test_e1_account")
    assert get_stored_api_key(account="test_e1_account") == "sk-ant-test-key-12345"


def test_settings_ai_defaults_off_and_evaluate_predict_buttons(qtbot):
    container = AppContainer(AppConfig())
    settings = SettingsPage(container)
    qtbot.addWidget(settings)
    # OFF by default
    assert not settings.ai_enabled()
    assert "NEVER sent" in settings._ai_privacy_note.text()

    fake = _FakeProvider()
    settings.set_ai_provider(fake)
    ok, msg = settings.test_ai_connection()
    assert ok and "fake" in msg

    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0, 5.0] * 12, "y": [2.0, 4.0, 6.0, 8.0, 10.0] * 12})
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="linear_regression",
        target_column="y",
        feature_columns=["x1"],
    )
    res = Trainer().train(df, cfg)

    eval_page = EvaluatePage(container)
    qtbot.addWidget(eval_page)
    eval_page.add_run(res, "Linear Regression", "demo")
    assert eval_page._btn_explain_ai.isEnabled()
    explanation = eval_page.explain_results(provider=fake)
    assert "Summary: Model beats baseline" in explanation
    assert not eval_page._ai_explain_label.isHidden()

    pred_page = PredictPage(container)
    qtbot.addWidget(pred_page)
    from ml_studio.core.inference.predictor import Predictor
    from ml_studio.core.persistence.model_registry import _pipeline_from_result

    predictor = Predictor(_pipeline_from_result(res))
    pred_page.bind_predictor(predictor, ["x1"], TaskType.REGRESSION)
    pred_page._inputs["x1"].setText("3.5")
    pred_page._run_single()
    pred_expl = pred_page.explain_prediction_ai(provider=fake)
    assert "Summary: Model beats baseline" in pred_expl
    assert not pred_page._ai_pred_label.isHidden()
