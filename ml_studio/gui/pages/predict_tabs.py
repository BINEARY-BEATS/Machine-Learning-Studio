"""Explain + drift tab builders/handlers for PredictPage (keeps page under size limits)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.gui.layout_utils import constrain_primary_button, configure_table_header
from ml_studio.gui.pages.predict_drift import (
    build_drift_tab,
    export_drift_report,
    on_drift_row_clicked,
    pick_drift_file,
    run_drift,
)
from ml_studio.gui.widgets.card import Card


def build_explain_tab(page) -> QWidget:
    box = QWidget()
    layout = QVBoxLayout(box)
    card = Card("Feature importance")
    hint = QLabel(
        "Permutation importance on the current dataset (sampled). "
        "Requires a loaded model and an imported dataset with the training target."
    )
    hint.setObjectName("TextMuted")
    hint.setWordWrap(True)
    card.add_widget(hint)
    page._explain_btn = QPushButton("Compute importance")
    page._explain_btn.setObjectName("PrimaryButton")
    constrain_primary_button(page._explain_btn)
    page._explain_btn.clicked.connect(page._run_importance)
    card.add_widget(page._explain_btn)
    page._importance_table = QTableWidget()
    page._importance_table.setColumnCount(2)
    page._importance_table.setHorizontalHeaderLabels(["Feature", "Importance"])
    configure_table_header(
        page._importance_table.horizontalHeader(), contents_cols=(0,), stretch_cols=(1,)
    )
    page._importance_placeholder = QLabel("No importance scores yet. Click Compute importance.")
    page._importance_placeholder.setObjectName("TextMuted")
    card.add_widget(page._importance_placeholder)
    card.add_widget(page._importance_table, stretch=1)
    page._importance_table.hide()
    page._explain_status = QLabel("")
    page._explain_status.setWordWrap(True)
    card.add_widget(page._explain_status)
    layout.addWidget(card, 1)
    return box


def run_importance(page) -> None:
    if not page._predictor:
        page._explain_status.setText("Load a model first.")
        return
    win = page.window()
    controller = getattr(win, "controller", None)
    dataset = getattr(controller, "current_dataset", None) if controller else None
    result = getattr(controller, "current_result", None) if controller else None
    if dataset is None:
        page._explain_status.setText("Import the training dataset on the Data page first.")
        return
    target = getattr(result, "target_column", None) if result else None
    target = target or getattr(dataset, "target_column", None)
    features = page._features or list(
        getattr(page._predictor.pipeline, "input_feature_columns", None)
        or getattr(page._predictor.pipeline, "feature_columns", [])
        or []
    )
    if not features:
        page._explain_status.setText("No feature columns on the loaded model.")
        return
    try:
        _compute_importance(page, dataset, target, features)
    except Exception as exc:
        page._explain_status.setText(f"Explain failed: {exc}")


def _compute_importance(page, dataset, target, features) -> None:
    from ml_studio.core.evaluation.explain import compute_permutation_importance
    from ml_studio.core.training.task import TaskType

    df = dataset.dataframe
    missing = [c for c in features if c not in df.columns]
    if missing:
        page._explain_status.setText(
            f"Dataset is missing model features: {', '.join(missing[:5])}"
        )
        return
    sample = df[features].head(2000)
    task = page._task or getattr(page._predictor.pipeline, "task", None)
    unsupervised = task in (TaskType.CLUSTERING, TaskType.ANOMALY_DETECTION) if task else False
    if unsupervised or not target or target not in df.columns:
        page._explain_status.setText(
            "Permutation importance needs a target column on the current dataset."
        )
        return
    y = df.loc[sample.index, target]
    aligned = pd.concat([sample, y], axis=1).dropna()
    if len(aligned) < 10:
        page._explain_status.setText("Not enough complete rows to compute importance.")
        return
    X = page._predictor.pipeline.transform(aligned[features])
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    scores = compute_permutation_importance(
        page._predictor.pipeline.estimator, X, aligned[target], n_repeats=5
    )
    ranked = sorted(scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    page._importance_placeholder.hide()
    page._importance_table.show()
    page._importance_table.setRowCount(len(ranked))
    for i, (name, score) in enumerate(ranked):
        page._importance_table.setItem(i, 0, QTableWidgetItem(str(name)))
        page._importance_table.setItem(i, 1, QTableWidgetItem(f"{score:.6f}"))
    page._explain_status.setText(f"Computed on {len(aligned):,} rows (max 2000 sample).")


def explain_single_prediction_ai(page, provider=None) -> str:
    """Explain the current single prediction via AI (feature names + signed impacts only unless include_values checked)."""
    from ml_studio.core.ai.explainer import OllamaProvider, PromptBuilder
    from ml_studio.core.evaluation.local_explain import top_factors
    from ml_studio.gui.widgets.schema_form import collect_values
    from ml_studio.gui.workers.explainer_worker import ExplainerWorker

    if not page._predictor:
        return ""
    pipe = getattr(page._predictor, "pipeline", None)
    values = collect_values(page._inputs)
    factors = top_factors(pipe, values, k=5) if pipe is not None else []
    include_vals = bool(page._ai_include_values_cb.isChecked())
    task_val = getattr(page._task, "value", str(page._task or "REGRESSION"))
    pred_txt = page._result_label.text().replace("Prediction:", "").strip()
    prompt = PromptBuilder.build_prediction_prompt(
        task=task_val,
        prediction=pred_txt,
        top_factors=factors,
        include_values=include_vals,
        feature_values=values if include_vals else None,
    )
    prov = provider or _resolve_ai_provider(page) or OllamaProvider()
    text = ExplainerWorker(prov, prompt).do_work()
    page._ai_pred_label.setText(text)
    page._ai_pred_label.show()
    return text


def _resolve_ai_provider(page):
    win = page.window()
    pages = getattr(win, "_pages", None) or {}
    settings = pages.get("settings")
    if settings is not None and hasattr(settings, "build_ai_provider"):
        return settings.build_ai_provider()
    return None
