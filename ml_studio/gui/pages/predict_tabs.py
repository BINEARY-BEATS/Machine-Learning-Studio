"""Explain + drift tab builders/handlers for PredictPage (keeps page under size limits)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import color_token
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.pages.predict_drift import (
    build_drift_tab,
    export_drift_report,
    on_drift_row_clicked,
    pick_drift_file,
    run_drift,
)
from ml_studio.gui.pages.predict_widgets import BarChartIcon, ImportanceBarChart


def build_explain_tab(page) -> QWidget:
    """Build stacked Explain tab: empty prerequisite checklist -> 2-col importance chart & insight."""
    stack = QStackedWidget()
    page._explain_stack = stack
    stack.addWidget(_build_explain_empty(page, stack))
    stack.addWidget(_build_explain_results(page, stack))
    refresh_explain_checklist(page)
    return stack


def _make_explain_check_lbl(parent: QWidget) -> QLabel:
    lbl = QLabel("", parent)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setTextFormat(Qt.TextFormat.RichText)
    lbl.setStyleSheet("font-size: 12px; background: transparent;")
    return lbl


def _build_explain_empty(page, parent: QWidget) -> QFrame:
    card = QFrame(parent)
    card.setObjectName("PredCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(24, 28, 24, 28)
    lay.setSpacing(10)
    lay.addStretch(1)
    box = QFrame(card)
    box.setObjectName("PredUploadIconBox")
    box.setFixedSize(48, 48)
    bl = QVBoxLayout(box)
    bl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._explain_icon = BarChartIcon(page._mode, box)
    bl.addWidget(page._explain_icon)
    title = QLabel("See which features drive your predictions", card)
    title.setAlignment(Qt.AlignmentFlag.AlignCenter)
    title.setStyleSheet("font-size: 16px; font-weight: 700; background: transparent;")
    sub = QLabel(
        "Permutation importance on a sample of the current dataset. It needs a loaded model\n"
        "and a dataset that includes the training target.",
        card,
    )
    sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
    sub.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._explain_empty_sub = sub
    page._explain_chk_model = _make_explain_check_lbl(card)
    page._explain_chk_data = _make_explain_check_lbl(card)
    page._explain_chk_target = _make_explain_check_lbl(card)
    page._explain_btn = QPushButton("Compute importance", card)
    page._explain_btn.setObjectName("PrimaryButton")
    page._explain_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    constrain_primary_button(page._explain_btn)
    page._explain_btn.clicked.connect(page._run_importance)
    page._explain_empty_note = QLabel("Uses up to 2,000 sampled rows.", card)
    page._explain_empty_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._explain_empty_note.setStyleSheet(f"font-size: 11px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    for w in (box, title, sub, page._explain_chk_model, page._explain_chk_data, page._explain_chk_target, page._explain_btn, page._explain_empty_note):
        lay.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
    lay.addStretch(1)
    return card


def _build_explain_results(page, parent: QWidget) -> QWidget:
    root = QWidget(parent)
    split = QHBoxLayout(root)
    split.setContentsMargins(0, 0, 0, 0)
    split.setSpacing(14)
    split.addWidget(_build_explain_left(page, root), 21)
    split.addWidget(_build_explain_right(page, root), 10)
    return root


def _build_explain_left(page, parent: QWidget) -> QFrame:
    left = QFrame(parent)
    left.setObjectName("PredCard")
    ll = QVBoxLayout(left)
    ll.setContentsMargins(18, 16, 18, 16)
    ll.setSpacing(10)
    top = QHBoxLayout()
    tcol = QVBoxLayout()
    tcol.setSpacing(2)
    t_lbl = QLabel("Which features matter most", left)
    t_lbl.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
    sub = QLabel("Permutation importance: how much the score drops when a feature is shuffled.", left)
    sub.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._explain_res_sub = sub
    tcol.addWidget(t_lbl)
    tcol.addWidget(sub)
    re_btn = QPushButton("Recompute", left)
    re_btn.setObjectName("GhostButton")
    re_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    re_btn.clicked.connect(page._run_importance)
    top.addLayout(tcol, 1)
    top.addWidget(re_btn)
    page._importance_chart = ImportanceBarChart(page._mode, left)
    page._importance_table = QTableWidget(left)
    page._importance_table.setColumnCount(2)
    page._importance_table.setHorizontalHeaderLabels(["Feature", "Importance"])
    configure_table_header(page._importance_table.horizontalHeader(), contents_cols=(0,), stretch_cols=(1,))
    page._importance_table.hide()
    page._importance_placeholder = QLabel("", left)
    page._importance_placeholder.hide()
    page._explain_status = QLabel("", left)
    page._explain_status.setWordWrap(True)
    page._explain_status.setStyleSheet(f"font-size: 11px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    ll.addLayout(top)
    ll.addWidget(page._importance_chart, 1)
    ll.addWidget(page._importance_table)
    ll.addWidget(page._explain_status)
    return left


def _build_explain_right(page, parent: QWidget) -> QFrame:
    right = QFrame(parent)
    right.setObjectName("PredCard")
    right.setMinimumWidth(260)
    right.setMaximumWidth(350)
    rl = QVBoxLayout(right)
    rl.setContentsMargins(16, 16, 16, 16)
    rl.setSpacing(10)
    ey = QLabel("WHAT THIS TELLS YOU", right)
    ey.setStyleSheet(f"font-size: 10px; font-weight: 700; letter-spacing: 0.8px; color: {color_token(page._mode, 'primary')}; background: transparent;")
    page._explain_insights_title = ey
    page._explain_insights = QLabel("", right)
    page._explain_insights.setWordWrap(True)
    page._explain_insights.setStyleSheet("font-size: 12px; background: transparent;")
    rl.addWidget(ey)
    rl.addWidget(page._explain_insights)
    rl.addStretch(1)
    return right


def _get_controller(page):
    if hasattr(page, "_resolve_controller"):
        return page._resolve_controller()
    return getattr(page.window(), "controller", None)


def refresh_explain_checklist(page) -> None:
    """Update the 3 prerequisite checklist rows on the Explain empty card."""
    if not hasattr(page, "_explain_chk_model"):
        return
    pri = color_token(page._mode, "primary")
    warn = color_token(page._mode, "warning")
    txt = color_token(page._mode, "text")
    mut = color_token(page._mode, "text_muted")
    ctrl = _get_controller(page)
    dataset = getattr(ctrl, "current_dataset", None) if ctrl else None
    result = getattr(ctrl, "current_result", None) if ctrl else None
    model_lbl = getattr(page, "_model_display_label", "") or ("Loaded model" if page._predictor else "")
    target = (getattr(result, "target_column", None) if result else None) or (getattr(dataset, "target_column", None) if dataset else None) or getattr(getattr(page._predictor, "pipeline", None), "target_column", None)

    def _fmt(ok: bool, msg: str) -> str:
        glyph, c = ("✓", pri) if ok else ("!", warn)
        return f"<span style='color:{c}; font-weight:700;'>{glyph}</span> &nbsp;<span style='color:{txt if ok else mut};'>{msg}</span>"

    page._explain_chk_model.setText(_fmt(bool(page._predictor), f"Model loaded: {model_lbl}" if page._predictor else "Load a model first"))
    page._explain_chk_data.setText(_fmt(dataset is not None, f"Dataset imported: {dataset.name}" if dataset is not None else "Import a dataset on the Data page first"))
    page._explain_chk_target.setText(_fmt(bool(target), f"Training target found: {target}" if target else "Dataset must include the training target column"))


def run_importance(page) -> None:
    if not page._predictor:
        page._explain_empty_note.setText("Load a model first.")
        return
    controller = _get_controller(page)
    dataset = getattr(controller, "current_dataset", None) if controller else None
    result = getattr(controller, "current_result", None) if controller else None
    if dataset is None:
        page._explain_empty_note.setText("Import the training dataset on the Data page first.")
        return
    target = getattr(result, "target_column", None) if result else None
    target = target or getattr(dataset, "target_column", None)
    features = page._features or list(
        getattr(page._predictor.pipeline, "input_feature_columns", None)
        or getattr(page._predictor.pipeline, "feature_columns", [])
        or []
    )
    if not features:
        page._explain_empty_note.setText("No feature columns on the loaded model.")
        return
    try:
        _compute_importance(page, dataset, target, features)
    except Exception as exc:
        page._explain_status.setText(f"Explain failed: {exc}")
        page._explain_empty_note.setText(f"Explain failed: {exc}")


def _compute_importance(page, dataset, target, features) -> None:
    from ml_studio.core.evaluation.explain import compute_permutation_importance
    from ml_studio.core.training.task import TaskType

    df = dataset.dataframe
    missing = [c for c in features if c not in df.columns]
    if missing:
        page._explain_empty_note.setText(f"Dataset is missing model features: {', '.join(missing[:5])}")
        return
    sample = df[features].head(2000)
    task = page._task or getattr(page._predictor.pipeline, "task", None)
    unsupervised = task in (TaskType.CLUSTERING, TaskType.ANOMALY_DETECTION) if task else False
    if unsupervised or not target or target not in df.columns:
        page._explain_empty_note.setText("Permutation importance needs a target column on the current dataset.")
        return
    y = df.loc[sample.index, target]
    aligned = pd.concat([sample, y], axis=1).dropna()
    if len(aligned) < 10:
        page._explain_empty_note.setText("Not enough complete rows to compute importance.")
        return
    X = page._predictor.pipeline.transform(aligned[features])
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    scores = compute_permutation_importance(page._predictor.pipeline.estimator, X, aligned[target], n_repeats=5)
    ranked = sorted(scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    page._importance_table.setRowCount(len(ranked))
    for i, (name, score) in enumerate(ranked):
        page._importance_table.setItem(i, 0, QTableWidgetItem(str(name)))
        page._importance_table.setItem(i, 1, QTableWidgetItem(f"{score:.6f}"))
    page._importance_chart.set_scores(ranked)
    page._explain_insights.setText(_build_explain_narrative(ranked))
    page._explain_status.setText(f"Computed on {len(aligned):,} rows (max 2,000 sample).")
    page._explain_stack.setCurrentIndex(1)


def _build_explain_narrative(ranked: list[tuple[str, float]]) -> str:
    if not ranked:
        return "No feature importance scores were returned."
    peak = max((abs(v) for _, v in ranked), default=0.0) or 1.0
    pos = [k for k, v in ranked if v >= peak * 0.1]
    low = [k for k, v in ranked if 0 <= v < peak * 0.1]
    neg = [k for k, v in ranked if v < 0]
    parts: list[str] = []
    top = pos[:3] or [k for k, _ in ranked[:2]]
    parts.append(f"{', '.join(top[:-1])} and {top[-1]} carry most of the signal." if len(top) >= 2 else f"{top[0]} carries most of the signal.")
    if low:
        names = ", ".join(low[:4])
        parts.append(f"{names} {'is' if len(low) == 1 else 'are'} small relative to the top drivers, so shuffling {'it' if len(low) == 1 else 'them'} barely changes predictions.")
    if neg:
        parts.append("A negative value (red) means the model did slightly better with the feature shuffled, so it adds noise.")
    return "\n\n".join(parts)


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
    if hasattr(page, "_ai_pred_card"):
        page._ai_pred_card.show()
    return text


def _resolve_ai_provider(page):
    win = page.window()
    pages = getattr(win, "_pages", None) or {}
    settings = pages.get("settings")
    if settings is not None and hasattr(settings, "build_ai_provider"):
        return settings.build_ai_provider()
    return None
