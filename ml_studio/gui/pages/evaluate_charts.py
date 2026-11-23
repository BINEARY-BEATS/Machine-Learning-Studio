"""Charts, Per-class panel, Backtest panel, and AI explanation helpers for EvaluatePage."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.charts.plots import PlotCard, charts_for_artifacts
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.pages.evaluate_charts_widgets import (
    ConfusionMatrixCard, EvalScatterCard, FeatureImportanceCard,
)
from ml_studio.gui.pages.evaluate_tabs import BacktestTrendIcon, F1BarDelegate
from ml_studio.gui.workers.explainer_worker import ExplainerWorker


def build_charts_host() -> tuple[QWidget, QVBoxLayout]:
    """Return scrollable container + inner QVBoxLayout for Evaluate chart cards."""
    scroll = QScrollArea()
    scroll.setObjectName("EvalScrollArea")
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    content = QWidget()
    content.setObjectName("transparentWidget")
    lay = QVBoxLayout(content)
    lay.setContentsMargins(0, 0, 2, 0)
    lay.setSpacing(14)
    scroll.setWidget(content)
    return scroll, lay


def build_per_class_table() -> QTableWidget:
    """Return styled 5-column Per-class table with inline F1 bar delegate."""
    table = QTableWidget()
    table.setObjectName("EvalPerClassTable")
    table.setColumnCount(5)
    table.setHorizontalHeaderLabels(["CLASS", "PRECISION", "RECALL", "F1", "SUPPORT"])
    for col in range(5):
        item = table.horizontalHeaderItem(col)
        if item is not None:
            item.setTextAlignment((Qt.AlignmentFlag.AlignRight if col in (1, 2, 4) else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    configure_table_header(table.horizontalHeader(), contents_cols=(0, 1, 2, 4), stretch_cols=(3,))
    delegate = F1BarDelegate(parent=table)
    table.setItemDelegateForColumn(3, delegate)
    table._f1_delegate = delegate
    return table


def build_per_class_panel(table: QTableWidget) -> tuple[QWidget, QLabel]:
    """Wrap Per-class table in a card plus a bottom 'Where it struggles' insight banner."""
    host = QWidget()
    root = QVBoxLayout(host)
    root.setContentsMargins(0, 0, 0, 0)
    root.setSpacing(12)
    card = QFrame(host)
    card.setObjectName("EvalPanelCard")
    c_lay = QVBoxLayout(card)
    c_lay.setContentsMargins(12, 8, 12, 8)
    c_lay.addWidget(table)
    banner = QFrame(host)
    banner.setObjectName("EvalInsightBanner")
    b_lay = QHBoxLayout(banner)
    b_lay.setContentsMargins(14, 12, 14, 12)
    insight = QLabel("", banner)
    insight.setWordWrap(True)
    insight.setTextFormat(Qt.TextFormat.RichText)
    insight.setStyleSheet("background: transparent; font-size: 12px;")
    b_lay.addWidget(insight)
    root.addWidget(card, 1)
    root.addWidget(banner)
    table._insight_banner = banner
    return host, insight


def build_backtest_host(mode: ThemeMode) -> tuple[QWidget, QTableWidget, PlotCard]:
    """Return stacked Backtest view switching cleanly between empty CTA and results."""
    stack = QStackedWidget()
    empty_card, go_btn, icon_box = _build_backtest_empty(mode)
    stack.addWidget(empty_card)
    data_page = QWidget()
    d_lay = QVBoxLayout(data_page)
    d_lay.setContentsMargins(0, 0, 0, 0)
    d_lay.setSpacing(12)
    table_card = QFrame(data_page)
    table_card.setObjectName("EvalPanelCard")
    tc_lay = QVBoxLayout(table_card)
    tc_lay.setContentsMargins(12, 8, 12, 8)
    table = QTableWidget(table_card)
    table.setObjectName("EvalPerClassTable")
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    tc_lay.addWidget(table)
    chart = PlotCard("Backtest error across windows", mode=mode)
    d_lay.addWidget(table_card)
    d_lay.addWidget(chart)
    stack.addWidget(data_page)
    table._backtest_stack = stack
    stack._go_train_btn = go_btn
    stack._empty_icon = icon_box
    stack._empty_sub = empty_card._empty_sub
    return stack, table, chart


def _backtest_empty_header(card: QFrame) -> QWidget:
    row = QWidget(card)
    hb = QHBoxLayout(row)
    hb.setContentsMargins(0, 0, 0, 8)
    hb.setSpacing(12)
    cols = [("WINDOW", 2), ("TRAIN ROWS", 1), ("CUTOFF", 2), ("MAE", 1), ("RMSE", 1), ("SMAPE", 1), ("MASE (NAIVE)", 2), ("MASE (SEASONAL)", 2)]
    for i, (txt, st) in enumerate(cols):
        lbl = QLabel(txt, row)
        lbl.setObjectName("EvalEyebrow")
        lbl.setAlignment((Qt.AlignmentFlag.AlignRight if i >= 3 else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        hb.addWidget(lbl, st)
    return row


def _build_backtest_empty(mode: ThemeMode) -> tuple[QFrame, QPushButton, BacktestTrendIcon]:
    card = QFrame()
    card.setObjectName("EvalPanelCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 12, 16, 28)
    lay.addWidget(_backtest_empty_header(card))
    lay.addStretch(1)
    box = QFrame(card)
    box.setObjectName("EvalBacktestIconBox")
    box.setFixedSize(56, 56)
    b_lay = QVBoxLayout(box)
    b_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon = BacktestTrendIcon(mode, box)
    b_lay.addWidget(icon)
    lay.addWidget(box, 0, Qt.AlignmentFlag.AlignHCenter)
    lay.addSpacing(10)
    title = QLabel("No backtest for this run", card)
    title.setAlignment(Qt.AlignmentFlag.AlignCenter)
    title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
    sub = QLabel("Backtests check a forecasting model on rolling windows. Train a model with the Time series task to see results here.", card)
    sub.setWordWrap(True)
    sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
    sub.setFixedWidth(430)
    sub.setMinimumHeight(40)
    sub.setStyleSheet(f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;")
    card._empty_sub = sub
    btn = QPushButton("Go to Train", card)
    btn.setObjectName("PrimaryButton")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    constrain_primary_button(btn)
    lay.addSpacing(4)
    for w in (title, sub, btn):
        lay.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(6)
    lay.addStretch(1)
    return card, btn, icon


def fill_backtest_tab(table: QTableWidget, chart: PlotCard, backtest_data: dict | None) -> None:
    """Populate backtest table/chart or show the empty rolling-window CTA card."""
    stack = getattr(table, "_backtest_stack", None)
    if not backtest_data or not backtest_data.get("windows"):
        table.setRowCount(0)
        chart.bind("empty", {"message": "No rolling backtest windows for this run."})
        if stack is not None:
            stack.setCurrentIndex(0)
        return
    if stack is not None:
        stack.setCurrentIndex(1)
    windows = list(backtest_data["windows"])
    headers = ["WINDOW", "TRAIN ROWS", "CUTOFF", "MAE", "RMSE", "SMAPE", "MASE (NAIVE)", "MASE (SEASONAL)"]
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(windows))
    for i, w in enumerate(windows):
        cells = [
            f"#{w.get('window', i + 1)}",
            f"{int(w.get('train_size', w.get('train_rows', 0))):,}",
            str(w.get("cutoff", "—")),
            f"{float(w.get('mae', 0.0)):.4f}",
            f"{float(w.get('rmse', 0.0)):.4f}",
            f"{float(w.get('smape', 0.0)):.4f}",
            f"{float(w.get('mase_naive', w.get('mase', 0.0))):.4f}",
            f"{float(w.get('mase_seasonal', w.get('mase', 0.0))):.4f}",
        ]
        for j, txt in enumerate(cells):
            table.setItem(i, j, QTableWidgetItem(txt))
    configure_table_header(table.horizontalHeader(), contents_cols=(0, 1, 2, 3, 4, 5, 6), stretch_cols=(7,))
    chart.bind("backtest", backtest_data)


def run_evaluate_ai_explain(page, provider=None) -> str:
    """Explain the currently selected run and sync both hidden test label & AiExplanationBanner."""
    from ml_studio.core.ai.explainer import OllamaProvider, PromptBuilder

    run = page.selected_run()
    if run is None:
        return ""
    verdict_dict = {"level": run.verdict.level, "reasons": list(run.verdict.reasons)} if hasattr(run.verdict, "level") else (run.verdict if isinstance(run.verdict, dict) else {})
    imp_data = (run.eval_artifacts or {}).get("importance") or {}
    feats = list(zip(imp_data.get("features") or [], imp_data.get("importances") or []))
    prompt = PromptBuilder.build_evaluation_prompt(
        task=str(run.task).upper(),
        metrics=run.metrics or {},
        verdict=verdict_dict,
        feature_importance=feats[:10] or None,
    )
    prov = provider or _resolve_eval_provider(page) or OllamaProvider()
    text = ExplainerWorker(prov, prompt).do_work()
    page._ai_explain_label.setText(text)
    page._ai_explain_label.setVisible(True)
    banner = getattr(page, "_ai_banner", None)
    if banner is not None:
        if "unavailable" in text.lower() or "error" in text.lower() or "offline" in text.lower():
            banner.show_error(text)
        else:
            banner.show_success(text)
    return text


def _resolve_eval_provider(page):
    win = page.window()
    pages = getattr(win, "_pages", None) or {}
    settings = pages.get("settings")
    if settings is not None and hasattr(settings, "ai_provider"):
        return settings.ai_provider()
    return None


def fill_per_class_table(
    table: QTableWidget,
    per_class: dict | None,
    confusion_matrix: dict | None = None,
    insight_label: QLabel | None = None,
    mode: ThemeMode = ThemeMode.DARK,
) -> None:
    """Populate Per-class breakdown + Macro average row + struggle insight banner."""
    banner = getattr(table, "_insight_banner", None)
    if not per_class:
        table.setRowCount(0)
        if banner is not None:
            banner.setVisible(False)
        return
    mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    mono.setPointSize(9)
    rows = list(per_class.items())
    table.setRowCount(len(rows) + 1)
    for i, (cls, stats) in enumerate(rows):
        _set_per_class_row(table, i, cls, stats, mono)
    _set_macro_row(table, len(rows), rows, mono)
    if insight_label is not None and banner is not None:
        msg = _struggle_summary(rows, confusion_matrix, mode)
        insight_label.setText(msg)
        banner.setVisible(bool(msg))


def _set_per_class_row(table: QTableWidget, row: int, cls: object, stats: dict, mono: QFont) -> None:
    name = f"Class {cls}" if str(cls).isdigit() else str(cls)
    c0 = QTableWidgetItem(name)
    f_b = QFont(c0.font())
    f_b.setWeight(QFont.Weight.DemiBold)
    c0.setFont(f_b)
    f1_val = stats.get("f1", stats.get("f1-score", 0.0))
    vals = [
        f"{stats.get('precision', 0.0):.4f}",
        f"{stats.get('recall', 0.0):.4f}",
        f"{float(f1_val):.4f}",
        f"{int(stats.get('support', 0)):,}",
    ]
    table.setItem(row, 0, c0)
    for j, txt in enumerate(vals, start=1):
        it = QTableWidgetItem(txt)
        it.setFont(mono)
        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        table.setItem(row, j, it)
    table.setRowHeight(row, 38)


def _set_macro_row(table: QTableWidget, row: int, rows: list, mono: QFont) -> None:
    n = max(len(rows), 1)
    mp = sum(float(s.get("precision", 0.0)) for _, s in rows) / n
    mr = sum(float(s.get("recall", 0.0)) for _, s in rows) / n
    mf = sum(float(s.get("f1", s.get("f1-score", 0.0))) for _, s in rows) / n
    sup = sum(int(s.get("support", 0)) for _, s in rows)
    c0 = QTableWidgetItem("Macro average")
    f_b = QFont(c0.font())
    f_b.setWeight(QFont.Weight.Bold)
    c0.setFont(f_b)
    table.setItem(row, 0, c0)
    for j, txt in enumerate([f"{mp:.4f}", f"{mr:.4f}", f"{mf:.4f}", f"{sup:,}"], start=1):
        it = QTableWidgetItem(txt)
        it.setFont(mono)
        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if j == 3:
            it.setData(Qt.ItemDataRole.UserRole, "macro")
        table.setItem(row, j, it)
    table.setRowHeight(row, 40)


def _struggle_summary(rows: list, cm_data: dict | None, mode: ThemeMode) -> str:
    if not rows:
        return ""
    weak_cls, weak_stats = min(rows, key=lambda kv: float(kv[1].get("recall", 1.0)))
    lbl_w = f"class {weak_cls}" if str(weak_cls).isdigit() else str(weak_cls)
    pri = color_token(mode, "primary")
    txt_c = color_token(mode, "text_muted")
    parts = [f"{lbl_w} has the lowest recall ({float(weak_stats.get('recall', 0.0)):.4f})."]
    if cm_data and cm_data.get("matrix"):
        mat = cm_data["matrix"]
        lbls = [str(x) for x in (cm_data.get("labels") or range(len(mat)))]
        best = max(((int(mat[r][c]), lbls[r], lbls[c]) for r in range(len(mat)) for c in range(len(mat)) if r != c), default=(0, "", ""))
        if best[0] > 0:
            cnt, ar, pc = best
            w, rw = ("One", "row was") if cnt == 1 else (str(cnt), "rows were")
            p_val = {str(k): v for k, v in rows}.get(pc, {}).get("precision")
            tail = f", which also lowers class {pc} precision to {p_val:.4f}." if p_val is not None and p_val < 0.999 else "."
            parts.append(f"{w} class {ar} {rw} predicted as class {pc}{tail}")
    return f"<b style='color:{pri};'>Where it struggles:</b> <span style='color:{txt_c};'>{' '.join(parts)}</span>"


def render_charts(layout: QVBoxLayout, artifacts: dict | None, task: str, mode: ThemeMode) -> list:
    """Rebuild Evaluate Charts tab cleanly with custom vector cards."""
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            w = item.widget()
            w.hide()
            w.setParent(None)
            w.deleteLater()
    if not artifacts:
        return []
    cards: list = []
    if task == "classification":
        cards = _render_classification_charts(layout, artifacts, mode)
    elif task in ("regression", "time_series"):
        cards = _render_regression_charts(layout, artifacts, mode)
    else:
        for c in charts_for_artifacts(artifacts, task, mode):
            layout.addWidget(c)
            cards.append(c)
    layout.addStretch()
    return cards


def _render_classification_charts(layout: QVBoxLayout, artifacts: dict, mode: ThemeMode) -> list:
    cards: list = []
    top = QWidget()
    row = QHBoxLayout(top)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(14)
    if "confusion_matrix" in artifacts:
        cm = ConfusionMatrixCard(artifacts["confusion_matrix"], mode=mode)
        row.addWidget(cm, 1)
        cards.append(cm)
    if "importance" in artifacts:
        imp = FeatureImportanceCard(artifacts["importance"], mode=mode)
        row.addWidget(imp, 1)
        cards.append(imp)
    layout.addWidget(top)
    if "roc" in artifacts:
        roc = PlotCard("ROC curve", mode=mode)
        roc.bind("roc", artifacts["roc"])
        layout.addWidget(roc)
        cards.append(roc)
    return cards


def _render_regression_charts(layout: QVBoxLayout, artifacts: dict, mode: ThemeMode) -> list:
    cards: list = []
    top = QWidget()
    row = QHBoxLayout(top)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(14)
    pva = artifacts.get("pred_vs_actual") or {}
    res = artifacts.get("residuals") or {}
    if pva:
        sc = EvalScatterCard("PREDICTED VS ACTUAL", "Actual · dashed line = perfect prediction", pva.get("actual", []), pva.get("predicted", []), True, mode)
        row.addWidget(sc, 1)
        cards.append(sc)
    if res:
        xs = pva.get("predicted", []) if len(pva.get("predicted", [])) == len(res.get("residuals", [])) else res.get("index", [])
        rc = EvalScatterCard("RESIDUALS VS PREDICTED", "Predicted · points should scatter evenly around zero", xs, res.get("residuals", []), False, mode)
        row.addWidget(rc, 1)
        cards.append(rc)
    if row.count():
        layout.addWidget(top)
    if "importance" in artifacts:
        imp = FeatureImportanceCard(artifacts["importance"], mode=mode)
        layout.addWidget(imp)
        cards.append(imp)
    return cards
