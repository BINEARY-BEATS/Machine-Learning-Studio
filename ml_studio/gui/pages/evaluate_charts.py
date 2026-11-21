"""EvaluatePage charts / per-class tab helpers."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.charts.plots import PlotCard, charts_for_artifacts
from ml_studio.gui.layout_utils import configure_table_header


def build_charts_host() -> tuple[QWidget, QVBoxLayout]:
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QLabel("Train a model to see evaluation charts."))
    return host, layout


def build_per_class_table() -> QTableWidget:
    table = QTableWidget()
    table.setColumnCount(5)
    table.setHorizontalHeaderLabels(["Class", "Precision", "Recall", "F1", "Support"])
    configure_table_header(
        table.horizontalHeader(),
        contents_cols=(0, 1, 2, 3, 4),
        stretch_cols=(),
    )
    return table


def build_backtest_host(mode: ThemeMode) -> tuple[QWidget, QTableWidget, PlotCard]:
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    table = QTableWidget()
    table.setColumnCount(8)
    table.setHorizontalHeaderLabels(
        ["Window", "Train rows", "Cutoff", "MAE", "RMSE", "sMAPE", "MASE (naive)", "MASE (seasonal)"]
    )
    configure_table_header(
        table.horizontalHeader(),
        contents_cols=(0, 1, 3, 4, 5, 6, 7),
        stretch_cols=(2,),
    )
    chart = PlotCard("Walk-forward backtest (actual vs predicted)", mode)
    layout.addWidget(table, 1)
    layout.addWidget(chart, 1)
    return host, table, chart


def fill_backtest_tab(table: QTableWidget, chart: PlotCard, backtest_data: dict | None) -> None:
    windows = list((backtest_data or {}).get("windows") or [])
    table.setRowCount(len(windows))
    for i, w in enumerate(windows):
        cells = [
            f"#{w.get('window', i + 1)}",
            f"{int(w.get('train_size', 0)):,}",
            str(w.get("cutoff", "—")),
            f"{float(w.get('mae', 0.0)):.4f}",
            f"{float(w.get('rmse', 0.0)):.4f}",
            f"{float(w.get('smape', 0.0)):.4f}",
            f"{float(w.get('mase_naive', w.get('mase', 0.0))):.4f}",
            f"{float(w.get('mase_seasonal', w.get('mase', 0.0))):.4f}",
        ]
        for col, txt in enumerate(cells):
            table.setItem(i, col, QTableWidgetItem(txt))
    chart.bind("backtest", backtest_data or {})


def run_evaluate_ai_explain(page, provider=None) -> str:
    """Build aggregate-only prompt for the selected run and invoke ExplainerWorker."""
    from ml_studio.core.ai.explainer import OllamaProvider, PromptBuilder
    from ml_studio.gui.workers.explainer_worker import ExplainerWorker

    run = page.selected_run()
    if run is None:
        return ""
    prov = provider or _resolve_ai_provider(page) or OllamaProvider()
    imp = (run.eval_artifacts or {}).get("importance")
    prompt = PromptBuilder.build_evaluation_prompt(
        task=run.task,
        metrics=run.metrics,
        verdict=run.verdict or (run.metrics or {}).get("verdict"),
        feature_importance=imp,
    )
    text = ExplainerWorker(prov, prompt).do_work()
    page._ai_explain_label.setText(text)
    page._ai_explain_label.show()
    return text


def _resolve_ai_provider(page):
    win = page.window()
    pages = getattr(win, "_pages", None) or {}
    settings = pages.get("settings")
    if settings is not None and hasattr(settings, "build_ai_provider"):
        return settings.build_ai_provider()
    return None


def fill_per_class_table(table: QTableWidget, per_class: dict | None) -> None:
    if not per_class:
        table.setRowCount(0)
        return
    rows = [
        (k, v)
        for k, v in per_class.items()
        if k not in ("macro avg", "weighted avg", "accuracy") and isinstance(v, dict)
    ]
    table.setRowCount(len(rows))
    for i, (name, vals) in enumerate(rows):
        table.setItem(i, 0, QTableWidgetItem(str(name)))
        table.setItem(i, 1, QTableWidgetItem(f"{vals.get('precision', 0):.4f}"))
        table.setItem(i, 2, QTableWidgetItem(f"{vals.get('recall', 0):.4f}"))
        table.setItem(i, 3, QTableWidgetItem(f"{vals.get('f1-score', 0):.4f}"))
        table.setItem(i, 4, QTableWidgetItem(str(int(vals.get("support", 0)))))


def render_charts(
    layout: QVBoxLayout,
    artifacts: dict | None,
    task: str,
    mode: ThemeMode,
) -> list[PlotCard]:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
    cards = charts_for_artifacts(artifacts or {}, task, mode)
    if not cards:
        layout.addWidget(QLabel("No chart data for this run."))
        layout.addStretch(1)
        return []
    for card in cards:
        layout.addWidget(card)
    layout.addStretch(1)
    return cards
