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
