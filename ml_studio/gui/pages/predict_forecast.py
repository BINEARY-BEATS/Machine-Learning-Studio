"""Forecast tab builder and handlers for PredictPage (TS3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import color_token
from ml_studio.gui.charts.plots import PlotCard
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.pages.predict_widgets import InlineAlertBanner
from ml_studio.gui.workers.forecast_worker import ForecastWorker


def build_forecast_tab(page) -> QWidget:
    """Build Forecast tab matching dark card, warning banner, controls, empty chart box & table."""
    root = QWidget()
    outer = QVBoxLayout(root)
    outer.setContentsMargins(0, 0, 0, 0)
    card = QFrame(root)
    card.setObjectName("PredCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(12)

    page._forecast_warn = InlineAlertBanner(mode=page._mode, parent=card)
    title = QLabel("Time-series forecast", card)
    title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
    hint = QLabel(
        "Pick a forecast horizon and optionally upload a fresh history CSV. Leave it empty to use the end of the training history.",
        card,
    )
    hint.setWordWrap(True)
    hint.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._forecast_hint_lbl = hint

    lay.addWidget(page._forecast_warn)
    lay.addWidget(title)
    lay.addWidget(hint)
    lay.addLayout(_build_forecast_controls(page, card))
    lay.addWidget(_build_forecast_chart_zone(page, card), 2)
    lay.addWidget(_build_forecast_table(page, card), 1)
    page._forecast_status = QLabel("", card)
    page._forecast_status.setWordWrap(True)
    page._forecast_status.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._forecast_status.hide()
    lay.addWidget(page._forecast_status)
    outer.addWidget(card, 1)
    return root


def _labeled_field(title: str, widget: QWidget, parent: QWidget) -> QVBoxLayout:
    box = QVBoxLayout()
    box.setSpacing(4)
    lbl = QLabel(title, parent)
    lbl.setObjectName("TextMuted")
    lbl.setStyleSheet("font-size: 11px; background: transparent;")
    box.addWidget(lbl)
    box.addWidget(widget)
    return box


def _build_forecast_controls(page, parent: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(10)
    page._forecast_horizon = QSpinBox(parent)
    page._forecast_horizon.setRange(1, 365)
    page._forecast_horizon.setValue(14)
    page._forecast_horizon.setMinimumWidth(110)
    page._forecast_history_path = QLineEdit(parent)
    page._forecast_history_path.setPlaceholderText("Default: training history tail")

    browse = QPushButton("Upload history CSV", parent)
    browse.setObjectName("GhostButton")
    browse.setCursor(Qt.CursorShape.PointingHandCursor)
    browse.clicked.connect(lambda: pick_forecast_history(page))
    page._forecast_run_btn = QPushButton("Run forecast", parent)
    page._forecast_run_btn.setObjectName("PrimaryButton")
    page._forecast_run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    constrain_primary_button(page._forecast_run_btn)
    page._forecast_run_btn.clicked.connect(page.run_forecast)
    page._forecast_export_btn = QPushButton("Export CSV", parent)
    page._forecast_export_btn.setObjectName("GhostButton")
    page._forecast_export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    page._forecast_export_btn.setEnabled(False)
    page._forecast_export_btn.clicked.connect(page.export_forecast_csv)

    row.addLayout(_labeled_field("Horizon (steps)", page._forecast_horizon, parent))
    row.addLayout(_labeled_field("History file (optional)", page._forecast_history_path, parent), 1)
    for btn in (browse, page._forecast_run_btn, page._forecast_export_btn):
        row.addWidget(btn, 0, Qt.AlignmentFlag.AlignBottom)
    return row


def _build_forecast_chart_zone(page, parent: QWidget) -> QStackedWidget:
    stack = QStackedWidget(parent)
    stack.setMinimumHeight(180)
    empty = QFrame(stack)
    empty.setObjectName("PredEmptyChartBox")
    el = QVBoxLayout(empty)
    el.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl = QLabel("No forecast yet. The chart with the 10% to 90% band appears here.", empty)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._forecast_empty_lbl = lbl
    el.addWidget(lbl)
    page._forecast_chart = PlotCard("Forecast with prediction interval", page._mode)
    stack.addWidget(empty)
    stack.addWidget(page._forecast_chart)
    stack.setCurrentIndex(0)
    page._forecast_chart_stack = stack
    return stack


def _build_forecast_table(page, parent: QWidget) -> QTableWidget:
    table = QTableWidget(parent)
    table.setObjectName("PredTable")
    table.setColumnCount(4)
    table.setHorizontalHeaderLabels(["TIMESTAMP", "FORECAST (YHAT)", "LOWER (10%)", "UPPER (90%)"])
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    configure_table_header(table.horizontalHeader(), contents_cols=(1, 2, 3), stretch_cols=(0,))
    page._forecast_table = table
    return table


def sync_forecast_warning(page) -> None:
    """Show amber non-time-series notice unless active model/forecaster is Time series."""
    if not hasattr(page, "_forecast_warn"):
        return
    if getattr(page, "_forecaster", None) is not None:
        page._forecast_warn.hide()
        return
    task_txt = str(getattr(getattr(page, "_task", None), "value", getattr(page, "_task", "")) or "").lower()
    if not page._predictor or task_txt == "time_series":
        page._forecast_warn.hide()
        return
    mname = getattr(page, "_model_display_label", "") or "the current model"
    tname = task_txt.replace("_", " ") or "tabular"
    page._forecast_warn.show_message(
        f"Forecasting needs a model trained with the Time series task. The loaded model, {mname}, was trained for {tname}.",
        variant="warning",
    )


def pick_forecast_history(page) -> None:
    path, _ = QFileDialog.getOpenFileName(page, "History CSV", str(Path.home()), "CSV (*.csv)")
    if path:
        page._forecast_history_path.setText(path)


def run_forecast_now(page, history_df: pd.DataFrame | None = None) -> pd.DataFrame | None:
    target = getattr(page, "_forecaster", None) or getattr(page, "_predictor", None)
    if target is None:
        page._forecast_status.setText("Bind a time-series model or forecaster first.")
        page._forecast_status.show()
        return None
    path_txt = page._forecast_history_path.text().strip()
    worker = ForecastWorker(
        target,
        horizon=int(page._forecast_horizon.value()),
        history_df=history_df,
        history_path=path_txt if path_txt else None,
    )
    try:
        payload = worker.do_work()
    except Exception as exc:
        page._forecast_status.setText(f"Forecast error: {exc}")
        page._forecast_status.show()
        return None
    apply_forecast_payload(page, payload)
    return payload["forecast_df"]


def apply_forecast_payload(page, payload: dict) -> None:
    df: pd.DataFrame = payload["forecast_df"]
    page._last_forecast_df = df
    page._forecast_export_btn.setEnabled(len(df) > 0)
    page._forecast_chart_stack.setCurrentIndex(1)
    page._forecast_table.setRowCount(len(df))
    for i, row in df.reset_index(drop=True).iterrows():
        page._forecast_table.setItem(i, 0, QTableWidgetItem(str(row["ts"])))
        page._forecast_table.setItem(i, 1, QTableWidgetItem(f"{float(row['yhat']):.4f}"))
        page._forecast_table.setItem(i, 2, QTableWidgetItem(f"{float(row['lo']):.4f}"))
        page._forecast_table.setItem(i, 3, QTableWidgetItem(f"{float(row['hi']):.4f}"))
    page._forecast_chart.bind(
        "forecast",
        {
            "history_y": payload.get("history_y") or [],
            "yhat": df["yhat"].to_numpy(dtype=float).tolist(),
            "lo": df["lo"].to_numpy(dtype=float).tolist(),
            "hi": df["hi"].to_numpy(dtype=float).tolist(),
        },
    )
    page._forecast_status.setText(f"Forecast ready — {len(df)} step(s).")
    page._forecast_status.show()


def export_forecast(page, out_path: str | Path | None = None) -> Path | None:
    df = getattr(page, "_last_forecast_df", None)
    if df is None or not len(df):
        return None
    if out_path is None:
        chosen, _ = QFileDialog.getSaveFileName(page, "Export forecast CSV", str(Path.home() / "forecast.csv"), "CSV (*.csv)")
        if not chosen:
            return None
        out_path = chosen
    dest = Path(out_path)
    df[["ts", "yhat", "lo", "hi"]].to_csv(dest, index=False)
    page._forecast_status.setText(f"Exported {len(df)} forecast rows to {dest.name}.")
    page._forecast_status.show()
    return dest
