"""Forecast tab builder and handlers for PredictPage (TS3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.gui.charts.plots import PlotCard
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.widgets.card import Card
from ml_studio.gui.workers.forecast_worker import ForecastWorker


def build_forecast_tab(page) -> QWidget:
    box = QWidget()
    layout = QVBoxLayout(box)
    card = Card("Time-series forecast")
    hint = QLabel(
        "Pick a forecast horizon and optionally upload a fresh history CSV "
        "(leave empty to use the training history tail)."
    )
    hint.setObjectName("TextMuted")
    hint.setWordWrap(True)
    card.add_widget(hint)
    card.add_layout(_build_forecast_controls(page))
    page._forecast_status = QLabel("")
    page._forecast_status.setWordWrap(True)
    card.add_widget(page._forecast_status)
    page._forecast_chart = PlotCard("Forecast with prediction interval", page._mode)
    card.add_widget(page._forecast_chart, stretch=1)
    page._forecast_table = QTableWidget()
    page._forecast_table.setColumnCount(4)
    page._forecast_table.setHorizontalHeaderLabels(
        ["Timestamp", "Forecast (yhat)", "Lower (10%)", "Upper (90%)"]
    )
    configure_table_header(
        page._forecast_table.horizontalHeader(), contents_cols=(1, 2, 3), stretch_cols=(0,)
    )
    card.add_widget(page._forecast_table, stretch=1)
    layout.addWidget(card, 1)
    return box


def _build_forecast_controls(page) -> QHBoxLayout:
    controls = QHBoxLayout()
    controls.addWidget(QLabel("Horizon:"))
    page._forecast_horizon = QSpinBox()
    page._forecast_horizon.setRange(1, 365)
    page._forecast_horizon.setValue(14)
    controls.addWidget(page._forecast_horizon)
    page._forecast_history_path = QLineEdit()
    page._forecast_history_path.setPlaceholderText(
        "Optional: fresh history CSV (default: training tail)…"
    )
    controls.addWidget(page._forecast_history_path, 1)
    browse = QPushButton("Upload history CSV")
    browse.setObjectName("GhostButton")
    browse.clicked.connect(lambda: pick_forecast_history(page))
    controls.addWidget(browse)
    page._forecast_run_btn = QPushButton("Run forecast")
    page._forecast_run_btn.setObjectName("PrimaryButton")
    constrain_primary_button(page._forecast_run_btn)
    page._forecast_run_btn.clicked.connect(page.run_forecast)
    controls.addWidget(page._forecast_run_btn)
    page._forecast_export_btn = QPushButton("Export CSV")
    page._forecast_export_btn.setObjectName("GhostButton")
    page._forecast_export_btn.setEnabled(False)
    page._forecast_export_btn.clicked.connect(page.export_forecast_csv)
    controls.addWidget(page._forecast_export_btn)
    return controls


def pick_forecast_history(page) -> None:
    path, _ = QFileDialog.getOpenFileName(
        page, "History CSV", str(Path.home()), "CSV (*.csv)"
    )
    if path:
        page._forecast_history_path.setText(path)


def run_forecast_now(page, history_df: pd.DataFrame | None = None) -> pd.DataFrame | None:
    target = getattr(page, "_forecaster", None) or getattr(page, "_predictor", None)
    if target is None:
        page._forecast_status.setText("Bind a time-series model or forecaster first.")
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
        return None
    apply_forecast_payload(page, payload)
    return payload["forecast_df"]


def apply_forecast_payload(page, payload: dict) -> None:
    df: pd.DataFrame = payload["forecast_df"]
    page._last_forecast_df = df
    page._forecast_export_btn.setEnabled(len(df) > 0)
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


def export_forecast(page, out_path: str | Path | None = None) -> Path | None:
    df = getattr(page, "_last_forecast_df", None)
    if df is None or not len(df):
        return None
    if out_path is None:
        chosen, _ = QFileDialog.getSaveFileName(
            page, "Export forecast CSV", str(Path.home() / "forecast.csv"), "CSV (*.csv)"
        )
        if not chosen:
            return None
        out_path = chosen
    dest = Path(out_path)
    df[["ts", "yhat", "lo", "hi"]].to_csv(dest, index=False)
    page._forecast_status.setText(f"Exported {len(df)} forecast rows to {dest.name}.")
    return dest
