"""Drift tab UI builder and handlers for PredictPage (D2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.core.monitoring.drift import DriftReport
from ml_studio.core.reporting.drift_report import build_drift_pdf, export_drift_csv
from ml_studio.gui.charts.plots import PlotCard
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.widgets.card import Card
from ml_studio.gui.widgets.tag_chip import TagChip
from ml_studio.gui.workers.drift_worker import DriftWorker

_STATUS_VARIANT = {
    "ok": "success",
    "warn": "warning",
    "alert": "danger",
    "insufficient data": "default",
}


def build_drift_tab(page) -> QWidget:
    box = QWidget()
    layout = QVBoxLayout(box)
    card = Card("Drift monitoring")
    card.add_layout(_build_drift_header(page))
    card.add_layout(_build_drift_controls(page))
    page._drift_retrain_card = _build_retrain_card(page)
    card.add_widget(page._drift_retrain_card)
    card.add_widget(_build_drift_table(page), stretch=1)
    card.add_layout(_build_drift_charts(page))
    page._drift_status = QLabel("")
    page._drift_status.setObjectName("MonoMetric")
    page._drift_status.setWordWrap(True)
    card.add_widget(page._drift_status)
    layout.addWidget(card, 1)
    return box


def _build_drift_header(page) -> QHBoxLayout:
    row = QHBoxLayout()
    hint = QLabel(
        "Compare a batch file (CSV/Parquet) against training reference distributions "
        "(PSI, KS / Chi² p-value)."
    )
    hint.setWordWrap(True)
    row.addWidget(hint, 1)
    page._drift_overall_chip = TagChip("NO RUN", "default")
    row.addWidget(page._drift_overall_chip)
    return row


def _build_drift_controls(page) -> QHBoxLayout:
    row = QHBoxLayout()
    page._drift_path = QLineEdit()
    page._drift_path.setPlaceholderText("Path to batch file (CSV / Parquet)…")
    pick = QPushButton("Browse")
    pick.setObjectName("GhostButton")
    pick.clicked.connect(page._pick_drift_file)
    run = QPushButton("Compute drift")
    run.setObjectName("PrimaryButton")
    constrain_primary_button(run)
    run.clicked.connect(page._run_drift)
    page._drift_export_btn = QPushButton("Export drift report")
    page._drift_export_btn.setObjectName("GhostButton")
    page._drift_export_btn.setEnabled(False)
    page._drift_export_btn.clicked.connect(lambda: export_drift_report(page))
    row.addWidget(page._drift_path, 1)
    row.addWidget(pick)
    row.addWidget(run)
    row.addWidget(page._drift_export_btn)
    return row


def _build_retrain_card(page) -> Card:
    rc = Card("Consider retraining")
    msg = QLabel(
        "Significant feature drift (overall = ALERT) detected compared to training data. "
        "Model accuracy may degrade on this distribution."
    )
    msg.setWordWrap(True)
    rc.add_widget(msg)
    btn = QPushButton("Open Train with same config")
    btn.setObjectName("PrimaryButton")
    constrain_primary_button(btn)
    btn.clicked.connect(lambda: open_train_same_config(page))
    page._drift_retrain_btn = btn
    rc.add_widget(btn)
    rc.hide()
    return rc


def _build_drift_table(page) -> QTableWidget:
    table = QTableWidget()
    table.setColumnCount(4)
    table.setHorizontalHeaderLabels(["Feature", "PSI", "KS / Chi² p-value", "Status"])
    configure_table_header(
        table.horizontalHeader(), contents_cols=(1, 2, 3), stretch_cols=(0,)
    )
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.cellClicked.connect(lambda r, _c: on_drift_row_clicked(page, r))
    page._drift_table = table
    return table


def _build_drift_charts(page) -> QHBoxLayout:
    charts = QHBoxLayout()
    page._drift_psi_chart = PlotCard("PSI per feature", page._mode)
    page._drift_hist_chart = PlotCard("Training vs new histogram", page._mode)
    charts.addWidget(page._drift_psi_chart, 1)
    charts.addWidget(page._drift_hist_chart, 1)
    return charts


def pick_drift_file(page) -> None:
    path, _ = QFileDialog.getOpenFileName(
        page, "Drift batch file", str(Path.home()), "Data (*.csv *.parquet)"
    )
    if path:
        page._drift_path.setText(path)


def run_drift(page, batch_df: pd.DataFrame | None = None) -> DriftReport | None:
    ref = _resolve_reference(page)
    if ref is None:
        page._drift_status.setText("Bind a model with reference_stats or load the training dataset first.")
        return None
    path_txt = page._drift_path.text().strip()
    if batch_df is None and not path_txt:
        page._drift_status.setText("Choose a batch CSV/Parquet file first.")
        return None
    pipe = getattr(page._predictor, "pipeline", None) if page._predictor else None
    worker = DriftWorker(ref, batch_path=path_txt if batch_df is None else None, batch_df=batch_df, pipeline=pipe)
    try:
        report = worker.do_work()
    except Exception as exc:
        page._drift_status.setText(f"Drift failed: {exc}")
        return None
    apply_drift_report(page, report)
    return report


def _resolve_reference(page) -> dict[str, Any] | pd.DataFrame | None:
    pipe = getattr(page._predictor, "pipeline", None) if page._predictor else None
    ref_stats = getattr(pipe, "reference_stats", None) if pipe is not None else None
    if ref_stats and ref_stats.get("features"):
        return ref_stats
    win = page.window()
    controller = getattr(win, "controller", None)
    dataset = getattr(controller, "current_dataset", None) if controller else None
    if dataset is not None:
        cols = list(getattr(pipe, "input_feature_columns", None) or page._features or dataset.dataframe.columns)
        valid = [c for c in cols if c in dataset.dataframe.columns]
        return dataset.dataframe[valid] if valid else dataset.dataframe
    return None


def apply_drift_report(page, report: DriftReport) -> None:
    page._last_drift_report = report
    page._drift_export_btn.setEnabled(True)
    variant = _STATUS_VARIANT.get(report.overall, "default")
    page._drift_overall_chip.setText(report.overall.upper())
    page._drift_overall_chip.set_variant(variant)
    page._drift_retrain_card.setVisible(report.overall == "alert")

    feats = report.per_feature
    page._drift_table.setRowCount(len(feats))
    for i, f in enumerate(feats):
        page._drift_table.setItem(i, 0, QTableWidgetItem(f.name))
        psi_txt = "—" if f.psi is None else f"{f.psi:.4f}"
        page._drift_table.setItem(i, 1, QTableWidgetItem(psi_txt))
        pval = f.ks_pvalue if f.kind == "numeric" else f.chi2_pvalue
        p_txt = "—" if pval is None else f"{pval:.4g}"
        page._drift_table.setItem(i, 2, QTableWidgetItem(p_txt))
        chip = TagChip(f.status.upper(), _STATUS_VARIANT.get(f.status, "default"))
        page._drift_table.setCellWidget(i, 3, chip)

    page._drift_psi_chart.bind(
        "drift_psi",
        {"features": [f.name for f in feats], "psis": [f.psi or 0.0 for f in feats]},
    )
    if feats:
        page._drift_table.selectRow(0)
        on_drift_row_clicked(page, 0)
    issues_note = f"  ·  Issues: {'; '.join(report.schema_issues[:3])}" if report.schema_issues else ""
    page._drift_status.setText(
        f"Overall: {report.overall.upper()}  ·  {len(feats)} features  ·  {report.n_rows:,} rows{issues_note}"
    )


def on_drift_row_clicked(page, row: int) -> None:
    rep: DriftReport | None = getattr(page, "_last_drift_report", None)
    if rep is None or not (0 <= row < len(rep.per_feature)):
        return
    f = rep.per_feature[row]
    bins = list(f.ref_hist.get("bins") or [])
    page._drift_hist_chart.bind(
        "drift_hist",
        {
            "name": f.name,
            "bins": bins,
            "ref_weights": list(f.ref_hist.get("weights") or []),
            "new_weights": list(f.new_hist.get("weights") or []),
        },
    )


def export_drift_report(page, csv_path: str | Path | None = None, pdf_path: str | Path | None = None):
    rep: DriftReport | None = getattr(page, "_last_drift_report", None)
    if rep is None:
        return None
    if csv_path is None:
        chosen, _ = QFileDialog.getSaveFileName(
            page, "Export drift report (CSV + PDF)", str(Path.home() / "drift_report.csv"), "CSV (*.csv)"
        )
        if not chosen:
            return None
        csv_path = chosen
    c_dest = export_drift_csv(rep, csv_path)
    p_dest = Path(pdf_path) if pdf_path else c_dest.with_suffix(".pdf")
    try:
        build_drift_pdf(rep, p_dest)
    except Exception:
        pass
    page._drift_status.setText(f"Exported drift report: {c_dest.name} + {p_dest.name}")
    return c_dest, p_dest


def open_train_same_config(page) -> None:
    win = page.window()
    if hasattr(win, "_navigate"):
        win._navigate("train")
