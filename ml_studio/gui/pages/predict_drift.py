"""Drift tab UI builder and handlers for PredictPage (D2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import color_token
from ml_studio.core.monitoring.drift import DriftReport
from ml_studio.core.reporting.drift_report import build_drift_pdf, export_drift_csv
from ml_studio.gui.charts.plots import PlotCard
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.pages.predict_widgets import InlineAlertBanner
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
    """Build Drift monitoring tab with header, file controls, error alert, table & PSI legend."""
    root = QWidget()
    outer = QVBoxLayout(root)
    outer.setContentsMargins(0, 0, 0, 0)
    card = QFrame(root)
    card.setObjectName("PredCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(12)

    lay.addLayout(_build_drift_header(page, card))
    lay.addLayout(_build_drift_controls(page, card))
    page._drift_error_banner = InlineAlertBanner(mode=page._mode, parent=card)
    lay.addWidget(page._drift_error_banner)
    page._drift_retrain_card = _build_retrain_card(page)
    lay.addWidget(page._drift_retrain_card)
    lay.addWidget(_build_drift_table_box(page, card), 1)
    page._drift_charts_host = _build_drift_charts(page, card)
    page._drift_charts_host.hide()
    lay.addWidget(page._drift_charts_host)
    lay.addLayout(_build_drift_footer(page, card))
    outer.addWidget(card, 1)
    return root


def _build_drift_header(page, parent: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    left = QVBoxLayout()
    left.setSpacing(2)
    title = QLabel("Drift monitoring", parent)
    title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
    hint = QLabel(
        "Compare a batch file (CSV or Parquet) with the training data. Drift is measured with PSI and a KS or Chi² p-value for each feature.",
        parent,
    )
    hint.setWordWrap(True)
    hint.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._drift_hint_lbl = hint
    left.addWidget(title)
    left.addWidget(hint)
    page._drift_overall_chip = TagChip("NO RUN", "default")
    row.addLayout(left, 1)
    row.addWidget(page._drift_overall_chip, 0, Qt.AlignmentFlag.AlignTop)
    return row


def _build_drift_controls(page, parent: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(8)
    page._drift_path = QLineEdit(parent)
    page._drift_path.setPlaceholderText("Path to a batch file (CSV / Parquet)...")
    page._drift_path.textChanged.connect(lambda _t: _clear_drift_error(page))
    pick = QPushButton("Browse", parent)
    pick.setObjectName("GhostButton")
    pick.setCursor(Qt.CursorShape.PointingHandCursor)
    pick.clicked.connect(page._pick_drift_file)
    run = QPushButton("Compute drift", parent)
    run.setObjectName("PrimaryButton")
    run.setCursor(Qt.CursorShape.PointingHandCursor)
    constrain_primary_button(run)
    run.clicked.connect(page._run_drift)
    page._drift_export_btn = QPushButton("Export drift report", parent)
    page._drift_export_btn.setObjectName("GhostButton")
    page._drift_export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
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
        "Significant feature drift (overall = ALERT) detected compared to training data. Model accuracy may degrade on this distribution."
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


def _build_drift_table_box(page, parent: QWidget) -> QFrame:
    box = QFrame(parent)
    box.setObjectName("PredSubCard")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(6, 4, 6, 8)
    lay.setSpacing(6)
    table = QTableWidget(box)
    table.setObjectName("PredTable")
    table.setColumnCount(4)
    table.setHorizontalHeaderLabels(["FEATURE", "PSI", "KS / CHI² P-VALUE", "STATUS"])
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    configure_table_header(table.horizontalHeader(), contents_cols=(1, 2, 3), stretch_cols=(0,))
    table.horizontalHeader().setMinimumSectionSize(110)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.cellClicked.connect(lambda r, _c: on_drift_row_clicked(page, r))
    page._drift_table = table
    page._drift_empty_lbl = QLabel("Results appear here after you compute drift.", box)
    page._drift_empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._drift_empty_lbl.setMinimumHeight(80)
    page._drift_empty_lbl.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    lay.addWidget(table, 1)
    lay.addWidget(page._drift_empty_lbl)
    return box


def _build_drift_charts(page, parent: QWidget) -> QWidget:
    host = QWidget(parent)
    charts = QHBoxLayout(host)
    charts.setContentsMargins(0, 0, 0, 0)
    charts.setSpacing(12)
    page._drift_psi_chart = PlotCard("PSI per feature", page._mode)
    page._drift_hist_chart = PlotCard("Training vs new histogram", page._mode)
    charts.addWidget(page._drift_psi_chart, 1)
    charts.addWidget(page._drift_hist_chart, 1)
    return host


def _build_drift_footer(page, parent: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(14)
    legend = [
        ("Stable (PSI below 0.1)", color_token(page._mode, "primary")),
        ("Moderate (0.1 to 0.25)", color_token(page._mode, "warning")),
        ("Significant (above 0.25)", color_token(page._mode, "danger")),
    ]
    page._drift_legend_lbls = []
    for txt, dot_col in legend:
        lbl = QLabel(f"<span style='color:{dot_col};'>●</span> <span style='color:{color_token(page._mode, 'text_muted')};'>{txt}</span>", parent)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setStyleSheet("font-size: 11px; background: transparent;")
        page._drift_legend_lbls.append((lbl, txt, dot_col))
        row.addWidget(lbl)
    row.addStretch(1)
    page._drift_status = QLabel("", parent)
    page._drift_status.setObjectName("MonoMetric")
    page._drift_status.setStyleSheet("font-size: 11px; background: transparent;")
    row.addWidget(page._drift_status)
    return row


def _clear_drift_error(page) -> None:
    if hasattr(page, "_drift_error_banner"):
        page._drift_error_banner.hide()
    page._drift_status.setVisible(bool(page._drift_status.text()))
    page._drift_path.setProperty("error", False)
    page._drift_path.style().unpolish(page._drift_path)
    page._drift_path.style().polish(page._drift_path)


def _show_drift_error(page, headline: str, details: str = "") -> None:
    page._drift_status.setText(headline)
    page._drift_status.setVisible(False)
    page._drift_path.setProperty("error", True)
    page._drift_path.style().unpolish(page._drift_path)
    page._drift_path.style().polish(page._drift_path)
    if hasattr(page, "_drift_error_banner"):
        page._drift_error_banner.show_message(headline, details=details or headline, variant="error")


def pick_drift_file(page) -> None:
    path, _ = QFileDialog.getOpenFileName(page, "Drift batch file", str(Path.home()), "Data (*.csv *.parquet)")
    if path:
        page._drift_path.setText(path)
        _clear_drift_error(page)


def run_drift(page, batch_df: pd.DataFrame | None = None) -> DriftReport | None:
    _clear_drift_error(page)
    ref = _resolve_reference(page)
    if ref is None:
        _show_drift_error(page, "Drift check failed: no training reference data available. Load a model with reference stats or import the training dataset first.")
        return None
    path_txt = page._drift_path.text().strip()
    if batch_df is None and not path_txt:
        _show_drift_error(page, "Drift check failed: the batch file could not be read as a table. Choose a CSV or Parquet file first.")
        return None
    pipe = getattr(page._predictor, "pipeline", None) if page._predictor else None
    worker = DriftWorker(ref, batch_path=path_txt if batch_df is None else None, batch_df=batch_df, pipeline=pipe)
    try:
        report = worker.do_work()
    except Exception as exc:
        _show_drift_error(page, "Drift check failed: the batch file could not be read as a table. Choose a CSV or Parquet file first.", details=str(exc))
        return None
    apply_drift_report(page, report)
    return report


def _resolve_reference(page) -> dict[str, Any] | pd.DataFrame | None:
    pipe = getattr(page._predictor, "pipeline", None) if page._predictor else None
    ref_stats = getattr(pipe, "reference_stats", None) if pipe is not None else None
    if ref_stats and ref_stats.get("features"):
        return ref_stats
    controller = page._resolve_controller() if hasattr(page, "_resolve_controller") else getattr(page.window(), "controller", None)
    dataset = getattr(controller, "current_dataset", None) if controller else None
    if dataset is not None:
        cols = list(getattr(pipe, "input_feature_columns", None) or page._features or dataset.dataframe.columns)
        valid = [c for c in cols if c in dataset.dataframe.columns]
        return dataset.dataframe[valid] if valid else dataset.dataframe
    return None


def apply_drift_report(page, report: DriftReport) -> None:
    page._last_drift_report = report
    page._drift_export_btn.setEnabled(True)
    _clear_drift_error(page)
    if hasattr(page, "_drift_empty_lbl"):
        page._drift_empty_lbl.setVisible(not bool(report.per_feature))
    if hasattr(page, "_drift_charts_host"):
        page._drift_charts_host.setVisible(bool(report.per_feature))
    variant = _STATUS_VARIANT.get(report.overall, "default")
    page._drift_overall_chip.setText(report.overall.upper())
    page._drift_overall_chip.set_variant(variant)
    page._drift_retrain_card.setVisible(report.overall == "alert")
    feats = report.per_feature
    page._drift_table.setRowCount(len(feats))
    for i, f in enumerate(feats):
        page._drift_table.setItem(i, 0, QTableWidgetItem(f.name))
        page._drift_table.setItem(i, 1, QTableWidgetItem("—" if f.psi is None else f"{f.psi:.4f}"))
        pval = f.ks_pvalue if f.kind == "numeric" else f.chi2_pvalue
        page._drift_table.setItem(i, 2, QTableWidgetItem("—" if pval is None else f"{pval:.4g}"))
        page._drift_table.setCellWidget(i, 3, TagChip(f.status.upper(), _STATUS_VARIANT.get(f.status, "default")))
    page._drift_psi_chart.bind("drift_psi", {"features": [f.name for f in feats], "psis": [f.psi or 0.0 for f in feats]})
    if feats:
        page._drift_table.selectRow(0)
        on_drift_row_clicked(page, 0)
    issues_note = f"  ·  Issues: {'; '.join(report.schema_issues[:3])}" if report.schema_issues else ""
    page._drift_status.setText(f"Overall: {report.overall.upper()}  ·  {len(feats)} features  ·  {report.n_rows:,} rows{issues_note}")
    page._drift_status.setVisible(True)


def on_drift_row_clicked(page, row: int) -> None:
    rep: DriftReport | None = getattr(page, "_last_drift_report", None)
    if rep is None or not (0 <= row < len(rep.per_feature)):
        return
    f = rep.per_feature[row]
    page._drift_hist_chart.bind(
        "drift_hist",
        {"name": f.name, "bins": list(f.ref_hist.get("bins") or []), "ref_weights": list(f.ref_hist.get("weights") or []), "new_weights": list(f.new_hist.get("weights") or [])},
    )


def export_drift_report(page, csv_path: str | Path | None = None, pdf_path: str | Path | None = None):
    rep: DriftReport | None = getattr(page, "_last_drift_report", None)
    if rep is None:
        return None
    if csv_path is None:
        chosen, _ = QFileDialog.getSaveFileName(page, "Export drift report (CSV + PDF)", str(Path.home() / "drift_report.csv"), "CSV (*.csv)")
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
