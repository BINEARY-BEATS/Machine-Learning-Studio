"""Profiling KPIs, table rendering helpers, and target helpers for DataPage."""

from __future__ import annotations

import math

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QWidget

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.data_table_widgets import RangeMarkerWidget


def detect_target_column(dataset, parent_window=None) -> str | None:
    """Resolve active target column from controller session schema or dataset."""
    controller = getattr(parent_window, "controller", None)
    schema = getattr(controller, "session_schema", None)
    if schema is not None and hasattr(schema, "target"):
        t = schema.target()
        if t:
            return str(t)
    t = getattr(dataset, "target_column", None)
    return str(t) if t else None


def populate_profiling_view(
    table: QTableWidget,
    profile,
    target_col: str | None,
    mode: ThemeMode,
    kpi_labels: dict[str, QLabel],
    markers_out: list[RangeMarkerWidget],
) -> None:
    """Populate the 3 Profiling KPI cards and rich 10-column profiling table."""
    cols = list(getattr(profile, "columns", None) or [])
    _update_kpis(cols, kpi_labels, mode)
    markers_out.clear()
    table.setRowCount(len(cols))
    for i, col in enumerate(cols):
        table.setRowHeight(i, 36)
        _fill_profile_row(table, i, col, target_col, mode, markers_out)


def _update_kpis(cols: list, kpi: dict[str, QLabel], mode: ThemeMode) -> None:
    num_cols = [c for c in cols if getattr(c, "mean", None) is not None]
    total = len(cols)
    dtypes = {str(getattr(c, "dtype", "")) for c in cols}
    dtype_note = f"all {next(iter(dtypes))}" if len(dtypes) == 1 else f"{len(dtypes)} dtypes"
    kpi["num_val"].setText(str(len(num_cols)))
    kpi["num_sub"].setText(f"of {total} · {dtype_note}" if total else "of 0 columns")
    miss_pct = _overall_missing_pct(cols)
    kpi["miss_val"].setText(f"{miss_pct:.1f}%")
    miss_tok = "primary" if miss_pct == 0 else ("warning" if miss_pct < 20 else "danger")
    kpi["miss_val"].setStyleSheet(f"color: {color_token(mode, miss_tok)}; font-size: 22px; font-weight: 700;")
    kpi["spread_lbl"].setText(_widest_spread_text(num_cols))


def _overall_missing_pct(cols: list) -> float:
    total_cells = sum(int(getattr(c, "count", 0)) + int(getattr(c, "missing", 0)) for c in cols)
    total_miss = sum(int(getattr(c, "missing", 0)) for c in cols)
    if total_cells > 0:
        return (total_miss / total_cells) * 100.0
    if cols:
        return sum(float(getattr(c, "missing_pct", 0.0)) for c in cols) / len(cols)
    return 0.0


def _widest_spread_text(num_cols: list) -> str:
    best_col, best_ratio = None, -1.0
    for c in num_cols:
        mx, mn, mean = getattr(c, "max", None), getattr(c, "min", None), getattr(c, "mean", None)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (mx, mn, mean)):
            continue
        denom = abs(mean) if abs(mean) > 1e-6 else 1.0
        ratio = abs(mx - mn) / denom
        if ratio > best_ratio:
            best_col, best_ratio = c, ratio
    if best_col is None:
        return "No numeric spread"
    return f"{best_col.name} · max {best_col.max:.4g} vs mean {best_col.mean:.4g}"


def _fill_profile_row(
    table: QTableWidget,
    row: int,
    col,
    target_col: str | None,
    mode: ThemeMode,
    markers_out: list[RangeMarkerWidget],
) -> None:
    table.setCellWidget(row, 0, _col_name_cell(col.name, is_target=(col.name == target_col)))
    table.setCellWidget(row, 1, _chip_cell(str(col.dtype)))
    miss_item = _right_item(f"{col.missing_pct:.1f}%")
    miss_tok = "primary" if col.missing_pct == 0 else ("warning" if col.missing_pct < 20 else "danger")
    miss_item.setForeground(QColor(color_token(mode, miss_tok)))
    table.setItem(row, 2, miss_item)
    table.setItem(row, 3, _right_item(str(col.unique)))
    table.setItem(row, 4, _right_item(_fmt_stat(col.min)))
    table.setItem(row, 5, _right_item(_fmt_stat(col.max)))
    table.setItem(row, 6, _right_item(_fmt_stat(col.mean)))
    table.setItem(row, 7, _right_item(_fmt_stat(col.median)))
    table.setItem(row, 8, _right_item(_fmt_stat(col.std)))
    _fill_range_cell(table, row, col, mode, markers_out)


def _fill_range_cell(
    table: QTableWidget,
    row: int,
    col,
    mode: ThemeMode,
    markers_out: list[RangeMarkerWidget],
) -> None:
    mn, mx, mean = getattr(col, "min", None), getattr(col, "max", None), getattr(col, "mean", None)
    if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (mn, mx, mean)) and mx > mn:
        frac = (mean - mn) / (mx - mn)
        marker = RangeMarkerWidget(frac, mode=mode)
        markers_out.append(marker)
        table.setCellWidget(row, 9, marker)
        return
    top = getattr(col, "top_values", None) or []
    txt = ", ".join(str(v) for v in top[:3]) if top else "—"
    table.setItem(row, 9, QTableWidgetItem(txt))


def _col_name_cell(name: str, *, is_target: bool) -> QWidget:
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(10, 0, 6, 0)
    row.setSpacing(6)
    lbl = QLabel(name)
    lbl.setObjectName("HomeTimelineTitle")
    row.addWidget(lbl)
    if is_target:
        badge = QLabel("target")
        badge.setObjectName("DataTargetBadge")
        row.addWidget(badge)
    row.addStretch(1)
    return box


def _chip_cell(dtype_text: str) -> QWidget:
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(4, 0, 4, 0)
    row.setAlignment(Qt.AlignmentFlag.AlignCenter)
    pill = QLabel(dtype_text)
    pill.setObjectName("DataTypeChip")
    row.addWidget(pill)
    return box


def _right_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setTextAlignment(int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
    return item


def _fmt_stat(val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:.4g}"
    return str(val)


def dataset_missing_pct(df: pd.DataFrame) -> float:
    if df is None or df.empty:
        return 0.0
    total = df.shape[0] * df.shape[1]
    return (int(df.isna().sum().sum()) / total) * 100.0 if total else 0.0
