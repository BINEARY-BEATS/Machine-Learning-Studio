"""Color-coded interactive full correlation matrix dialog."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ml_studio.app.theme import ThemeMode, color_token


class FullCorrelationDialog(QDialog):
    """Interactive heatmap table for Pearson correlations across numeric columns."""

    pair_selected = pyqtSignal(str, str)

    def __init__(self, corr: pd.DataFrame, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._corr = corr
        self._mode = mode
        self._cols = [str(c) for c in corr.columns]
        self.setWindowTitle("Full correlation matrix")
        self._size_window()
        self._build_ui()

    def _size_window(self) -> None:
        n = len(self._cols)
        max_name = max((self.fontMetrics().horizontalAdvance(c) for c in self._cols), default=80)
        w = min(1160, max(720, max_name + 48 + n * 124))
        h = min(760, max(260, 108 + n * 38))
        self.resize(w, h)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        hdr = QHBoxLayout()
        title = QLabel(f"Correlation Matrix ({len(self._cols)} × {len(self._cols)})")
        title.setObjectName("DataPanelTitle")
        hint = QLabel("Click any cell to load that pair into Scatter")
        hint.setObjectName("DataMetaText")
        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(hint)
        root.addLayout(hdr)

        card = QFrame()
        card.setObjectName("DataTableCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(0, 0, 0, 0)
        self._table = self._build_table()
        c_lay.addWidget(self._table)
        root.addWidget(card, 1)

    def _build_table(self) -> QTableWidget:
        n = len(self._cols)
        tbl = QTableWidget(n, n)
        tbl.setObjectName("ProfileTable")
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setShowGrid(True)
        tbl.setHorizontalHeaderLabels(self._cols)
        tbl.setVerticalHeaderLabels(self._cols)
        self._configure_headers(tbl)
        self._populate_cells(tbl)
        tbl.cellClicked.connect(self._on_cell_clicked)
        return tbl

    def _configure_headers(self, tbl: QTableWidget) -> None:
        n = len(self._cols)
        hh = tbl.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        hh.setMinimumSectionSize(110)
        mode = QHeaderView.ResizeMode.Stretch if n <= 9 else QHeaderView.ResizeMode.ResizeToContents
        for j in range(n):
            hh.setSectionResizeMode(j, mode)
        vh = tbl.verticalHeader()
        max_name = max((self.fontMetrics().horizontalAdvance(c) for c in self._cols), default=80)
        vh.setFixedWidth(max(110, min(220, max_name + 28)))
        vh.setDefaultSectionSize(38)
        vh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        bg = color_token(self._mode, "surface")
        tbl.setStyleSheet(
            f"QTableCornerButton::section {{ background-color: {bg}; border: none; }}"
            f"QHeaderView::section {{ background-color: {bg}; padding: 6px 10px; }}"
        )

    def _populate_cells(self, tbl: QTableWidget) -> None:
        pos_c = QColor(color_token(self._mode, "primary"))
        neg_c = QColor(color_token(self._mode, "danger"))
        neu_c = QColor(color_token(self._mode, "surface_raised"))
        txt_c = QColor(color_token(self._mode, "text"))
        for i, r_name in enumerate(self._cols):
            for j, c_name in enumerate(self._cols):
                val = float(self._corr.loc[r_name, c_name])
                it = QTableWidgetItem(f"{val:+.2f}")
                it.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
                it.setForeground(QBrush(txt_c))
                it.setToolTip(f"{r_name} vs {c_name}: r = {val:+.4f}")
                if i == j:
                    bg = QColor(neu_c)
                else:
                    bg = QColor(pos_c if val >= 0 else neg_c)
                    bg.setAlpha(int(24 + 135 * min(1.0, abs(val))))
                it.setBackground(QBrush(bg))
                tbl.setItem(i, j, it)

    def _on_cell_clicked(self, row: int, col: int) -> None:
        if 0 <= row < len(self._cols) and 0 <= col < len(self._cols) and row != col:
            self.pair_selected.emit(self._cols[col], self._cols[row])
