"""Plots tab: interactive distribution histogram, target correlations, and missingness."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.data_charts_widgets import (
    DistributionHistogramWidget,
    DivergingBarWidget,
)


def _check_badge_pixmap(color_hex: str) -> QPixmap:
    pm = QPixmap(20, 20)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(2.0)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_hex), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(2.0, 5.4)
    path.lineTo(4.1, 7.6)
    path.lineTo(8.2, 2.6)
    p.drawPath(path)
    p.end()
    return pm


class DataPlotsTab(QWidget):
    """Plots tab pairing Histogram on left with Correlations & Missingness on right."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._df: pd.DataFrame = pd.DataFrame()
        self._target_col: str | None = None
        self._corr_bars: list[DivergingBarWidget] = []
        self._build_ui()

    def _build_ui(self) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)
        row.addWidget(self._build_hist_card(), 58)
        right = QVBoxLayout()
        right.setSpacing(16)
        right.addWidget(self._build_corr_card(), 1)
        right.addWidget(self._build_missing_card())
        row.addLayout(right, 42)

    def _build_hist_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DataPanelCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(18, 16, 18, 14)
        col.setSpacing(12)
        hdr = self._build_hist_header()
        self._hist_widget = DistributionHistogramWidget(mode=self._mode)
        col.addLayout(hdr)
        col.addWidget(self._hist_widget, 1)
        return card

    def _build_hist_header(self) -> QHBoxLayout:
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        ey = QLabel("HISTOGRAM")
        ey.setObjectName("DataKpiEyebrow")
        self._hist_title = QLabel("Distribution")
        self._hist_title.setObjectName("DataPanelTitle")
        titles.addWidget(ey)
        titles.addWidget(self._hist_title)
        hdr.addLayout(titles)
        hdr.addStretch(1)
        self._mean_chip = QLabel("mean —")
        self._mean_chip.setObjectName("DataStatChip")
        self._med_chip = QLabel("median —")
        self._med_chip.setObjectName("DataStatChip")
        self._col_combo = QComboBox()
        self._col_combo.currentTextChanged.connect(self._on_hist_col_changed)
        hdr.addWidget(self._mean_chip)
        hdr.addWidget(self._med_chip)
        hdr.addWidget(self._col_combo)
        return hdr

    def _build_corr_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DataPanelCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(18, 16, 18, 16)
        col.setSpacing(10)
        hdr = QHBoxLayout()
        self._corr_eyebrow = QLabel("CORRELATION")
        self._corr_eyebrow.setObjectName("DataKpiEyebrow")
        btn = QPushButton("Full matrix →")
        btn.setObjectName("DataLinkBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(self._open_full_matrix)
        hdr.addWidget(self._corr_eyebrow)
        hdr.addStretch(1)
        hdr.addWidget(btn)
        self._corr_list_box = QVBoxLayout()
        self._corr_list_box.setSpacing(6)
        col.addLayout(hdr)
        col.addLayout(self._corr_list_box)
        col.addStretch(1)
        return card

    def _build_missing_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DataPanelCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(18, 16, 18, 16)
        col.setSpacing(8)
        ey = QLabel("MISSINGNESS")
        ey.setObjectName("DataKpiEyebrow")
        self._miss_headline = QLabel("No missing values")
        self._miss_headline.setObjectName("DataKpiHeadline")
        self._miss_chips_box = QVBoxLayout()
        self._miss_chips_box.setSpacing(6)
        col.addWidget(ey)
        col.addWidget(self._miss_headline)
        col.addLayout(self._miss_chips_box)
        return card

    def set_data(self, df: pd.DataFrame | None, target_col: str | None = None) -> None:
        self._df = df if df is not None else pd.DataFrame()
        self._target_col = target_col
        num_cols = list(self._df.select_dtypes(include="number").columns)
        self._col_combo.blockSignals(True)
        self._col_combo.clear()
        self._col_combo.addItems([str(c) for c in num_cols])
        self._col_combo.blockSignals(False)
        self._on_hist_col_changed(self._col_combo.currentText())
        self._populate_correlations(num_cols)
        self._populate_missingness()

    def _on_hist_col_changed(self, col_name: str) -> None:
        if not col_name or col_name not in self._df.columns:
            self._hist_title.setText("Distribution")
            self._mean_chip.setText("mean —")
            self._med_chip.setText("median —")
            self._hist_widget.set_series(None)
            return
        series = pd.to_numeric(self._df[col_name], errors="coerce").dropna()
        self._hist_title.setText(f"Distribution of {col_name}")
        if len(series) > 0:
            self._mean_chip.setText(f"mean {series.mean():.4g}")
            self._med_chip.setText(f"median {series.median():.4g}")
        else:
            self._mean_chip.setText("mean —")
            self._med_chip.setText("median —")
        self._hist_widget.set_series(series)

    def _clear_box(self, lay: QVBoxLayout) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout():
                self._clear_child_layout(item.layout())

    def _clear_child_layout(self, lay) -> None:
        while lay.count():
            it = lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _populate_correlations(self, num_cols: list) -> None:
        self._clear_box(self._corr_list_box)
        self._corr_bars.clear()
        if len(num_cols) < 2:
            self._corr_eyebrow.setText("CORRELATION")
            lbl = QLabel("Need at least 2 numeric columns.")
            lbl.setObjectName("DataMetaText")
            self._corr_list_box.addWidget(lbl)
            return
        anchor = self._target_col if self._target_col in num_cols else str(num_cols[-1])
        self._corr_eyebrow.setText(f"CORRELATION WITH {anchor.upper()}")
        corr = self._df[num_cols].corr(numeric_only=True)[anchor].drop(labels=[anchor], errors="ignore").dropna()
        ranked = sorted(corr.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:8]
        for feat, val in ranked:
            self._corr_list_box.addWidget(self._make_corr_row(str(feat), float(val)))

    def _make_corr_row(self, feat: str, val: float) -> QWidget:
        row_w = QWidget()
        row = QHBoxLayout(row_w)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        lbl = QLabel(feat)
        lbl.setFixedWidth(92)
        lbl.setObjectName("DataMetaText")
        bar = DivergingBarWidget(val, mode=self._mode)
        self._corr_bars.append(bar)
        num = QLabel(f"{val:+.2f}")
        num.setFixedWidth(44)
        num.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        num.setObjectName("DataMetaText")
        row.addWidget(lbl)
        row.addWidget(bar, 1)
        row.addWidget(num)
        return row_w

    def _populate_missingness(self) -> None:
        self._clear_box(self._miss_chips_box)
        if self._df.empty:
            self._miss_headline.setText("No dataset loaded")
            return
        miss_counts = self._df.isna().sum()
        any_missing = int((miss_counts > 0).sum())
        tok = "primary" if any_missing == 0 else "warning"
        txt = "No missing values" if any_missing == 0 else f"{any_missing} column(s) have missing values"
        self._miss_headline.setText(txt)
        self._miss_headline.setStyleSheet(f"color: {color_token(self._mode, tok)}; font-size: 14px; font-weight: 700;")
        cols = list(self._df.columns)[:16]
        for start in range(0, len(cols), 4):
            row = QHBoxLayout()
            row.setSpacing(6)
            for c in cols[start : start + 4]:
                cnt = int(miss_counts[c])
                row.addWidget(self._make_missing_chip(str(c), cnt))
            row.addStretch(1)
            self._miss_chips_box.addLayout(row)

    def _make_missing_chip(self, col_name: str, miss_cnt: int) -> QFrame:
        chip = QFrame()
        chip.setObjectName("DataColCheckChip")
        lay = QHBoxLayout(chip)
        lay.setContentsMargins(7, 3, 8, 3)
        lay.setSpacing(5)
        if miss_cnt == 0:
            icon = QLabel()
            icon.setPixmap(_check_badge_pixmap(color_token(self._mode, "primary")))
            lay.addWidget(icon)
            txt = QLabel(col_name)
        else:
            txt = QLabel(f"! {col_name} ({miss_cnt})")
        txt.setObjectName("DataMetaText")
        lay.addWidget(txt)
        return chip

    def _open_full_matrix(self) -> None:
        num = self._df.select_dtypes(include="number")
        if num.shape[1] < 2:
            return
        corr = num.corr()
        dlg = QDialog(self)
        dlg.setWindowTitle("Full correlation matrix")
        dlg.resize(760, 480)
        lay = QVBoxLayout(dlg)
        tbl = QTableWidget(len(corr), len(corr))
        cols = [str(c) for c in corr.columns]
        tbl.setHorizontalHeaderLabels(cols)
        tbl.setVerticalHeaderLabels(cols)
        for i, r_name in enumerate(cols):
            for j, c_name in enumerate(cols):
                it = QTableWidgetItem(f"{float(corr.loc[r_name, c_name]):+.2f}")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(i, j, it)
        lay.addWidget(tbl)
        dlg.exec()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._hist_widget.set_theme_mode(mode)
        for bar in self._corr_bars:
            bar.set_theme_mode(mode)
        self._populate_missingness()
