"""Card builders, clickable correlation rows, and missingness chips for DataPlotsTab."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox, DivergingBarWidget
from ml_studio.gui.pages.data_more_charts import BoxOutlierWidget, ScatterPlotWidget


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


class ClickableCorrRow(QWidget):
    """Correlation feature bar row emitting feature name on click."""

    clicked = pyqtSignal(str)

    def __init__(self, feat: str, val: float, label_w: int, mode: ThemeMode, parent=None) -> None:
        super().__init__(parent)
        self._feat = feat
        self.setMinimumHeight(24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"{feat}: r = {val:+.4f} (click to plot vs anchor)")
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 1, 2, 1)
        row.setSpacing(10)
        lbl = QLabel(feat)
        lbl.setFixedWidth(label_w)
        lbl.setObjectName("DataMetaText")
        fm = lbl.fontMetrics()
        if fm.horizontalAdvance(feat) > label_w:
            lbl.setText(fm.elidedText(feat, Qt.TextElideMode.ElideRight, label_w))
        self.bar = DivergingBarWidget(val, mode=mode)
        num = QLabel(f"{val:+.2f}")
        num.setFixedWidth(44)
        num.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        num.setObjectName("DataMetaText")
        row.addWidget(lbl)
        row.addWidget(self.bar, 1)
        row.addWidget(num)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._feat)
        super().mouseReleaseEvent(event)


class ClickableMissChip(QFrame):
    """Column missingness chip emitting column name on click."""

    clicked = pyqtSignal(str)

    def __init__(self, col_name: str, miss_cnt: int, mode: ThemeMode, parent=None) -> None:
        super().__init__(parent)
        self._col = col_name
        self.setObjectName("DataColCheckChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Click to inspect {col_name} ({miss_cnt} missing)")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(7, 3, 8, 3)
        lay.setSpacing(5)
        if miss_cnt == 0:
            icon = QLabel()
            icon.setPixmap(_check_badge_pixmap(color_token(mode, "primary")))
            lay.addWidget(icon)
            txt = QLabel(col_name)
        else:
            txt = QLabel(f"! {col_name} ({miss_cnt})")
        txt.setObjectName("DataMetaText")
        lay.addWidget(txt)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._col)
        super().mouseReleaseEvent(event)


def make_mini_pill(label: str, *, active: bool = False) -> QPushButton:
    """Create a sleek toggle/selector pill inside plot headers."""
    btn = QPushButton(label)
    btn.setObjectName("PlotMiniPill")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setProperty("active", "true" if active else "false")
    return btn


def set_pill_active(btn: QPushButton, active: bool) -> None:
    btn.setProperty("active", "true" if active else "false")
    btn.style().unpolish(btn)
    btn.style().polish(btn)


def make_panel_card(eyebrow: str, title: str) -> tuple[QFrame, QVBoxLayout, QLabel, QLabel]:
    card = QFrame()
    card.setObjectName("DataPanelCard")
    card.setMinimumWidth(0)
    col = QVBoxLayout(card)
    col.setContentsMargins(16, 14, 16, 14)
    col.setSpacing(8)
    ey = QLabel(eyebrow)
    ey.setObjectName("DataKpiEyebrow")
    t = QLabel(title)
    t.setObjectName("DataPanelTitle")
    return card, col, ey, t


def clear_vbox(lay: QVBoxLayout) -> None:
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif item.layout():
            clear_child_hbox(item.layout())


def clear_child_hbox(lay) -> None:
    while lay.count():
        it = lay.takeAt(0)
        w = it.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()


def build_scatter_card(
    mode: ThemeMode,
    on_refresh,
    on_toggle_trend,
) -> tuple[QFrame, dict]:
    """Create the Scatter & Trendline explorer card and its child controls."""
    card, col, ey, title = make_panel_card("SCATTER & TRENDLINE", "Feature relationship")
    top = QHBoxLayout()
    t_col = QVBoxLayout()
    t_col.setSpacing(2)
    t_col.addWidget(ey)
    t_col.addWidget(title)
    r_chip = QLabel("r —")
    r_chip.setObjectName("DataStatChip")
    top.addLayout(t_col)
    top.addStretch(1)
    top.addWidget(r_chip)
    col.addLayout(top)
    sx, sy = CleanComboBox(mode), CleanComboBox(mode)
    sx.setMinimumWidth(0)
    sy.setMinimumWidth(0)
    sx.currentTextChanged.connect(on_refresh)
    sy.currentTextChanged.connect(on_refresh)
    trend = make_mini_pill("Trendline", active=True)
    trend.clicked.connect(on_toggle_trend)
    ctrl = QHBoxLayout()
    ctrl.setSpacing(6)
    for lbl_txt, w in (("X:", sx), ("Y:", sy)):
        lbl = QLabel(lbl_txt)
        lbl.setObjectName("DataMetaText")
        ctrl.addWidget(lbl)
        ctrl.addWidget(w)
    ctrl.addStretch(1)
    ctrl.addWidget(trend)
    col.addLayout(ctrl)
    plot = ScatterPlotWidget(mode=mode)
    col.addWidget(plot, 1)
    refs = {"title": title, "r_chip": r_chip, "sx": sx, "sy": sy, "trend": trend, "plot": plot}
    return card, refs


def build_box_card(
    mode: ThemeMode,
    on_mode_change,
    on_col_click,
) -> tuple[QFrame, dict]:
    """Create the Quartiles & Outliers box-plot card and its child controls."""
    card, col, ey, title = make_panel_card("QUARTILES & OUTLIERS", "Quartile spread (1.5×IQR)")
    col.addWidget(ey)
    col.addWidget(title)
    ctrl = QHBoxLayout()
    ctrl.setSpacing(6)
    all_pill = make_mini_pill("All cols", active=True)
    sel_pill = make_mini_pill("Selected col", active=False)
    all_pill.clicked.connect(lambda: on_mode_change(False))
    sel_pill.clicked.connect(lambda: on_mode_change(True))
    ctrl.addWidget(all_pill)
    ctrl.addWidget(sel_pill)
    ctrl.addStretch(1)
    col.addLayout(ctrl)
    plot = BoxOutlierWidget(mode=mode)
    plot.column_clicked.connect(on_col_click)
    col.addWidget(plot, 1)
    refs = {"title": title, "all": all_pill, "sel": sel_pill, "plot": plot}
    return card, refs


def populate_correlations_list(
    box: QVBoxLayout,
    rows_out: list[ClickableCorrRow],
    eyebrow: QLabel,
    anchor_combo: QComboBox,
    df: pd.DataFrame,
    target_col: str | None,
    mode: ThemeMode,
    on_click,
) -> None:
    """Populate top-8 diverging correlation rows against anchor column."""
    clear_vbox(box)
    rows_out.clear()
    num_cols = list(df.select_dtypes(include="number").columns)
    if len(num_cols) < 2:
        eyebrow.setText("CORRELATION")
        lbl = QLabel("Need at least 2 numeric columns.")
        lbl.setObjectName("DataMetaText")
        box.addWidget(lbl)
        return
    anchor = anchor_combo.currentText()
    if anchor not in num_cols:
        anchor = target_col if target_col in num_cols else str(num_cols[-1])
    eyebrow.setText(f"CORRELATION WITH {anchor.upper()}")
    corr = df[num_cols].corr(numeric_only=True)[anchor].drop(labels=[anchor], errors="ignore").dropna()
    ranked = sorted(corr.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:8]
    max_w = max((eyebrow.fontMetrics().horizontalAdvance(str(k)) for k, _ in ranked), default=92)
    lbl_w = max(92, min(168, max_w + 10))
    for feat, val in ranked:
        rw = ClickableCorrRow(str(feat), float(val), lbl_w, mode)
        rw.clicked.connect(lambda f, a=anchor: on_click(f, a))
        rows_out.append(rw)
        box.addWidget(rw)


def populate_missingness_chips(
    box: QVBoxLayout,
    headline: QLabel,
    df: pd.DataFrame,
    mode: ThemeMode,
    on_chip_click,
) -> None:
    """Populate missingness status headline and clickable per-column status chips."""
    clear_vbox(box)
    if df.empty:
        headline.setText("No dataset loaded")
        return
    miss_counts = df.isna().sum()
    any_missing = int((miss_counts > 0).sum())
    tok = "primary" if any_missing == 0 else "warning"
    txt = "No missing values" if any_missing == 0 else f"{any_missing} column(s) have missing values"
    headline.setText(txt)
    headline.setStyleSheet(f"color: {color_token(mode, tok)}; font-size: 14px; font-weight: 700;")
    cols = [str(c) for c in list(df.columns)[:16]]
    max_len = max((len(c) for c in cols), default=8)
    per_row = 2 if max_len > 14 else (3 if max_len > 9 else 4)
    for start in range(0, len(cols), per_row):
        row = QHBoxLayout()
        row.setSpacing(6)
        for c in cols[start : start + per_row]:
            chip = ClickableMissChip(c, int(miss_counts[c]), mode)
            chip.clicked.connect(on_chip_click)
            row.addWidget(chip)
        row.addStretch(1)
        box.addLayout(row)
