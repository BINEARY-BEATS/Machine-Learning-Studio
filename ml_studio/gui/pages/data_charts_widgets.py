"""Interactive painted histogram, categorical bar, and correlation bar widgets."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QComboBox, QWidget

from ml_studio.app.theme import ThemeMode, color_token


class CleanComboBox(QComboBox):
    """QComboBox drawing a crisp theme-colored chevron without native drop-down frame artifacts."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color_token(self._mode, "text_muted")), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx = self.width() - 13.0
        cy = self.height() / 2.0
        path = QPainterPath()
        path.moveTo(cx - 3.5, cy - 1.5)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 3.5, cy - 1.5)
        painter.drawPath(path)


def nice_ticks(lo: float, hi: float, target_ticks: int = 4) -> list[float]:
    """Compute clean rounded tick marks across [lo, hi]."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo] if math.isfinite(lo) else []
    span = hi - lo
    raw = span / max(1, target_ticks - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if span / step <= target_ticks + 1:
            break
    start = 0.0 if (0.0 <= lo < step * 0.25) else math.ceil(lo / step) * step
    ticks: list[float] = []
    cur = start
    while cur <= hi + step * 1e-6 and len(ticks) < 8:
        ticks.append(0.0 if abs(cur) < 1e-12 else cur)
        cur += step
    return ticks or [lo, hi]


def _rounded_top_bar(x: float, y: float, w: float, h: float, bottom: float) -> QPainterPath:
    path = QPainterPath()
    r = min(3.5, w / 2.0, h / 2.0)
    path.moveTo(x, bottom)
    path.lineTo(x, y + r)
    path.quadTo(x, y, x + r, y)
    path.lineTo(x + w - r, y)
    path.quadTo(x + w, y, x + w, y + r)
    path.lineTo(x + w, bottom)
    path.closeSubpath()
    return path


class DistributionHistogramWidget(QWidget):
    """Interactive gradient histogram & categorical bar chart with hover HUD & stat lines."""

    hover_changed = pyqtSignal(str)
    bar_clicked = pyqtSignal(str)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._counts: np.ndarray = np.array([], dtype=int)
        self._edges: np.ndarray = np.array([], dtype=float)
        self._cat_labels: list[str] = []
        self._mean_val: float | None = None
        self._median_val: float | None = None
        self._show_markers = True
        self._hover_idx: int = -1
        self._bar_hits: list[tuple[QRectF, str]] = []
        self.setMinimumHeight(230)
        self.setMouseTracking(True)

    def set_series(self, series: pd.Series | None, bins: int = 24) -> None:
        self._hover_idx = -1
        self._cat_labels = []
        if series is None or len(series) == 0:
            self._counts = np.array([], dtype=int)
            self._edges = np.array([], dtype=float)
            self._mean_val = self._median_val = None
            self.update()
            return
        if pd.api.types.is_numeric_dtype(series):
            self._bind_numeric(series, bins)
        else:
            self._bind_categorical(series)
        self.update()

    def _bind_numeric(self, series: pd.Series, bins: int) -> None:
        vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            self._counts = np.array([], dtype=int)
            self._edges = np.array([], dtype=float)
            self._mean_val = self._median_val = None
            return
        n_bins = min(bins, max(6, len(np.unique(vals))))
        self._counts, self._edges = np.histogram(vals, bins=n_bins)
        self._mean_val = float(np.mean(vals))
        self._median_val = float(np.median(vals))

    def _bind_categorical(self, series: pd.Series) -> None:
        vc = series.fillna("<NA>").astype(str).value_counts().head(12)
        self._cat_labels = list(vc.index)
        self._counts = vc.to_numpy(dtype=int)
        self._edges = np.array([], dtype=float)
        self._mean_val = self._median_val = None

    def set_show_markers(self, show: bool) -> None:
        self._show_markers = bool(show)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        hit = next((i for i, (r, _) in enumerate(self._bar_hits) if r.contains(pos)), -1)
        if hit != self._hover_idx:
            self._hover_idx = hit
            self.hover_changed.emit(self._bar_hits[hit][1] if hit >= 0 else "")
            self.setToolTip(self._bar_hits[hit][1] if hit >= 0 else "")
            self.update()

    def leaveEvent(self, event) -> None:
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.hover_changed.emit("")
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and 0 <= self._hover_idx < len(self._bar_hits):
            self.bar_clicked.emit(self._bar_hits[self._hover_idx][1])
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._bar_hits.clear()
        if len(self._counts) == 0:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No distribution data")
            return
        area = QRectF(14.0, 20.0, max(40.0, self.width() - 28.0), max(40.0, self.height() - 50.0))
        self._draw_bars(painter, area)
        self._draw_axis(painter, area)
        if self._show_markers and not self._cat_labels:
            self._draw_stat_markers(painter, area)
        if 0 <= self._hover_idx < len(self._bar_hits):
            self._draw_hud(painter, area, self._bar_hits[self._hover_idx][1])

    def _draw_bars(self, painter: QPainter, area: QRectF) -> None:
        n = len(self._counts)
        total = max(1, int(self._counts.sum()))
        max_c = max(1, int(self._counts.max()))
        slot = area.width() / n
        gap = min(4.0, slot * 0.20)
        bw = max(2.0, slot - gap)
        for i, count in enumerate(self._counts):
            h = max(3.0, (float(count) / max_c) * area.height()) if count > 0 else 0.0
            x, y = area.left() + i * slot + gap / 2.0, area.bottom() - h
            self._paint_single_bar(painter, x, y, bw, h, area.bottom(), i == self._hover_idx)
            pct = (float(count) / total) * 100.0
            if self._cat_labels:
                tip = f"{self._cat_labels[i]}: {count:,} rows ({pct:.1f}%)"
            else:
                tip = f"[{self._edges[i]:.3g}, {self._edges[i + 1]:.3g}): {count:,} rows ({pct:.1f}%)"
            self._bar_hits.append((QRectF(x, area.top(), bw, area.height()), tip))

    def _paint_single_bar(self, painter: QPainter, x: float, y: float, w: float, h: float, bot: float, hover: bool) -> None:
        tok = "primary_hover" if hover else "primary"
        top_c = QColor(color_token(self._mode, tok))
        bot_c = QColor(top_c)
        bot_c.setAlpha(185 if hover else (115 if self._mode == ThemeMode.DARK else 170))
        grad = QLinearGradient(QPointF(x, y), QPointF(x, bot))
        grad.setColorAt(0.0, top_c)
        grad.setColorAt(1.0, bot_c)
        painter.setPen(QPen(QColor(color_token(self._mode, "text")), 1.0) if hover else Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawPath(_rounded_top_bar(x, y, w, h, bot))

    def _draw_stat_markers(self, painter: QPainter, area: QRectF) -> None:
        if len(self._edges) < 2:
            return
        edge_lo, hi = float(self._edges[0]), float(self._edges[-1])
        ticks = nice_ticks(edge_lo, hi, target_ticks=4)
        lo = 0.0 if (0.0 <= edge_lo and 0.0 in ticks) else edge_lo
        if hi <= lo:
            return
        pts: list[tuple[float, str, str]] = []
        for val, tok, tag in ((self._mean_val, "primary", "μ"), (self._median_val, "warning", "m")):
            if val is not None and lo <= val <= hi:
                vx = area.left() + ((val - lo) / (hi - lo)) * area.width()
                pts.append((vx, tok, tag))
        overlap = len(pts) == 2 and abs(pts[0][0] - pts[1][0]) < 18.0
        for idx, (vx, tok, tag) in enumerate(pts):
            c = QColor(color_token(self._mode, tok))
            painter.setPen(QPen(c, 1.3, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(vx, area.top()), QPointF(vx, area.bottom()))
            painter.setFont(QFont(self.font().family(), 8, QFont.Weight.Bold))
            dx = (10.0 if idx == 0 else -10.0) if overlap else 0.0
            painter.drawText(QRectF(vx + dx - 16, area.top() - 16, 32, 14), Qt.AlignmentFlag.AlignCenter, tag)

    def _draw_axis(self, painter: QPainter, area: QRectF) -> None:
        painter.setPen(QColor(color_token(self._mode, "border_subtle")))
        painter.drawLine(QPointF(area.left(), area.bottom()), QPointF(area.right(), area.bottom()))
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.setFont(QFont(self.font().family(), 8))
        if self._cat_labels:
            slot = area.width() / len(self._cat_labels)
            for i, lbl in enumerate(self._cat_labels):
                box = QRectF(area.left() + i * slot, area.bottom() + 5, slot, 16)
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, lbl[:8])
            return
        edge_lo, hi = float(self._edges[0]), float(self._edges[-1])
        ticks = nice_ticks(edge_lo, hi, target_ticks=4)
        lo = 0.0 if (0.0 <= edge_lo and 0.0 in ticks) else edge_lo
        if not ticks or hi <= lo:
            return
        for t in ticks:
            tx = area.left() + ((t - lo) / (hi - lo)) * area.width()
            box = QRectF(max(area.left() - 8, tx - 24), area.bottom() + 5, 48, 16)
            align = Qt.AlignmentFlag.AlignCenter
            if tx - area.left() < 16:
                align, _ = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, box.moveLeft(area.left())
            elif area.right() - tx < 16:
                align, _ = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, box.moveRight(area.right())
            painter.drawText(box, align, f"{t:g}")

    def _draw_hud(self, painter: QPainter, area: QRectF, text: str) -> None:
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(text) + 18
        box = QRectF(area.right() - w, area.top() + 2, w, 22)
        painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.0))
        painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
        painter.drawRoundedRect(box, 6.0, 6.0)
        painter.setPen(QColor(color_token(self._mode, "text")))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class DivergingBarWidget(QWidget):
    """Horizontal center-zero diverging bar representing correlation [-1, +1]."""

    def __init__(self, corr: float, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._corr = max(-1.0, min(1.0, float(corr)))
        self._mode = mode
        self.setFixedHeight(16)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cy = self.height() / 2.0
        w = max(20.0, float(self.width()) - 4.0)
        mid = w / 2.0 + 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
        painter.drawRoundedRect(QRectF(2.0, cy - 3.0, w, 6.0), 3.0, 3.0)
        span = max(3.0, abs(self._corr) * (w / 2.0 - 4.0))
        color = QColor(color_token(self._mode, "primary" if self._corr >= 0 else "danger"))
        painter.setBrush(color)
        bx = mid if self._corr >= 0 else mid - span
        painter.drawRoundedRect(QRectF(bx, cy - 3.0, span, 6.0), 3.0, 3.0)
