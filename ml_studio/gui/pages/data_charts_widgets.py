"""Custom painted histogram and diverging correlation bar widgets for DataPlotsTab."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath
from PyQt6.QtWidgets import QWidget

from ml_studio.app.theme import ThemeMode, color_token


def _nice_ticks(lo: float, hi: float, target_ticks: int = 4) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo] if math.isfinite(lo) else []
    span = hi - lo
    raw = span / max(1, target_ticks - 1)
    mag = 10 ** math.floor(math.log10(raw))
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


class DistributionHistogramWidget(QWidget):
    """Antialiased gradient bar histogram with nice numeric axis ticks."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._counts: np.ndarray = np.array([], dtype=int)
        self._edges: np.ndarray = np.array([], dtype=float)
        self._bar_rects: list[tuple[QRectF, str]] = []
        self.setMinimumHeight(240)
        self.setMouseTracking(True)

    def set_series(self, series: pd.Series | None, bins: int = 24) -> None:
        if series is None:
            self._counts = np.array([], dtype=int)
            self._edges = np.array([], dtype=float)
            self.update()
            return
        vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            self._counts = np.array([], dtype=int)
            self._edges = np.array([], dtype=float)
            self.update()
            return
        n_bins = min(bins, max(6, len(np.unique(vals))))
        self._counts, self._edges = np.histogram(vals, bins=n_bins)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        for rect, tip in self._bar_rects:
            if rect.contains(pos):
                self.setToolTip(tip)
                return
        self.setToolTip("")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._bar_rects.clear()
        if len(self._counts) == 0:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No numeric distribution data")
            return
        plot_rect = QRectF(14.0, 14.0, max(40.0, self.width() - 28.0), max(40.0, self.height() - 44.0))
        self._draw_bars(painter, plot_rect)
        self._draw_axis(painter, plot_rect)

    def _draw_bars(self, painter: QPainter, area: QRectF) -> None:
        n = len(self._counts)
        max_c = max(1, int(self._counts.max()))
        slot = area.width() / n
        gap = min(4.0, slot * 0.20)
        bw = max(2.0, slot - gap)
        top_c = QColor(color_token(self._mode, "primary"))
        bot_c = QColor(top_c)
        bot_c.setAlpha(115 if self._mode == ThemeMode.DARK else 170)
        painter.setPen(Qt.PenStyle.NoPen)
        for i, count in enumerate(self._counts):
            h = max(3.0, (float(count) / max_c) * area.height()) if count > 0 else 0.0
            x, y = area.left() + i * slot + gap / 2.0, area.bottom() - h
            grad = QLinearGradient(QPointF(x, y), QPointF(x, area.bottom()))
            grad.setColorAt(0.0, top_c)
            grad.setColorAt(1.0, bot_c)
            painter.setBrush(grad)
            painter.drawPath(_rounded_top_bar(x, y, bw, h, area.bottom()))
            lo_e, hi_e = self._edges[i], self._edges[i + 1]
            self._bar_rects.append((QRectF(x, area.top(), bw, area.height()), f"[{lo_e:.3g}, {hi_e:.3g}): {count:,} rows"))

    def _draw_axis(self, painter: QPainter, area: QRectF) -> None:
        painter.setPen(QColor(color_token(self._mode, "border_subtle")))
        painter.drawLine(QPointF(area.left(), area.bottom()), QPointF(area.right(), area.bottom()))
        edge_lo, hi = float(self._edges[0]), float(self._edges[-1])
        ticks = _nice_ticks(edge_lo, hi, target_ticks=4)
        lo = 0.0 if (0.0 <= edge_lo and 0.0 in ticks) else edge_lo
        if not ticks or hi <= lo:
            return
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        font = QFont(self.font())
        font.setPointSize(8)
        painter.setFont(font)
        for t in ticks:
            tx = area.left() + ((t - lo) / (hi - lo)) * area.width()
            box = QRectF(max(area.left() - 8, tx - 24), area.bottom() + 6, 48, 16)
            align = Qt.AlignmentFlag.AlignCenter
            if tx - area.left() < 16:
                align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                box.moveLeft(area.left())
            elif area.right() - tx < 16:
                align = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                box.moveRight(area.right())
            painter.drawText(box, align, f"{t:g}")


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
