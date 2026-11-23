"""Interactive custom-painted evaluation charts: Confusion Matrix, Feature Importance, Scatter, ROC."""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.data_charts_widgets import nice_ticks


def _qcolor(hex_str: str, alpha: int = 255) -> QColor:
    c = QColor(hex_str)
    c.setAlpha(alpha)
    return c


def _fmt_label(val: object, limit: int = 12) -> str:
    txt = str(val)
    return txt if len(txt) <= limit else txt[: limit - 1] + "…"


class ConfusionMatrixCard(QFrame):
    """Rounded teal/amber confusion matrix card with top misclassification summary."""

    def __init__(self, data: dict, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._matrix = np.asarray(data.get("matrix") or [], dtype=int)
        self._labels = [str(x) for x in (data.get("labels") or range(len(self._matrix)))]
        self._cell_rects: list[tuple[QRectF, int, int, int]] = []
        self.setObjectName("EvalPanelCard")
        self.setMouseTracking(True)
        self.setMinimumHeight(250)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def _summary_line(self) -> str:
        if self._matrix.size == 0:
            return "No confusion matrix data."
        total = int(self._matrix.sum())
        correct = int(np.trace(self._matrix))
        msg = f"{correct:,} of {total:,} test rows were predicted correctly."
        best_err, pair = 0, None
        n = len(self._matrix)
        for r in range(n):
            for c in range(n):
                if r != c and self._matrix[r, c] > best_err:
                    best_err = int(self._matrix[r, c])
                    pair = (self._labels[r], self._labels[c])
        if pair and best_err > 0:
            word = "One" if best_err == 1 else str(best_err)
            row_w = "row was" if best_err == 1 else "rows were"
            msg += f" {word} class {pair[0]} {row_w} predicted as class {pair[1]}."
        return msg

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_title(painter)
        self._cell_rects = []
        n = len(self._matrix)
        if n == 0:
            return
        left_pad, top_pad, right_pad, bot_pad = 78.0, 58.0, 18.0, 42.0
        gw = max(60.0, self.width() - left_pad - right_pad)
        gh = max(60.0, self.height() - top_pad - bot_pad)
        cw, ch = gw / n, gh / n
        self._draw_headers(painter, left_pad, top_pad, cw, ch, n)
        self._draw_tiles(painter, left_pad, top_pad, cw, ch, n)
        self._draw_footer(painter)

    def _draw_title(self, painter: QPainter) -> None:
        f = QFont(painter.font())
        f.setPointSize(8)
        f.setWeight(QFont.Weight.DemiBold)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        painter.setFont(f)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(18, 12, self.width() - 36, 18), Qt.AlignmentFlag.AlignVCenter, "CONFUSION MATRIX")

    def _draw_headers(self, painter: QPainter, x0: float, y0: float, cw: float, ch: float, n: int) -> None:
        f = QFont(painter.font())
        f.setPointSize(8)
        f.setWeight(QFont.Weight.Medium)
        painter.setFont(f)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        for idx in range(n):
            lbl = _fmt_label(self._labels[idx], 8)
            painter.drawText(QRectF(x0 + idx * cw, y0 - 22, cw, 18), Qt.AlignmentFlag.AlignCenter, f"Pred {lbl}")
            painter.drawText(QRectF(12, y0 + idx * ch, x0 - 20, ch), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"Actual {lbl}")

    def _draw_tiles(self, painter: QPainter, x0: float, y0: float, cw: float, ch: float, n: int) -> None:
        primary, warn, surf, muted, on_pri = (
            color_token(self._mode, k) for k in ("primary", "warning", "surface_raised", "text_muted", "on_primary")
        )
        nf = QFont(painter.font())
        nf.setPointSize(13 if n <= 5 else 10)
        nf.setWeight(QFont.Weight.Bold)
        painter.setFont(nf)
        for r in range(n):
            for c in range(n):
                rect = QRectF(x0 + c * cw + 3, y0 + r * ch + 3, cw - 6, ch - 6)
                val = int(self._matrix[r, c])
                self._cell_rects.append((rect, r, c, val))
                self._paint_one_tile(painter, rect, r == c, val, primary, warn, surf, muted, on_pri)

    @staticmethod
    def _paint_one_tile(p: QPainter, rect: QRectF, diag: bool, val: int, pri: str, warn: str, surf: str, muted: str, on_pri: str) -> None:
        if diag:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_qcolor(pri, 225 if val > 0 else 110))
            txt_col = on_pri
        elif val > 0:
            p.setPen(QPen(_qcolor(warn, 145), 1.0))
            p.setBrush(_qcolor(warn, 42))
            txt_col = warn
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(surf))
            txt_col = muted
        p.drawRoundedRect(rect, 7.0, 7.0)
        p.setPen(QColor(txt_col))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(val))

    def _draw_footer(self, painter: QPainter) -> None:
        f = QFont(painter.font())
        f.setPointSize(8)
        f.setWeight(QFont.Weight.Normal)
        painter.setFont(f)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(18, self.height() - 28, self.width() - 36, 20), Qt.AlignmentFlag.AlignVCenter, self._summary_line())

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        for rect, r, c, val in self._cell_rects:
            if rect.contains(pos):
                QToolTip.showText(event.globalPosition().toPoint(), f"Actual {self._labels[r]} → Pred {self._labels[c]}: {val:,}", self)
                return
        QToolTip.hideText()
        super().mouseMoveEvent(event)


class FeatureImportanceCard(QFrame):
    """Horizontal glowing teal bar card for permutation / model feature importance."""

    def __init__(self, data: dict, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        feats = list(data.get("features") or [])[:10]
        imps = [float(v or 0.0) for v in (data.get("importances") or [])[:10]]
        paired = sorted(zip(feats, imps), key=lambda x: abs(x[1]), reverse=True)
        self._items = paired[:8]
        self._bar_rects: list[tuple[QRectF, str, float]] = []
        self.setObjectName("EvalPanelCard")
        self.setMouseTracking(True)
        self.setMinimumHeight(max(114, 42 + len(self._items) * 21))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_header(painter)
        self._bar_rects = []
        if not self._items:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No feature importance available for this run.")
            return
        max_v = max((abs(v) for _, v in self._items), default=1.0) or 1.0
        lbl_w = min(170.0, max((painter.fontMetrics().horizontalAdvance(f) + 18 for f, _ in self._items), default=110.0))
        x0, bar_w = 18.0 + lbl_w, max(60.0, self.width() - lbl_w - 40.0)
        y = 38.0
        step = max(20.0, (self.height() - 46.0) / max(len(self._items), 1))
        for feat, val in self._items:
            self._paint_row(painter, feat, val, max_v, x0, bar_w, y, step)
            y += step

    def _draw_header(self, painter: QPainter) -> None:
        hf = QFont(painter.font())
        hf.setPointSize(8)
        hf.setWeight(QFont.Weight.DemiBold)
        hf.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        painter.setFont(hf)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(18, 12, 220, 18), Qt.AlignmentFlag.AlignVCenter, "FEATURE IMPORTANCE")
        sf = QFont(painter.font())
        sf.setPointSize(8)
        sf.setWeight(QFont.Weight.Normal)
        sf.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.0)
        painter.setFont(sf)
        painter.drawText(QRectF(18, 12, self.width() - 36, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "Permutation importance")

    def _paint_row(self, p: QPainter, feat: str, val: float, max_v: float, x0: float, bw: float, y: float, step: float) -> None:
        f = QFont(p.font())
        f.setPointSize(9)
        p.setFont(f)
        p.setPen(QColor(color_token(self._mode, "text_muted")))
        p.drawText(QRectF(18, y, x0 - 26, step), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, _fmt_label(feat, 22))
        track = QRectF(x0, y + (step - 8.0) / 2.0, bw, 8.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_token(self._mode, "surface_raised")))
        p.drawRoundedRect(track, 4.0, 4.0)
        fill_w = max(8.0, bw * (abs(val) / max_v))
        p.setBrush(QColor(color_token(self._mode, "primary")))
        p.drawRoundedRect(QRectF(track.left(), track.top(), fill_w, 8.0), 4.0, 4.0)
        self._bar_rects.append((QRectF(18, y, bw + x0 - 18, step), feat, val))

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        for rect, feat, val in self._bar_rects:
            if rect.contains(pos):
                QToolTip.showText(event.globalPosition().toPoint(), f"{feat}: {val:.4f}", self)
                return
        QToolTip.hideText()
        super().mouseMoveEvent(event)


class EvalScatterCard(QFrame):
    """Interactive scatter card for Predicted-vs-Actual or Residuals-vs-Predicted."""

    def __init__(self, title: str, caption: str, x_vals, y_vals, diagonal: bool, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._title = title
        self._caption = caption
        self._diagonal = diagonal
        self._xs = np.asarray(x_vals, dtype=float)
        self._ys = np.asarray(y_vals, dtype=float)
        mask = np.isfinite(self._xs) & np.isfinite(self._ys)
        self._xs, self._ys = self._xs[mask][:1200], self._ys[mask][:1200]
        self._pts: list[tuple[QPointF, float, float]] = []
        self.setObjectName("EvalPanelCard")
        self.setMouseTracking(True)
        self.setMinimumHeight(196)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_chrome(painter)
        self._pts = []
        if len(self._xs) == 0:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No data available.")
            return
        plot = QRectF(52.0, 44.0, max(60.0, self.width() - 72.0), max(60.0, self.height() - 92.0))
        xlo, xhi = self._range(self._xs)
        ylo, yhi = (xlo, xhi) if self._diagonal else self._sym_range(self._ys)
        if self._diagonal:
            ylo, yhi = min(xlo, float(self._ys.min())), max(xhi, float(self._ys.max()))
            xlo, xhi = ylo, yhi
        self._draw_axes_and_ref(painter, plot, xlo, xhi, ylo, yhi)
        self._draw_points(painter, plot, xlo, xhi, ylo, yhi)

    @staticmethod
    def _range(arr: np.ndarray) -> tuple[float, float]:
        lo, hi = float(arr.min()), float(arr.max())
        pad = (hi - lo) * 0.08 or 1.0
        return lo - pad * 0.4, hi + pad * 0.4

    @staticmethod
    def _sym_range(arr: np.ndarray) -> tuple[float, float]:
        lim = max(abs(float(arr.min())), abs(float(arr.max())), 1e-6) * 1.2
        return -lim, lim

    def _draw_chrome(self, painter: QPainter) -> None:
        hf = QFont(painter.font())
        hf.setPointSize(8)
        hf.setWeight(QFont.Weight.DemiBold)
        hf.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        painter.setFont(hf)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(18, 12, self.width() - 36, 18), Qt.AlignmentFlag.AlignVCenter, self._title)
        cf = QFont(painter.font())
        cf.setPointSize(8)
        cf.setWeight(QFont.Weight.Normal)
        cf.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.0)
        painter.setFont(cf)
        painter.drawText(QRectF(18, self.height() - 26, self.width() - 36, 18), Qt.AlignmentFlag.AlignCenter, self._caption)

    def _draw_axes_and_ref(self, p: QPainter, plot: QRectF, xlo: float, xhi: float, ylo: float, yhi: float) -> None:
        p.setPen(QPen(QColor(color_token(self._mode, "border_subtle")), 1.0))
        p.drawLine(plot.topLeft(), plot.bottomLeft())
        p.drawLine(plot.bottomLeft(), plot.bottomRight())
        tf = QFont(p.font())
        tf.setPointSize(8)
        p.setFont(tf)
        p.setPen(QColor(color_token(self._mode, "text_muted")))
        for tx in nice_ticks(xlo, xhi, 5):
            px = plot.left() + ((tx - xlo) / max(xhi - xlo, 1e-9)) * plot.width()
            p.drawText(QRectF(px - 22, plot.bottom() + 4, 44, 16), Qt.AlignmentFlag.AlignCenter, f"{tx:.2g}")
        for ty in ([0.0] if not self._diagonal else nice_ticks(ylo, yhi, 5)):
            py = plot.bottom() - ((ty - ylo) / max(yhi - ylo, 1e-9)) * plot.height()
            p.drawText(QRectF(6, py - 8, 40, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{ty:.2g}")
        ref_pen = QPen(QColor(color_token(self._mode, "border")), 1.2, Qt.PenStyle.DashLine)
        p.setPen(ref_pen)
        if self._diagonal:
            p.drawLine(plot.bottomLeft(), plot.topRight())
        else:
            zy = plot.bottom() - ((0.0 - ylo) / max(yhi - ylo, 1e-9)) * plot.height()
            p.drawLine(QPointF(plot.left(), zy), QPointF(plot.right(), zy))

    def _draw_points(self, p: QPainter, plot: QRectF, xlo: float, xhi: float, ylo: float, yhi: float) -> None:
        pri = color_token(self._mode, "primary")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qcolor(pri, 215))
        dx, dy = max(xhi - xlo, 1e-9), max(yhi - ylo, 1e-9)
        for xv, yv in zip(self._xs, self._ys):
            px = plot.left() + ((float(xv) - xlo) / dx) * plot.width()
            py = plot.bottom() - ((float(yv) - ylo) / dy) * plot.height()
            pt = QPointF(px, py)
            self._pts.append((pt, float(xv), float(yv)))
            p.drawEllipse(pt, 3.3, 3.3)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        best, best_d = None, 100.0
        for pt, xv, yv in self._pts:
            d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
            if d < 12.0 and d < best_d:
                best, best_d = (xv, yv), d
        if best is not None:
            tip = f"Actual: {best[0]:.4f}\nPredicted: {best[1]:.4f}" if self._diagonal else f"Predicted: {best[0]:.4f}\nResidual: {best[1]:.4f}"
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
            return
        QToolTip.hideText()
        super().mouseMoveEvent(event)
