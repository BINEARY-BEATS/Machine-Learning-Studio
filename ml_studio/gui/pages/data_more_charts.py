"""Interactive Scatter+Trendline and Quartiles+Outliers box-plot widgets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.data_charts_widgets import nice_ticks

_MAX_SCATTER_POINTS = 1500
_CLASS_TOKENS = ("primary", "warning", "info", "success", "danger")


class ScatterPlotWidget(QWidget):
    """Interactive X-vs-Y scatter plot with optional OLS trendline and hover inspection."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._xs = np.array([], dtype=float)
        self._ys = np.array([], dtype=float)
        self._cls: np.ndarray | None = None
        self._bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
        self._trend: tuple[float, float, float] | None = None  # slope, intercept, r
        self._show_trend = True
        self._screen_pts: list[tuple[float, float, str]] = []
        self._hover_idx: int = -1
        self.setMinimumHeight(230)
        self.setMouseTracking(True)

    def set_data(
        self,
        x_s: pd.Series | None,
        y_s: pd.Series | None,
        hue_s: pd.Series | None = None,
    ) -> str:
        """Bind series, downsample display points, and return correlation badge string."""
        self._hover_idx = -1
        if x_s is None or y_s is None:
            self._xs = self._ys = np.array([], dtype=float)
            self._trend = None
            self.update()
            return "r —"
        xv = pd.to_numeric(x_s, errors="coerce")
        yv = pd.to_numeric(y_s, errors="coerce")
        mask = xv.notna() & yv.notna()
        x_arr = xv[mask].to_numpy(dtype=float)
        y_arr = yv[mask].to_numpy(dtype=float)
        if len(x_arr) < 2:
            self._xs = x_arr
            self._ys = y_arr
            self._trend = None
            self.update()
            return "r —"
        self._compute_trend(x_arr, y_arr)
        self._bounds = (float(x_arr.min()), float(x_arr.max()), float(y_arr.min()), float(y_arr.max()))
        step = max(1, len(x_arr) // _MAX_SCATTER_POINTS)
        self._xs = x_arr[::step][:_MAX_SCATTER_POINTS]
        self._ys = y_arr[::step][:_MAX_SCATTER_POINTS]
        self._bind_hue(hue_s, mask, step)
        self.update()
        if self._trend is None:
            return "r —"
        r = self._trend[2]
        return f"r = {r:+.2f} · R² = {r * r:.2f}"

    def _compute_trend(self, x_arr: np.ndarray, y_arr: np.ndarray) -> None:
        if np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
            self._trend = None
            return
        r = float(np.corrcoef(x_arr, y_arr)[0, 1])
        slope, intercept = np.polyfit(x_arr, y_arr, 1)
        self._trend = (float(slope), float(intercept), r)

    def _bind_hue(self, hue_s: pd.Series | None, mask: pd.Series, step: int) -> None:
        self._cls = None
        if hue_s is None:
            return
        sub = hue_s[mask].iloc[::step][:_MAX_SCATTER_POINTS]
        if sub.nunique(dropna=True) <= 5:
            codes, _ = pd.factorize(sub)
            self._cls = codes

    def set_show_trend(self, show: bool) -> None:
        self._show_trend = bool(show)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        best_i, best_d = -1, 196.0  # 14px radius squared
        for i, (px, py, _lbl) in enumerate(self._screen_pts):
            d = (px - pos.x()) ** 2 + (py - pos.y()) ** 2
            if d < best_d:
                best_d, best_i = d, i
        if best_i != self._hover_idx:
            self._hover_idx = best_i
            self.setToolTip(self._screen_pts[best_i][2] if best_i >= 0 else "")
            self.update()

    def leaveEvent(self, event) -> None:
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._screen_pts.clear()
        if len(self._xs) == 0:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Need numeric X and Y columns")
            return
        area = QRectF(46.0, 14.0, max(40.0, self.width() - 62.0), max(40.0, self.height() - 44.0))
        self._draw_axes(painter, area)
        self._draw_points(painter, area)
        if self._show_trend and self._trend is not None:
            self._draw_trendline(painter, area)
        self._draw_hover(painter, area)

    def _to_px(self, area: QRectF, x: float, y: float) -> tuple[float, float]:
        x0, x1, y0, y1 = self._bounds
        dx = (x1 - x0) if x1 > x0 else 1.0
        dy = (y1 - y0) if y1 > y0 else 1.0
        px = area.left() + ((x - x0) / dx) * area.width()
        py = area.bottom() - ((y - y0) / dy) * area.height()
        return px, py

    def _draw_axes(self, painter: QPainter, area: QRectF) -> None:
        x0, x1, y0, y1 = self._bounds
        painter.setPen(QColor(color_token(self._mode, "border_subtle")))
        painter.drawLine(QPointF(area.left(), area.bottom()), QPointF(area.right(), area.bottom()))
        painter.drawLine(QPointF(area.left(), area.top()), QPointF(area.left(), area.bottom()))
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.setFont(QFont(self.font().family(), 8))
        for t in nice_ticks(x0, x1, 4):
            px, _ = self._to_px(area, t, y0)
            x_box = QRectF(max(area.left(), px - 20), area.bottom() + 5, 42, 16)
            painter.drawText(x_box, Qt.AlignmentFlag.AlignCenter, f"{t:g}")
        for t in nice_ticks(y0, y1, 4):
            _, py = self._to_px(area, x0, t)
            y_box = QRectF(2, min(area.bottom() - 14, max(area.top(), py - 8)), 38, 16)
            painter.drawText(y_box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{t:g}")

    def _draw_points(self, painter: QPainter, area: QRectF) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        base = QColor(color_token(self._mode, "primary"))
        base.setAlpha(135)
        for i, (xv, yv) in enumerate(zip(self._xs, self._ys)):
            px, py = self._to_px(area, float(xv), float(yv))
            if self._cls is not None:
                c = QColor(color_token(self._mode, _CLASS_TOKENS[int(self._cls[i]) % len(_CLASS_TOKENS)]))
                c.setAlpha(175)
                painter.setBrush(c)
            else:
                painter.setBrush(base)
            painter.drawEllipse(QPointF(px, py), 2.8, 2.8)
            self._screen_pts.append((px, py, f"({xv:.4g}, {yv:.4g})"))

    def _draw_trendline(self, painter: QPainter, area: QRectF) -> None:
        slope, intercept, _ = self._trend  # type: ignore[misc]
        x0, x1, y0, y1 = self._bounds
        if x1 <= x0:
            return
        ya = max(y0, min(y1, slope * x0 + intercept))
        yb = max(y0, min(y1, slope * x1 + intercept))
        p1 = QPointF(*self._to_px(area, x0, ya))
        p2 = QPointF(*self._to_px(area, x1, yb))
        painter.setPen(QPen(QColor(color_token(self._mode, "warning")), 1.8, Qt.PenStyle.DashLine))
        painter.drawLine(p1, p2)

    def _draw_hover(self, painter: QPainter, area: QRectF) -> None:
        if not (0 <= self._hover_idx < len(self._screen_pts)):
            return
        px, py, txt = self._screen_pts[self._hover_idx]
        painter.setPen(QPen(QColor(color_token(self._mode, "text")), 1.5))
        painter.setBrush(QColor(color_token(self._mode, "primary")))
        painter.drawEllipse(QPointF(px, py), 4.8, 4.8)
        w = painter.fontMetrics().horizontalAdvance(txt) + 16
        box = QRectF(area.right() - w, area.top() + 2, w, 20)
        painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.0))
        painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
        painter.drawRoundedRect(box, 5.0, 5.0)
        painter.setPen(QColor(color_token(self._mode, "text")))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, txt)


class BoxOutlierWidget(QWidget):
    """Horizontal quartile box-and-whisker + outlier dot plots across numeric columns."""

    column_clicked = pyqtSignal(str)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._rows: list[dict] = []
        self._hit_rects: list[tuple[QRectF, str, str]] = []
        self._hover_idx: int = -1
        self.setMinimumHeight(240)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_dataframe(self, df: pd.DataFrame | None, col_filter: str | None = None) -> None:
        self._hover_idx = -1
        self._rows.clear()
        if df is None or df.empty:
            self.setMinimumHeight(240)
            self.update()
            return
        cols = [col_filter] if col_filter and col_filter in df.columns else list(df.select_dtypes(include="number").columns)[:8]
        for col in cols:
            stat = self._summarize_box(str(col), df[col])
            if stat is not None:
                self._rows.append(stat)
        self.setMinimumHeight(max(220, len(self._rows) * 32 + 16))
        self.update()

    def _summarize_box(self, name: str, series: pd.Series) -> dict | None:
        arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
        if len(arr) < 2:
            return None
        lo, hi = float(arr.min()), float(arr.max())
        span = hi - lo if hi > lo else 1.0
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        iqr = float(q75 - q25)
        w_lo = max(lo, float(q25 - 1.5 * iqr))
        w_hi = min(hi, float(q75 + 1.5 * iqr))
        outliers = arr[(arr < w_lo) | (arr > w_hi)]
        out_norm = [((float(v) - lo) / span) for v in outliers[:: max(1, len(outliers) // 25)][:25]]
        tip = f"{name}: min {lo:.3g} | Q25 {q25:.3g} | med {med:.3g} | Q75 {q75:.3g} | max {hi:.3g} · {len(outliers):,} outliers"
        return {
            "name": name,
            "n_out": len(outliers),
            "tip": tip,
            "q25": (float(q25) - lo) / span,
            "med": (float(med) - lo) / span,
            "q75": (float(q75) - lo) / span,
            "w_lo": (w_lo - lo) / span,
            "w_hi": (w_hi - lo) / span,
            "outliers": out_norm,
        }

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        hit = next((i for i, (r, _, _) in enumerate(self._hit_rects) if r.contains(pos)), -1)
        if hit != self._hover_idx:
            self._hover_idx = hit
            self.setToolTip(self._hit_rects[hit][2] if hit >= 0 else "")
            self.update()

    def leaveEvent(self, event) -> None:
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and 0 <= self._hover_idx < len(self._hit_rects):
            self.column_clicked.emit(self._hit_rects[self._hover_idx][1])
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._hit_rects.clear()
        if not self._rows:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No numeric box-plot data")
            return
        row_h = max(24.0, (self.height() - 12.0) / len(self._rows))
        for i, item in enumerate(self._rows):
            r = QRectF(4.0, 6.0 + i * row_h, max(60.0, self.width() - 8.0), row_h)
            self._draw_box_row(painter, r, item, hovered=(i == self._hover_idx))
            self._hit_rects.append((r, item["name"], item["tip"]))

    def _draw_box_row(self, painter: QPainter, rect: QRectF, item: dict, *, hovered: bool) -> None:
        if hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
            painter.drawRoundedRect(rect.adjusted(0, 1, 0, -1), 5.0, 5.0)
        lbl_w, out_w = 104.0, 48.0
        track = QRectF(rect.left() + lbl_w + 8, rect.top(), max(40.0, rect.width() - lbl_w - out_w - 16), rect.height())
        self._paint_row_text(painter, rect, item, lbl_w, out_w, hovered)
        cy = track.center().y()
        x = lambda frac: track.left() + frac * track.width()
        painter.setPen(QPen(QColor(color_token(self._mode, "text_muted")), 1.2))
        painter.drawLine(QPointF(x(item["w_lo"]), cy), QPointF(x(item["w_hi"]), cy))
        bx = QRectF(x(item["q25"]), cy - 6.0, max(4.0, x(item["q75"]) - x(item["q25"])), 12.0)
        fill = QColor(color_token(self._mode, "primary"))
        fill.setAlpha(60 if not hovered else 100)
        painter.setPen(QPen(QColor(color_token(self._mode, "primary")), 1.3))
        painter.setBrush(fill)
        painter.drawRoundedRect(bx, 3.0, 3.0)
        painter.setPen(QPen(QColor(color_token(self._mode, "text")), 1.8))
        painter.drawLine(QPointF(x(item["med"]), cy - 6.0), QPointF(x(item["med"]), cy + 6.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, "warning")))
        for of in item["outliers"]:
            painter.drawEllipse(QPointF(x(of), cy), 2.3, 2.3)

    def _paint_row_text(self, painter: QPainter, rect: QRectF, item: dict, lbl_w: float, out_w: float, hovered: bool) -> None:
        fm = painter.fontMetrics()
        painter.setPen(QColor(color_token(self._mode, "primary" if hovered else "text")))
        painter.setFont(QFont(self.font().family(), 8, QFont.Weight.DemiBold if hovered else QFont.Weight.Normal))
        elided = fm.elidedText(item["name"], Qt.TextElideMode.ElideRight, int(lbl_w - 6))
        painter.drawText(QRectF(rect.left() + 6, rect.top(), lbl_w - 6, rect.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
        painter.setPen(QColor(color_token(self._mode, "warning" if item["n_out"] else "text_muted")))
        out_txt = f"{item['n_out']} out" if item["n_out"] else "clean"
        painter.drawText(QRectF(rect.right() - out_w, rect.top(), out_w - 6, rect.height()), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, out_txt)
