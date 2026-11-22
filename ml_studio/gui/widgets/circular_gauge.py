"""Custom QPainter widgets for Home screen cards and telemetry gauges."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from ml_studio.app.theme import ThemeMode, color_token


class StatusDotWidget(QWidget):
    """Crisp circular indicator dot used in privacy notice and timeline rows."""

    def __init__(
        self,
        *,
        active: bool = True,
        diameter: int = 8,
        mode: ThemeMode = ThemeMode.DARK,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._active = active
        self._token_override: str | None = None
        self._diameter = diameter
        self._mode = mode
        self.setFixedSize(diameter + 4, diameter + 4)

    def set_active(self, active: bool) -> None:
        self._active = active
        self._token_override = None
        self.update()

    def set_token(self, token: str) -> None:
        self._token_override = token
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        token = self._token_override or ("primary" if self._active else "text_disabled")
        color = QColor(color_token(self._mode, token))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        d = self._diameter
        x = (self.width() - d) / 2
        y = (self.height() - d) / 2
        painter.drawEllipse(QRectF(x, y, d, d))


class StageCheckBadge(QWidget):
    """Small circular teal checkmark badge on completed pipeline stages."""

    def __init__(
        self,
        *,
        checked: bool = True,
        size: int = 20,
        mode: ThemeMode = ThemeMode.DARK,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._checked = checked
        self._mode = mode
        self.setFixedSize(size, size)

    def set_checked(self, checked: bool) -> None:
        self._checked = checked
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(1.5, 1.5, self.width() - 3, self.height() - 3)
        if not self._checked:
            painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(rect)
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, "primary")))
        painter.drawEllipse(rect)
        pen = QPen(QColor(color_token(self._mode, "on_primary")), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        w, h = self.width(), self.height()
        path = QPainterPath()
        path.moveTo(w * 0.29, h * 0.52)
        path.lineTo(w * 0.44, h * 0.67)
        path.lineTo(w * 0.72, h * 0.35)
        painter.drawPath(path)


class ColumnSquaresWidget(QWidget):
    """Mini horizontal row of squares representing feature and target columns."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._roles: list[str] = []
        self._mode = mode
        self.setFixedHeight(20)

    def set_columns(self, roles: list[str]) -> None:
        self._roles = list(roles)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        if not self._roles:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fit = max(1, (self.width() + 3) // 15)
        if len(self._roles) <= fit:
            self._draw_squares(painter, self._roles, 0)
            return
        max_boxes = max(1, (self.width() - 26) // 15)
        display = self._roles[:max_boxes]
        if "target" in self._roles and "target" not in display and display:
            display[-1] = "target"
        self._draw_squares(painter, display, len(self._roles) - len(display))

    def _draw_squares(self, painter: QPainter, roles: list[str], extra: int) -> None:
        sq, gap, y = 12, 3, (self.height() - 12) / 2
        painter.setPen(Qt.PenStyle.NoPen)
        for i, role in enumerate(roles):
            token = "primary" if role == "target" else ("border" if role == "feature" else "surface_raised")
            painter.setBrush(QColor(color_token(self._mode, token)))
            painter.drawRoundedRect(QRectF(i * (sq + gap), y, sq, sq), 3.0, 3.0)
        if extra > 0:
            x = len(roles) * (sq + gap) + 2
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            font = QFont(self.font())
            font.setPointSize(9)
            painter.setFont(font)
            painter.drawText(QRectF(x, 0, self.width() - x, self.height()), Qt.AlignmentFlag.AlignVCenter, f"+{extra}")


class CircularMetricGauge(QWidget):
    """Antialiased circular progress donut displaying primary metric and sublabel."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fraction = 0.0
        self._value_text = "—"
        self._sub_text = "—"
        self._accent_token = "primary"
        self._mode = mode
        self.setFixedSize(94, 94)

    def set_metric(
        self,
        *,
        value_text: str,
        sub_text: str,
        fraction: float,
        accent_token: str = "primary",
    ) -> None:
        self._value_text = value_text
        self._sub_text = sub_text
        self._fraction = max(0.0, min(1.0, float(fraction)))
        self._accent_token = accent_token
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        margin, stroke = 7.0, 7.0
        rect = QRectF(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin)
        track_pen = QPen(QColor(color_token(self._mode, "surface_raised")), stroke)
        track_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(track_pen)
        painter.drawArc(rect, 0, 360 * 16)
        if self._fraction > 0.0:
            arc_pen = QPen(QColor(color_token(self._mode, self._accent_token)), stroke)
            arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arc_pen)
            painter.drawArc(rect, 90 * 16, -int(round(self._fraction * 360 * 16)))
        self._draw_center_text(painter, rect)

    def _draw_center_text(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QColor(color_token(self._mode, "text")))
        val_font = QFont(self.font())
        val_font.setPointSize(13)
        val_font.setBold(True)
        painter.setFont(val_font)
        val_rect = QRectF(rect.x(), rect.y() + 17, rect.width(), 26)
        painter.drawText(val_rect, Qt.AlignmentFlag.AlignCenter, self._value_text)

        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        sub_font = QFont(self.font())
        sub_font.setPointSize(9)
        painter.setFont(sub_font)
        sub_rect = QRectF(rect.x(), rect.y() + 44, rect.width(), 18)
        painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, self._sub_text)
