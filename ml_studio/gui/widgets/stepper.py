"""Circular numbered step indicator track with connecting progress lines."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

from ml_studio.app.theme import ThemeMode, color_token


def _qcolor(hex_str: str, alpha: int = 255) -> QColor:
    c = QColor(hex_str)
    c.setAlpha(alpha)
    return c


class _StepNode(QPushButton):
    """Clickable step circle (check/number) + text label."""

    def __init__(self, index: int, label: str, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(label, parent)
        self._index = index
        self._label = label
        self._mode = mode
        self._state = "pending"
        self.setObjectName("StepButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(34)

    def set_state(self, state: str) -> None:
        self._state = state
        self.setProperty("stepState", state)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(34 + fm.horizontalAdvance(self._label) + 12, 34)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        circle = QRectF(4.0, (self.height() - 24.0) / 2.0, 24.0, 24.0)
        self._paint_circle(painter, circle)
        self._paint_label(painter, circle)

    def _paint_circle(self, painter: QPainter, circle: QRectF) -> None:
        primary = color_token(self._mode, "primary")
        if self._state == "done":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(primary))
            painter.drawEllipse(circle)
            self._paint_check(painter, circle)
            return
        if self._state == "active":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_qcolor(primary, 42))
            painter.drawEllipse(circle.adjusted(-2.5, -2.5, 2.5, 2.5))
            painter.setBrush(_qcolor(primary, 26))
            painter.setPen(QPen(QColor(primary), 1.8))
            painter.drawEllipse(circle)
            self._paint_number(painter, circle, primary, bold=True)
            return
        painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
        painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.2))
        painter.drawEllipse(circle)
        self._paint_number(painter, circle, color_token(self._mode, "text_muted"), bold=False)

    def _paint_check(self, painter: QPainter, circle: QRectF) -> None:
        pen = QPen(QColor(color_token(self._mode, "on_primary")), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx, cy = circle.center().x(), circle.center().y()
        path = QPainterPath()
        path.moveTo(cx - 4.2, cy + 0.2)
        path.lineTo(cx - 1.2, cy + 3.4)
        path.lineTo(cx + 4.5, cy - 3.0)
        painter.drawPath(path)

    def _paint_number(self, painter: QPainter, circle: QRectF, hex_col: str, bold: bool) -> None:
        font = QFont(painter.font())
        font.setPointSize(9)
        font.setWeight(QFont.Weight.Bold if bold else QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(hex_col))
        painter.drawText(circle, Qt.AlignmentFlag.AlignCenter, str(self._index + 1))

    def _paint_label(self, painter: QPainter, circle: QRectF) -> None:
        font = QFont(painter.font())
        font.setPointSize(9)
        font.setWeight(QFont.Weight.DemiBold if self._state in ("active", "done") else QFont.Weight.Medium)
        painter.setFont(font)
        key = "text" if self._state in ("active", "done") else "text_muted"
        painter.setPen(QColor(color_token(self._mode, key)))
        text_rect = QRectF(circle.right() + 8.0, 0.0, self.width() - circle.right() - 10.0, float(self.height()))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._label)


class _StepConnector(QWidget):
    """Connecting horizontal line between adjacent step nodes."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._completed = False
        self.setFixedHeight(34)
        self.setMinimumWidth(24)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_completed(self, done: bool) -> None:
        self._completed = done
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        key = "primary" if self._completed else "border"
        painter.setPen(QPen(QColor(color_token(self._mode, key)), 1.6))
        y = self.height() / 2.0
        painter.drawLine(QPointF(2.0, y), QPointF(self.width() - 2.0, y))


class Stepper(QWidget):
    """Horizontal stepper track showing Task -> Data -> Model -> Tune -> Run."""

    step_clicked = pyqtSignal(int)

    def __init__(self, steps: list[str], parent: QWidget | None = None, mode: ThemeMode = ThemeMode.DARK) -> None:
        super().__init__(parent)
        self._steps = list(steps)
        self._current = 0
        self._mode = mode
        self._buttons: list[_StepNode] = []
        self._connectors: list[_StepConnector] = []
        self._build_ui()
        self.set_current(0)

    def _build_ui(self) -> None:
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(6)
        for index, step in enumerate(self._steps):
            btn = _StepNode(index, step, mode=self._mode)
            btn.clicked.connect(lambda _ok=False, i=index: self.step_clicked.emit(i))
            self._buttons.append(btn)
            lay.addWidget(btn)
            if index < len(self._steps) - 1:
                conn = _StepConnector(mode=self._mode)
                self._connectors.append(conn)
                lay.addWidget(conn, stretch=1)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        for btn in self._buttons:
            btn.set_theme_mode(mode)
        for conn in self._connectors:
            conn.set_theme_mode(mode)

    def set_current(self, index: int) -> None:
        self._current = max(0, min(index, len(self._steps) - 1))
        for i, btn in enumerate(self._buttons):
            state = "done" if i < self._current else ("active" if i == self._current else "pending")
            btn.set_state(state)
        for i, conn in enumerate(self._connectors):
            conn.set_completed(i < self._current)

    def current_index(self) -> int:
        return self._current

    def step_count(self) -> int:
        return len(self._steps)
