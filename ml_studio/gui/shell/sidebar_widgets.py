"""Custom Sidebar button, run-state bar, and collapsed hover popover."""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.shell.sidebar_icons import draw_nav_icon
from ml_studio.gui.widgets.circular_gauge import StatusDotWidget


class SidebarHoverPopover(QFrame):
    """Floating label card anchored beside a collapsed sidebar button."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SidebarHoverPopover")
        self.setWindowFlags(
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 8, 14, 8)
        col.setSpacing(2)
        self._title = QLabel("")
        self._title.setObjectName("SidebarHoverTitle")
        self._sub = QLabel("")
        self._sub.setObjectName("SidebarHoverSub")
        col.addWidget(self._title)
        col.addWidget(self._sub)

    def show_for(self, anchor: QWidget, title: str, subtitle: str) -> None:
        self._title.setText(title)
        self._sub.setText(subtitle)
        self._sub.setVisible(bool(subtitle))
        self.adjustSize()
        pos = anchor.mapToGlobal(QPoint(anchor.width() + 4, 0))
        y = pos.y() + max(0, (anchor.height() - self.height()) // 2)
        self.move(pos.x(), y)
        self.show()
        self.raise_()


class SidebarRunPill(QFrame):
    """Ready/Idle status strip that shrinks to a centered indicator dot."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._collapsed = False
        self._state = "idle"
        self.setObjectName("SidebarStatusBar")
        self.setProperty("collapsed", "false")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(8)
        self._dot = StatusDotWidget(active=True, diameter=8, mode=mode)
        self._primary = QLabel("Ready")
        self._primary.setObjectName("SidebarStatusText")
        self._secondary = QLabel("Idle")
        self._secondary.setObjectName("SidebarStatusSub")
        self._row = row
        row.addWidget(self._dot)
        row.addWidget(self._primary)
        row.addStretch(1)
        row.addWidget(self._secondary)
        self.set_run_state("idle")

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._dot.set_theme_mode(mode)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self._primary.setVisible(not collapsed)
        self._secondary.setVisible(not collapsed)
        self._row.setAlignment(Qt.AlignmentFlag.AlignCenter if collapsed else Qt.AlignmentFlag.AlignVCenter)
        self.setProperty("collapsed", "true" if collapsed else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def set_run_state(self, state: str) -> None:
        self._state = state
        mapping = {
            "idle": ("Ready", "Idle", "primary"),
            "ready": ("Ready", "Idle", "primary"),
            "profiling": ("Profiling", "Busy", "info"),
            "training": ("Training", "Busy", "warning"),
            "failed": ("Failed", "Error", "danger"),
        }
        left, right, token = mapping.get(state, (state.title(), "", "primary"))
        self._primary.setText(left)
        self._secondary.setText(right)
        self._dot.set_token(token)


class SidebarNavItemButton(QPushButton):
    """Nav item button painting glowing active indicator, icons, and badges."""

    hover_changed = pyqtSignal(str, bool)

    def __init__(self, key: str, label: str, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(label, parent)
        self.key = key
        self._label_text = label
        self._hover_sub = ""
        self._mode = mode
        self._collapsed = False
        self._active = False
        self._hovered = False
        self._badge_kind = ""  # "", "done", "count"
        self._badge_text = ""
        self.setObjectName("NavButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setFixedHeight(35)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = active
        self.setProperty("active", "true" if active else "false")
        self.update()

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self._hovered = False
        self.setText("" if collapsed else self._label_text)
        self.setFixedHeight(42 if collapsed else 35)
        self.update()

    def set_badge(self, kind: str, text: str = "", hover_sub: str = "") -> None:
        self._badge_kind = kind
        self._badge_text = text
        self._hover_sub = hover_sub
        self.update()

    def hover_subtitle(self) -> str:
        return self._hover_sub

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.hover_changed.emit(self.key, True)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.hover_changed.emit(self.key, False)
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._collapsed:
            self._paint_collapsed(painter)
        else:
            self._paint_expanded(painter)

    def _paint_expanded(self, painter: QPainter) -> None:
        box = QRectF(10, 1, self.width() - 20, self.height() - 2)
        if self._active:
            bar = QRectF(0, (self.height() - 18) / 2, 3.0, 18.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color_token(self._mode, "primary")))
            painter.drawRoundedRect(bar, 1.5, 1.5)
        self._draw_box_bg(painter, box, 9.0)
        icon_tok = "primary" if self._active else ("text" if self._hovered else "text_muted")
        icon = draw_nav_icon(self.key, color_token(self._mode, icon_tok), 17)
        icon.paint(painter, int(box.left()) + 12, int((self.height() - 17) / 2), 17, 17)
        self._draw_expanded_label(painter, box)
        if self._badge_kind:
            self._draw_expanded_badge(painter, box)

    def _draw_expanded_label(self, painter: QPainter, box: QRectF) -> None:
        txt_tok = "primary" if self._active else "text"
        painter.setPen(QColor(color_token(self._mode, txt_tok)))
        font = QFont(self.font())
        font.setPointSize(10)
        font.setWeight(QFont.Weight.DemiBold if self._active else QFont.Weight.Medium)
        painter.setFont(font)
        right_pad = 36 if self._badge_kind else 12
        rect = QRectF(box.left() + 40, 0, box.width() - 40 - right_pad, self.height())
        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._label_text)

    def _draw_expanded_badge(self, painter: QPainter, box: QRectF) -> None:
        cx, cy = box.right() - 20, self.height() / 2.0
        rect = QRectF(cx - 10, cy - 10, 20, 20)
        if self._badge_kind == "done":
            bg = QColor(color_token(self._mode, "primary"))
            bg.setAlpha(38)
            bd = QColor(color_token(self._mode, "primary"))
            bd.setAlpha(110)
            painter.setPen(QPen(bd, 1.0))
            painter.setBrush(bg)
            painter.drawEllipse(rect)
            self._paint_check(painter, rect, color_token(self._mode, "primary"))
            return
        painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.0))
        painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
        painter.drawEllipse(rect)
        painter.setPen(QColor(color_token(self._mode, "text")))
        f = QFont(self.font())
        f.setPointSize(9)
        f.setBold(True)
        painter.setFont(f)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._badge_text)

    def _paint_collapsed(self, painter: QPainter) -> None:
        w, h = 42.0, 40.0
        tile = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        self._draw_box_bg(painter, tile, 10.0)
        icon_tok = "primary" if self._active else ("text" if self._hovered else "text_muted")
        icon = draw_nav_icon(self.key, color_token(self._mode, icon_tok), 18)
        icon.paint(painter, int(tile.center().x() - 9), int(tile.center().y() - 9), 18, 18)
        if self._badge_kind == "count" and self._badge_text not in ("", "0"):
            self._draw_corner_badge(painter, tile)

    def _draw_corner_badge(self, painter: QPainter, tile: QRectF) -> None:
        b = QRectF(tile.right() - 11, tile.top() - 1, 16, 16)
        highlight = self._hovered and self._badge_kind == "count"
        if highlight:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color_token(self._mode, "primary")))
            painter.drawEllipse(b)
            painter.setPen(QColor(color_token(self._mode, "on_primary")))
        elif self._badge_kind == "done":
            bg = QColor(color_token(self._mode, "surface_raised"))
            painter.setPen(QPen(QColor(color_token(self._mode, "primary")), 1.1))
            painter.setBrush(bg)
            painter.drawEllipse(b)
            self._paint_check(painter, b, color_token(self._mode, "primary"))
            return
        else:
            painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.0))
            painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
            painter.drawEllipse(b)
            painter.setPen(QColor(color_token(self._mode, "text")))
        f = QFont(self.font())
        f.setPointSize(8)
        f.setBold(True)
        painter.setFont(f)
        painter.drawText(b, Qt.AlignmentFlag.AlignCenter, self._badge_text)

    def _draw_box_bg(self, painter: QPainter, rect: QRectF, radius: float) -> None:
        if self._active:
            c1 = QColor(color_token(self._mode, "primary"))
            c2 = QColor(c1)
            c1.setAlpha(42)
            c2.setAlpha(14)
            grad = QLinearGradient(rect.topLeft(), rect.topRight())
            grad.setColorAt(0.0, c1)
            grad.setColorAt(1.0, c2)
            bd = QColor(color_token(self._mode, "primary"))
            bd.setAlpha(120)
            painter.setPen(QPen(bd, 1.1))
            painter.setBrush(grad)
            painter.drawRoundedRect(rect, radius, radius)
        elif self._hovered:
            painter.setPen(QPen(QColor(color_token(self._mode, "border")), 1.0))
            painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
            painter.drawRoundedRect(rect, radius, radius)

    @staticmethod
    def _paint_check(painter: QPainter, rect: QRectF, color_hex: str) -> None:
        pen = QPen(QColor(color_hex), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QPainterPath()
        path.moveTo(rect.left() + rect.width() * 0.28, rect.top() + rect.height() * 0.53)
        path.lineTo(rect.left() + rect.width() * 0.44, rect.top() + rect.height() * 0.68)
        path.lineTo(rect.left() + rect.width() * 0.72, rect.top() + rect.height() * 0.34)
        painter.drawPath(path)
