"""Live AutoML slot checklist rows painted with vector check / spinner / queued icons."""

from __future__ import annotations

import re

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QWidget

from ml_studio.app.theme import ThemeMode, color_token

_STEP_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+?)\s+(?:—|-)\s+(.*)$")
_DONE_NAME_RE = re.compile(r"^(.+?)\s+(done|failed)(?:\s+\((.+)\))?$", re.I)


def parse_progress_slot(message: str) -> tuple[int, int, str, str, str] | None:
    """Parse '[i/n] Model — detail' or '[i/n] Model done — metrics' AutoML status lines."""
    m = _STEP_RE.match(message.strip())
    if not m:
        return None
    idx, total, lhs, detail = int(m.group(1)), int(m.group(2)), m.group(3).strip(), m.group(4).strip()
    dm = _DONE_NAME_RE.match(lhs)
    if dm:
        state = "done" if dm.group(2).lower() == "done" else "failed"
        return idx, total, dm.group(1).strip(), state, _format_metrics(detail)
    clean_detail = detail.replace("starting ", "").rstrip(".… ")
    return idx, total, lhs, "running", f"{clean_detail}..."


def _format_metrics(raw: str) -> str:
    return raw.replace("=", " ").replace(" (", " · ").replace(")", "").replace(" test ", " · test ")


class _StatusDotIcon(QWidget):
    """Paints check circle (done), rotating amber arc (running), or dashed ring (queued)."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._state = "queued"
        self._angle = 90
        self.setFixedSize(22, 22)

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def advance_spinner(self) -> None:
        if self._state == "running":
            self._angle = (self._angle - 28) % 360
            self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(2.0, 2.0, 18.0, 18.0)
        if self._state == "done":
            self._draw_done(painter, rect)
        elif self._state == "running":
            pen = QPen(QColor(color_token(self._mode, "warning")), 2.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(rect.adjusted(1, 1, -1, -1), self._angle * 16, 255 * 16)
        else:
            key = "danger" if self._state == "failed" else "border"
            pen = QPen(QColor(color_token(self._mode, key)), 1.4, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawEllipse(rect.adjusted(1, 1, -1, -1))

    def _draw_done(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, "primary")))
        painter.drawEllipse(rect)
        pen = QPen(QColor(color_token(self._mode, "on_primary")), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx, cy = rect.center().x(), rect.center().y()
        path = QPainterPath()
        path.moveTo(cx - 3.6, cy + 0.2)
        path.lineTo(cx - 1.0, cy + 2.8)
        path.lineTo(cx + 3.8, cy - 2.6)
        painter.drawPath(path)


class ModelSlotRow(QFrame):
    """Single model row inside the AutoML running progress modal."""

    def __init__(self, slot_num: int, total: int, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._slot_num = slot_num
        self._total = total
        self._build_ui()
        self.set_queued()

    def _build_ui(self) -> None:
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 12, 6)
        lay.setSpacing(10)
        self._icon = _StatusDotIcon(mode=self._mode)
        self._name_lbl = QLabel()
        self._detail_lbl = QLabel()
        mono = QFont("Consolas")
        mono.setPointSize(9)
        self._detail_lbl.setFont(mono)
        lay.addWidget(self._icon)
        lay.addWidget(self._name_lbl)
        lay.addStretch()
        lay.addWidget(self._detail_lbl)

    def set_queued(self) -> None:
        self._apply_row_style("", "text_muted", bold=False, detail_col="text_muted")
        self._icon.set_state("queued")
        self._name_lbl.setText(f"Model {self._slot_num} of {self._total}")
        self._detail_lbl.setText("queued")

    def update_status(self, model_name: str, state: str, detail: str) -> None:
        self._icon.set_state(state)
        self._name_lbl.setText(model_name)
        self._detail_lbl.setText(detail)
        if state == "running":
            self._apply_row_style("ProgressActiveRow", "text", bold=True, detail_col="warning")
        elif state == "failed":
            self._apply_row_style("", "danger", bold=True, detail_col="danger")
        else:
            self._apply_row_style("", "text", bold=True, detail_col="text_muted")

    def _apply_row_style(self, obj_name: str, name_key: str, bold: bool, detail_col: str) -> None:
        self.setObjectName(obj_name)
        if self.style() is not None:
            self.style().unpolish(self)
            self.style().polish(self)
        f = QFont()
        f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        self._name_lbl.setFont(f)
        self._name_lbl.setStyleSheet(f"color: {color_token(self._mode, name_key)}; background: transparent;")
        self._detail_lbl.setStyleSheet(f"color: {color_token(self._mode, detail_col)}; background: transparent;")

    def advance_spinner(self) -> None:
        self._icon.advance_spinner()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._icon.set_theme_mode(mode)
