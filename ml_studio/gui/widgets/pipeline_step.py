"""Interactive card widget representing a single preprocessing pipeline step."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.transforms.registry import list_all as list_transforms

_CATEGORY_CACHE: dict[str, str] | None = None


def _transform_category(name: str) -> str:
    global _CATEGORY_CACHE
    if _CATEGORY_CACHE is None:
        _CATEGORY_CACHE = {t["name"]: str(t["category"]) for t in list_transforms()}
    return _CATEGORY_CACHE.get(name, "transform")


class ToggleSwitch(QCheckBox):
    """Pill toggle switch subclassing QCheckBox for seamless Qt signal compatibility."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(36, 20)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def sizeHint(self) -> QSize:
        return QSize(36, 20)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        checked = self.isChecked()
        track_key = "primary" if checked else "surface_raised"
        painter.setPen(QColor(color_token(self._mode, "primary" if checked else "border")))
        painter.setBrush(QColor(color_token(self._mode, track_key)))
        painter.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), 9.5, 9.5)
        thumb_key = "on_primary" if checked else "text_muted"
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, thumb_key)))
        tx = self.width() - 17.0 if checked else 3.0
        painter.drawEllipse(QRectF(tx, 3.0, 14.0, 14.0))


class DragGripWidget(QWidget):
    """Subtle 2x3 dot grip indicating draggable pipeline steps."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setFixedSize(12, 20)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        c = QColor(color_token(self._mode, "text_muted"))
        c.setAlpha(150)
        painter.setBrush(c)
        for row in range(3):
            for col in range(2):
                painter.drawEllipse(QRectF(2.0 + col * 5.0, 3.0 + row * 5.0, 2.2, 2.2))


class StepActionBtn(QPushButton):
    """Lightweight flat button preserving .button() API for step controls."""

    def __init__(self, label: str, tooltip: str, parent=None) -> None:
        super().__init__(label, parent)
        self.setObjectName("PipelineStepIconBtn")
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def button(self) -> StepActionBtn:
        return self


def _format_param_chips(params: dict) -> list[str]:
    chips: list[str] = []
    if not params:
        return ["default settings"]
    if "columns" in params:
        cols = params.get("columns") or []
        label = "columns: all" if not cols else f"columns: {', '.join(cols[:2])}" + (f" +{len(cols) - 2}" if len(cols) > 2 else "")
        chips.append(label)
    for key, val in params.items():
        if key == "columns":
            continue
        if isinstance(val, list):
            val_str = f"[{len(val)} items]"
        else:
            val_str = str(val)
        chips.append(f"{key} {val_str}")
        if len(chips) >= 4:
            break
    return chips or ["default settings"]


class PipelineStepWidget(QFrame):
    """Dark step card with grip, toggle switch, category badge, param chips, and controls."""

    move_up_requested = pyqtSignal()
    move_down_requested = pyqtSignal()
    edit_requested = pyqtSignal()
    delete_requested = pyqtSignal()
    toggle_requested = pyqtSignal(bool)

    def __init__(
        self,
        step,
        index: int,
        total_steps: int,
        parent=None,
        mode: ThemeMode = ThemeMode.DARK,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStepCard")
        self.index = index
        self.step = step
        self._mode = mode
        is_first = index <= 0
        is_last = index >= total_steps - 1
        self._build_ui(step, is_first, is_last)

    def _build_ui(self, step, is_first: bool, is_last: bool) -> None:
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        self._grip = DragGripWidget(mode=self._mode)
        self._enabled = ToggleSwitch(mode=self._mode)
        self._enabled.setChecked(bool(getattr(step, "enabled", True)))
        self._enabled.toggled.connect(self.toggle_requested.emit)

        lay.addWidget(self._grip, alignment=Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self._enabled, alignment=Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(self._build_info_col(step), stretch=1)
        lay.addLayout(self._build_actions(is_first, is_last))

    def _build_info_col(self, step) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(6)
        col.setContentsMargins(2, 0, 0, 0)

        step_name = str(getattr(step, "name", None) or type(step).__name__)
        step_enabled = bool(getattr(step, "enabled", True))
        step_params = dict(getattr(step, "params", {}) or {})

        top = QHBoxLayout()
        top.setSpacing(8)
        name_lbl = QLabel(step_name)
        font = QFont()
        font.setPointSize(10)
        font.setWeight(QFont.Weight.Bold)
        name_lbl.setFont(font)
        if not step_enabled:
            name_lbl.setProperty("muted", "true")
        cat_lbl = QLabel(_transform_category(step_name))
        cat_lbl.setObjectName("StepCategoryChip")
        top.addWidget(name_lbl)
        top.addWidget(cat_lbl)
        top.addStretch()

        chips = QHBoxLayout()
        chips.setSpacing(6)
        for text in _format_param_chips(step_params):
            chip = QLabel(text)
            chip.setObjectName("StepParamChip")
            chips.addWidget(chip)
        chips.addStretch()

        col.addLayout(top)
        col.addLayout(chips)
        return col

    def _build_actions(self, is_first: bool, is_last: bool) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        self._up_btn = StepActionBtn("↑", "Move step up")
        self._up_btn.setEnabled(not is_first)
        self._up_btn.clicked.connect(self.move_up_requested.emit)

        self._down_btn = StepActionBtn("↓", "Move step down")
        self._down_btn.setEnabled(not is_last)
        self._down_btn.clicked.connect(self.move_down_requested.emit)

        self._edit_btn = StepActionBtn("Edit", "Configure step")
        self._edit_btn.clicked.connect(self.edit_requested.emit)

        self._delete_btn = StepActionBtn("×", "Remove step")
        self._delete_btn.clicked.connect(self.delete_requested.emit)

        for btn in (self._up_btn, self._down_btn, self._edit_btn, self._delete_btn):
            row.addWidget(btn)
        return row

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._grip.set_theme_mode(mode)
        self._enabled.set_theme_mode(mode)
