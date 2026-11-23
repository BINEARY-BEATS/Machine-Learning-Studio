"""Live setup sidebar (Steps 1-4) and Ready-to-train summary grid (Step 5)."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_SETUP_KEYS: list[tuple[str, str, int]] = [
    ("task", "Task", 0),
    ("dataset", "Dataset", 0),
    ("target", "Target", 1),
    ("features", "Features", 1),
    ("prepare", "Prepare", 1),
    ("model", "Model", 2),
    ("tuning", "Tuning", 3),
    ("split", "Split / CV", 2),
]


class TrainSetupSidebar(QFrame):
    """Right-hand live configuration summary shown on wizard steps 1-4."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("TrainSetupSidebar")
        self.setFixedWidth(258)
        self._val_labels: dict[str, QLabel] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(6)

        eyebrow = QLabel("YOUR SETUP")
        eyebrow.setObjectName("TrainEyebrow")
        lay.addWidget(eyebrow)
        lay.addSpacing(2)

        for key, label, _min_step in _SETUP_KEYS:
            lay.addWidget(self._make_row(key, label))

        note = QLabel("Updates as you go, so you never lose track of your choices.")
        note.setProperty("muted", "true")
        note.setWordWrap(True)
        lay.addSpacing(6)
        lay.addWidget(note)
        lay.addStretch(1)

    def _make_row(self, key: str, title: str) -> QFrame:
        row = QFrame()
        row.setObjectName("TrainSetupRow")
        hb = QHBoxLayout(row)
        hb.setContentsMargins(0, 8, 0, 8)
        hb.setSpacing(8)
        k_lbl = QLabel(title)
        k_lbl.setObjectName("TrainSetupKey")
        v_lbl = QLabel("—")
        v_lbl.setObjectName("TrainSetupVal")
        v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        v_lbl.setWordWrap(False)
        hb.addWidget(k_lbl)
        hb.addStretch()
        hb.addWidget(v_lbl)
        self._val_labels[key] = v_lbl
        return row

    def update_values(self, values: dict[str, str], max_visited_step: int) -> None:
        for key, _title, min_step in _SETUP_KEYS:
            lbl = self._val_labels[key]
            text = values.get(key, "—") if max_visited_step >= min_step else "—"
            lbl.setText(text or "—")
            lbl.setProperty("muted", "true" if text in ("—", "", None) else "false")
            if lbl.style() is not None:
                lbl.style().unpolish(lbl)
                lbl.style().polish(lbl)


def _make_stat_box(title: str) -> tuple[QFrame, QLabel]:
    box = QFrame()
    box.setObjectName("TrainStatBox")
    box.setMinimumHeight(60)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    lay = QVBoxLayout(box)
    lay.setContentsMargins(12, 9, 12, 9)
    lay.setSpacing(3)
    k_lbl = QLabel(title)
    k_lbl.setProperty("muted", "true")
    v_lbl = QLabel("—")
    v_lbl.setMinimumHeight(20)
    font = QFont()
    font.setPointSize(10)
    font.setWeight(QFont.Weight.DemiBold)
    v_lbl.setFont(font)
    v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    v_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    lay.addWidget(k_lbl)
    lay.addWidget(v_lbl)
    return box, v_lbl


class SummaryStatGrid(QWidget):
    """4x2 dark stat card grid displayed inside Step 5 (Ready to train)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)

        specs = [
            ("sum_task", "Task", 0, 0),
            ("sum_dataset", "Dataset", 0, 1),
            ("sum_target", "Target", 0, 2),
            ("sum_features", "Features", 0, 3),
            ("sum_prep", "Prepare", 1, 0),
            ("sum_model", "Model", 1, 1),
            ("sum_tune", "Tuning", 1, 2),
            ("sum_split", "Split / CV", 1, 3),
        ]
        for attr, title, r, c in specs:
            box, lbl = _make_stat_box(title)
            setattr(self, attr, lbl)
            grid.addWidget(box, r, c)

        self._forecast_box, self.sum_forecast = _make_stat_box("Forecast")
        grid.addWidget(self._forecast_box, 2, 0, 1, 4)
        self._forecast_box.hide()

    def set_forecast_visible(self, visible: bool) -> None:
        self._forecast_box.setVisible(visible)
