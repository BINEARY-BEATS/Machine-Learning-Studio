"""KPI stat card with semantic metric coloring and Evaluate hero styling."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ml_studio.app.metric_color import metric_color, metric_na_reason
from ml_studio.app.theme import ThemeMode


class StatCard(QFrame):
    """Display a titled metric card with optional primary border highlight."""

    def __init__(
        self,
        title: str,
        value: str = "—",
        metric_key: str = "",
        highlighted: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._metric_key = metric_key
        self._mode = ThemeMode.DARK
        self.setObjectName("EvalKpiPrimaryCard" if highlighted else "EvalKpiCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(82)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(4)

        self._title = QLabel(title)
        self._title.setProperty("muted", "true")
        self._value = QLabel(value)
        self._value.setObjectName("StatValue")
        self._value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        value_font = QFont()
        value_font.setPointSize(19)
        value_font.setWeight(QFont.Weight.Bold)
        self._value.setFont(value_font)

        self._hint = QLabel("")
        self._hint.setObjectName("StatDelta")
        self._hint.hide()

        lay.addWidget(self._title)
        lay.addWidget(self._value)
        lay.addWidget(self._hint)
        lay.addStretch()

    def set_title(self, title: str) -> None:
        self._title.setText(title)

    def set_metric_key(self, key: str) -> None:
        self._metric_key = key

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def set_value(self, value: str, raw: Any = None, task: str = "") -> None:
        self._value.setText(value)
        self._hint.hide()
        if not self._metric_key:
            self._value.setStyleSheet("")
            return
        is_na = raw is None or (isinstance(raw, float) and str(raw) == "nan")
        if is_na:
            color = metric_color(self._mode, self._metric_key, float("nan"), task)
            self._value.setStyleSheet(f"color: {color}; background: transparent;")
            self._hint.setText(metric_na_reason(self._metric_key, task))
            self._hint.show()
            return
        color = metric_color(self._mode, self._metric_key, raw, task)
        self._value.setStyleSheet(f"color: {color}; background: transparent;")
