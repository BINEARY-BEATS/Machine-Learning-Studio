"""Modal configuration dialog for editing a pipeline step's transform parameters."""

from __future__ import annotations

import json

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.dialogs.step_config_meta import (
    build_config_row,
    make_param_widget,
    param_description,
    transform_category,
)
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.transforms.registry import get


class MultiSelectWidget(QWidget):
    """Toggleable column pill selector matching dark/light Studio styling."""

    def __init__(self, available_options: list[str], parent=None) -> None:
        super().__init__(parent)
        self._pills: dict[str, QPushButton] = {}
        self._build_pills(available_options)

    def _build_pills(self, options: list[str]) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        if not options:
            empty = QLabel("All eligible columns will be used")
            empty.setProperty("muted", "true")
            root.addWidget(empty)
            return
        for row_opts in self._chunk_rows(options):
            row = QHBoxLayout()
            row.setSpacing(6)
            for opt in row_opts:
                btn = self._create_pill(opt)
                self._pills[opt] = btn
                row.addWidget(btn)
            row.addStretch()
            root.addLayout(row)

    @staticmethod
    def _chunk_rows(options: list[str]) -> list[list[str]]:
        rows: list[list[str]] = [[]]
        char_count = 0
        for opt in options:
            cost = len(opt) + 4
            if rows[-1] and (len(rows[-1]) >= 5 or char_count + cost > 64):
                rows.append([])
                char_count = 0
            rows[-1].append(opt)
            char_count += cost
        return rows

    def _create_pill(self, label: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setObjectName("ColumnMultiPill")
        btn.setCheckable(True)
        btn.setProperty("selected", "false")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.toggled.connect(lambda on, b=btn: self._sync_pill_style(b, on))
        return btn

    @staticmethod
    def _sync_pill_style(btn: QPushButton, on: bool) -> None:
        btn.setProperty("selected", "true" if on else "false")
        if btn.style() is not None:
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_value(self, values: list[str]) -> None:
        selected = set(values or [])
        for name, btn in self._pills.items():
            btn.setChecked(name in selected)
            self._sync_pill_style(btn, name in selected)

    def get_value(self) -> list[str]:
        return [name for name, btn in self._pills.items() if btn.isChecked()]


class StepConfigDialog(QDialog):
    """Two-column parameter editor modal generated from transform JSON schemas."""

    def __init__(
        self,
        transform_name: str,
        current_params: dict | None = None,
        columns: list[str] | None = None,
        parent=None,
        mode: ThemeMode = ThemeMode.DARK,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self.transform_name = transform_name
        self.transform_class = get(transform_name)
        self.current_params = current_params or {}
        self.available_columns = columns or []
        self.schema = self.transform_class.get_schema() if self.transform_class else {}
        self.final_params: dict = {}
        self._fields: dict[str, QWidget] = {}

        self.setObjectName("PrepareModal")
        self.setWindowTitle(f"Configure {transform_name}")
        self.resize(640, 560)
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(10)
        lay.addLayout(self._build_header())
        lay.addWidget(self._divider())
        lay.addWidget(self._build_body(), stretch=1)
        lay.addLayout(self._build_footer())

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        title = QLabel(f"Configure {self.transform_name}")
        font = QFont()
        font.setPointSize(13)
        font.setWeight(QFont.Weight.Bold)
        title.setFont(font)
        cat_pill = QLabel(transform_category(self.transform_name))
        cat_pill.setObjectName("StepCategoryChip")
        close_btn = QPushButton("×")
        close_btn.setObjectName("PipelineStepIconBtn")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.reject)
        row.addWidget(title)
        row.addWidget(cat_pill)
        row.addStretch()
        row.addWidget(close_btn)
        return row

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setObjectName("ConfigRowFrame")
        line.setFixedHeight(1)
        return line

    def _build_body(self) -> QScrollArea:
        container = QWidget()
        container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        form = QVBoxLayout(container)
        form.setContentsMargins(0, 0, 4, 0)
        form.setSpacing(0)

        props = list(self.schema.get("properties", {}).items())
        if not props:
            msg = QLabel("This transform has no configurable parameters.")
            msg.setProperty("muted", "true")
            form.addWidget(msg)
        else:
            for idx, (key, prop_schema) in enumerate(props):
                cur_val = self.current_params.get(key, prop_schema.get("default"))
                widget = make_param_widget(key, prop_schema, cur_val, self.available_columns, MultiSelectWidget, self._mode)
                self._fields[key] = widget
                desc = param_description(key, prop_schema)
                form.addWidget(build_config_row(key, desc, widget, idx == len(props) - 1))
        form.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(container)
        scroll.setMaximumHeight(500)
        return scroll

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        self._error_label = QLabel()
        self._error_label.setProperty("error", "true")
        self._error_label.setWordWrap(True)
        row.addWidget(self._error_label, stretch=1)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("PrepareSecondaryBtn")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save step")
        save_btn.setObjectName("PrimaryButton")
        constrain_primary_button(save_btn)
        save_btn.clicked.connect(self._on_save)
        row.addWidget(cancel_btn)
        row.addWidget(save_btn)
        return row

    def _on_save(self) -> None:
        self._error_label.clear()
        parsed: dict = {}
        for key, widget in self._fields.items():
            ok, val_or_err = self._parse_widget_value(key, widget)
            if not ok:
                self._error_label.setText(str(val_or_err))
                return
            parsed[key] = val_or_err
        self.final_params = parsed
        self.accept()

    def _parse_widget_value(self, key: str, widget: QWidget) -> tuple[bool, object]:
        if isinstance(widget, MultiSelectWidget):
            return True, widget.get_value() or None
        if isinstance(widget, QComboBox):
            return True, widget.currentText()
        if isinstance(widget, QCheckBox):
            return True, widget.isChecked()
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            return True, widget.value()
        if isinstance(widget, QLineEdit):
            return self._parse_line_edit(key, widget)
        return True, None

    @staticmethod
    def _parse_line_edit(key: str, widget: QLineEdit) -> tuple[bool, object]:
        text = widget.text().strip()
        if not text:
            return True, None
        type_hint = widget.property("_schema_type") or ""
        if type_hint in ("array", "object"):
            try:
                return True, json.loads(text)
            except Exception as exc:
                return False, f"Invalid JSON for '{key}': {exc}"
        if type_hint == "number|string":
            try:
                return True, float(text)
            except ValueError:
                return True, text
        return True, text
