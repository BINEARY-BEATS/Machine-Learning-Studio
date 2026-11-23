"""Parameter descriptions, custom numeric inputs, and row builders for StepConfigDialog."""

from __future__ import annotations

import json

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox
from ml_studio.gui.widgets.pipeline_step import ToggleSwitch
from ml_studio.transforms.registry import list_all

_CATEGORY_CACHE: dict[str, str] | None = None

_PARAM_DESCRIPTIONS: dict[str, str] = {
    "columns": "Leave empty to use all eligible columns",
    "cv": "Cross-validation folds, used to avoid target leakage",
    "smoothing": "Blends each category mean with the global mean. Higher means more smoothing.",
    "min_samples_leaf": "Minimum rows a category needs before its mean is trusted",
    "noise_level": "Random noise added to reduce overfitting",
    "strategy": "Statistical strategy used to fill or compute values",
    "fill_value": "Constant fallback value when strategy uses a constant",
    "n_features": "Number of output hash buckets",
    "max_categories": "Cap distinct categories kept before grouping rare values",
    "degree": "Maximum polynomial degree for generated features",
    "interaction_only": "Only produce cross-column product terms, omit powers",
    "limits": "Lower and upper percentile or quantile clipping bounds",
    "threshold": "Cutoff threshold below or above which rows or columns drop",
    "feature_range": "Target [min, max] output bounds for scaled values",
    "method": "Transformation algorithm variant to apply",
    "lags": "List of positive lag offsets to extract per series",
    "windows": "Rolling window sizes computed strictly from past rows",
    "k": "Number of top-ranked features to keep",
    "n_bins": "Number of discrete quantile or uniform intervals",
    "random_state": "Seed for reproducible random sampling",
}


def transform_category(name: str) -> str:
    global _CATEGORY_CACHE
    if _CATEGORY_CACHE is None:
        _CATEGORY_CACHE = {t["name"]: str(t["category"]) for t in list_all()}
    return _CATEGORY_CACHE.get(name, "transform")


def param_description(key: str, prop_schema: dict) -> str:
    if prop_schema.get("description"):
        return str(prop_schema["description"])
    if key in _PARAM_DESCRIPTIONS:
        return _PARAM_DESCRIPTIONS[key]
    return f"Configure {key.replace('_', ' ')}"


def _paint_spin_arrows(widget: QWidget, mode: ThemeMode) -> None:
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color_token(mode, "text_muted")))
    cx, cy = widget.width() - 13.0, widget.height() / 2.0
    up = QPolygonF([QPointF(cx, cy - 5.5), QPointF(cx - 3.2, cy - 1.5), QPointF(cx + 3.2, cy - 1.5)])
    dn = QPolygonF([QPointF(cx, cy + 5.5), QPointF(cx - 3.2, cy + 1.5), QPointF(cx + 3.2, cy + 1.5)])
    painter.drawPolygon(up)
    painter.drawPolygon(dn)


class StepIntSpinBox(QSpinBox):
    """QSpinBox painting crisp vector up/down triangles in theme color."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spin_arrows(self, self._mode)


class TrimmedDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox formatting floats cleanly (e.g. 10.0, 0.0, 0.05) with vector arrows."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode

    def textFromValue(self, value: float) -> str:
        formatted = f"{value:.4f}".rstrip("0")
        return formatted + "0" if formatted.endswith(".") else formatted

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spin_arrows(self, self._mode)


def make_param_widget(key: str, prop_schema: dict, cur_val, columns: list[str], multi_cls, mode: ThemeMode) -> QWidget:
    p_type = prop_schema.get("type", "string")
    if "enum" in prop_schema:
        return _make_enum_combo(prop_schema["enum"], cur_val, mode)
    if p_type == "boolean":
        return _make_bool_switch(bool(cur_val), mode)
    if p_type == "integer":
        return _make_int_spin(prop_schema, cur_val, mode)
    if p_type == "number":
        return _make_float_spin(prop_schema, cur_val, mode)
    if p_type == "array" and prop_schema.get("items", {}).get("type") == "string":
        return _make_multi_cols(multi_cls, columns, cur_val)
    return _make_text_input(p_type, cur_val)


def _make_enum_combo(choices: list, cur_val, mode: ThemeMode) -> CleanComboBox:
    combo = CleanComboBox(mode=mode)
    for opt in choices:
        combo.addItem(str(opt))
    if cur_val is not None and str(cur_val) in [str(o) for o in choices]:
        combo.setCurrentText(str(cur_val))
    return combo


def _make_bool_switch(checked: bool, mode: ThemeMode) -> ToggleSwitch:
    cb = ToggleSwitch(mode=mode)
    cb.setChecked(checked)
    return cb


def _make_int_spin(prop_schema: dict, cur_val, mode: ThemeMode) -> QSpinBox:
    spin = StepIntSpinBox(mode=mode)
    spin.setObjectName("StepParamSpin")
    spin.setRange(int(prop_schema.get("minimum", -999999)), int(prop_schema.get("maximum", 999999)))
    spin.setValue(int(cur_val) if cur_val is not None else 0)
    return spin


def _make_float_spin(prop_schema: dict, cur_val, mode: ThemeMode) -> QDoubleSpinBox:
    spin = TrimmedDoubleSpinBox(mode=mode)
    spin.setObjectName("StepParamSpin")
    spin.setDecimals(4)
    spin.setSingleStep(0.1)
    spin.setRange(float(prop_schema.get("minimum", -999999.0)), float(prop_schema.get("maximum", 999999.0)))
    spin.setValue(float(cur_val) if cur_val is not None else 0.0)
    return spin


def _make_multi_cols(multi_cls, columns: list[str], cur_val) -> QWidget:
    w = multi_cls(columns)
    if isinstance(cur_val, list):
        w.set_value(cur_val)
    return w


def _make_text_input(p_type: str, cur_val) -> QLineEdit:
    le = QLineEdit()
    le.setProperty("_schema_type", p_type)
    if cur_val is not None:
        text = json.dumps(cur_val) if isinstance(cur_val, (list, dict)) else str(cur_val)
        le.setText(text)
    return le


def build_config_row(key: str, desc: str, widget: QWidget, is_last: bool) -> QFrame:
    row = QFrame()
    if not is_last:
        row.setObjectName("ConfigRowFrame")
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 10, 0, 10)
    lay.setSpacing(18)

    left = QWidget()
    left.setFixedWidth(185)
    l_lay = QVBoxLayout(left)
    l_lay.setContentsMargins(0, 0, 0, 0)
    l_lay.setSpacing(3)
    name_lbl = QLabel(key)
    font = QFont()
    font.setPointSize(10)
    font.setWeight(QFont.Weight.DemiBold)
    name_lbl.setFont(font)
    desc_lbl = QLabel(desc)
    desc_lbl.setProperty("muted", "true")
    desc_lbl.setWordWrap(True)
    l_lay.addWidget(name_lbl)
    l_lay.addWidget(desc_lbl)
    l_lay.addStretch()

    lay.addWidget(left, alignment=Qt.AlignmentFlag.AlignTop)
    align = (
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        if isinstance(widget, QCheckBox)
        else Qt.AlignmentFlag.AlignVCenter
    )
    lay.addWidget(widget, stretch=1, alignment=align)
    return row
