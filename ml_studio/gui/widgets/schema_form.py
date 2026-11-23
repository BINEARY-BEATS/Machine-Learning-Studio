"""Schema-driven prediction input widgets (no Qt in core)."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QDoubleValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

MISSING = "(missing)"


def schema_or_empty(pipeline) -> dict[str, dict]:
    raw = getattr(pipeline, "feature_schema", None) if pipeline is not None else None
    return raw if isinstance(raw, dict) else {}


def clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        child = item.layout()
        if child is not None:
            clear_layout(child)


def build_feature_row(
    col: str, spec: dict | None, parent: QWidget
) -> tuple[QWidget, QWidget, QLabel]:
    """Return (row_widget, input_widget, error_label) with bold name & right range hint."""
    info = spec or {}
    kind = info.get("kind", "")
    top = QHBoxLayout()
    top.setContentsMargins(0, 0, 0, 0)
    top.setSpacing(6)
    name_lbl = QLabel(str(col))
    name_lbl.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
    hint_lbl = QLabel(_range_hint(kind, info))
    hint_lbl.setObjectName("TextMuted")
    hint_lbl.setStyleSheet("font-size: 11px; background: transparent;")
    hint_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    top.addWidget(name_lbl)
    top.addStretch(1)
    top.addWidget(hint_lbl)
    inp = _make_input(kind, info)
    err = QLabel("")
    err.setObjectName("ValidationError")
    err.hide()
    col_box = QVBoxLayout()
    col_box.setContentsMargins(0, 0, 0, 0)
    col_box.setSpacing(4)
    col_box.addLayout(top)
    col_box.addWidget(inp)
    col_box.addWidget(err)
    wrap = QWidget(parent)
    wrap.setLayout(col_box)
    return wrap, inp, err


def _range_hint(kind: str, spec: dict) -> str:
    lo, hi = spec.get("min"), spec.get("max")
    if kind == "numeric" and lo is not None and hi is not None:
        return f"{lo:g}–{hi:g}"
    if kind == "categorical" and spec.get("categories"):
        return f"{len(spec['categories'])} choices"
    return kind or ""


def _make_input(kind: str, spec: dict) -> QWidget:
    if kind == "numeric":
        inp = QLineEdit()
        inp.setValidator(QDoubleValidator())
        lo, hi, ref = spec.get("min"), spec.get("max"), spec.get("ref")
        if ref is not None:
            inp.setPlaceholderText(f"ref {ref:g}")
        elif lo is not None and hi is not None:
            inp.setPlaceholderText(f"{lo:g}–{hi:g}")
        else:
            inp.setPlaceholderText("number (blank = missing)")
        return inp
    if kind == "categorical":
        box = QComboBox()
        box.setEditable(True)
        box.addItem(MISSING)
        for cat in spec.get("categories") or []:
            box.addItem(str(cat))
        box.setCurrentIndex(0)
        return box
    if kind == "boolean":
        cb = QCheckBox("true / false (partial = missing)")
        cb.setTristate(True)
        cb.setCheckState(Qt.CheckState.PartiallyChecked)
        return cb
    if kind == "datetime":
        inp = QLineEdit()
        inp.setPlaceholderText("ISO datetime (blank = missing)")
        return inp
    return QLineEdit()


def fill_typical_values(inputs: dict[str, QWidget], schema: dict[str, dict]) -> None:
    """Fill empty feature fields (or all fields if none empty) using schema ref/midpoint hints."""
    any_empty = any(_widget_value(w) == "" for w in inputs.values())
    for col, w in inputs.items():
        if any_empty and _widget_value(w) != "":
            continue
        _apply_typical(w, schema.get(col) or {})


def _apply_typical(w: QWidget, spec: dict) -> None:
    ref = spec.get("ref")
    if ref is None and spec.get("min") is not None and spec.get("max") is not None:
        ref = (float(spec["min"]) + float(spec["max"])) / 2.0
    if isinstance(w, QLineEdit):
        val = "0" if ref is None else (f"{ref:g}" if isinstance(ref, (int, float)) else str(ref))
        w.setText(val)
    elif isinstance(w, QComboBox):
        txt = str(ref) if ref is not None else (w.itemText(1) if w.count() > 1 else "")
        if txt:
            w.setCurrentText(txt)
    elif isinstance(w, QCheckBox):
        w.setCheckState(Qt.CheckState.Checked if ref else Qt.CheckState.Unchecked)


def collect_values(inputs: dict[str, QWidget]) -> dict[str, Any]:
    return {col: _widget_value(w) for col, w in inputs.items()}


def _widget_value(w: QWidget) -> Any:
    if isinstance(w, QComboBox):
        text = w.currentText().strip()
        return "" if text == MISSING else text
    if isinstance(w, QCheckBox):
        state = w.checkState()
        if state == Qt.CheckState.PartiallyChecked:
            return ""
        return state == Qt.CheckState.Checked
    if isinstance(w, QLineEdit):
        return w.text()
    return ""


def clear_field_errors(inputs: dict[str, QWidget], error_labels: dict[str, QLabel]) -> None:
    for col, w in inputs.items():
        _set_error(w, error_labels.get(col), False, "")


def mark_field_errors(
    inputs: dict[str, QWidget],
    error_labels: dict[str, QLabel],
    errors: dict[str, str],
) -> None:
    clear_field_errors(inputs, error_labels)
    for col, msg in errors.items():
        w = inputs.get(col)
        if w is not None:
            _set_error(w, error_labels.get(col), True, msg)


def _set_error(w: QWidget, err_label: QLabel | None, has_error: bool, message: str) -> None:
    w.setProperty("error", has_error)
    w.setToolTip(message if has_error else "")
    style = w.style()
    style.unpolish(w)
    style.polish(w)
    if err_label is not None:
        if has_error:
            err_label.setText(message)
            err_label.show()
        else:
            err_label.hide()
            err_label.clear()


def render_proba_bars(host_layout, probabilities: dict[str, float] | None) -> None:
    clear_layout(host_layout)
    if not probabilities:
        return
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    for label, prob in ranked:
        row = QHBoxLayout()
        name = QLabel(str(label))
        name.setMinimumWidth(72)
        bar = QProgressBar()
        bar.setObjectName("ClassProbBar")
        bar.setRange(0, 100)
        bar.setValue(int(round(float(prob) * 100)))
        bar.setFormat(f"{float(prob):.1%}")
        bar.setTextVisible(True)
        row.addWidget(name)
        row.addWidget(bar, 1)
        wrap = QWidget()
        wrap.setLayout(row)
        host_layout.addWidget(wrap)
