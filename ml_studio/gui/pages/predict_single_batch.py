"""Single and Batch tab UI builders for PredictPage."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import color_token
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.predict_widgets import FeatureDropZone, InlineAlertBanner


def _option_row(cb: QCheckBox, caption: str, mode) -> QWidget:
    wrap = QWidget()
    lay = QVBoxLayout(wrap)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    cb.setStyleSheet("font-size: 12px; font-weight: 600;")
    sub = QLabel(caption, wrap)
    sub.setWordWrap(True)
    sub.setStyleSheet(f"color: {color_token(mode, 'text_muted')}; font-size: 11px; padding-left: 22px; background: transparent;")
    lay.addWidget(cb)
    lay.addWidget(sub)
    return wrap


def build_single_tab(page) -> QWidget:
    """Build 2-column Single prediction tab with 2-col schema form & right result/options cards."""
    root = QWidget()
    split = QHBoxLayout(root)
    split.setContentsMargins(0, 0, 0, 0)
    split.setSpacing(14)
    split.addWidget(_build_single_left(page, root), 21)
    split.addWidget(_build_single_right(page, root), 10)
    return root


def _build_single_left(page, parent: QWidget) -> QFrame:
    card = QFrame(parent)
    card.setObjectName("PredCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    hdr = QHBoxLayout()
    title = QLabel("Enter feature values", card)
    title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
    fill_btn = QPushButton("Use typical values", card)
    fill_btn.setObjectName("PredLinkBtn")
    fill_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    fill_btn.clicked.connect(page._fill_typical)
    page._fill_typical_btn = fill_btn
    hdr.addWidget(title)
    hdr.addStretch(1)
    hdr.addWidget(fill_btn)
    sub = QLabel("Grey hints show the training range and a typical (reference) value.", card)
    sub.setWordWrap(True)
    sub.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._single_sub_lbl = sub
    page._single_alert = InlineAlertBanner(mode=page._mode, parent=card)
    page._single_alert.action_clicked.connect(page._fill_typical)
    page._validation_banner = QLabel("", card)
    page._validation_banner.setObjectName("ValidationError")
    page._validation_banner.setFixedSize(0, 0)
    page._validation_banner.hide()
    lay.addLayout(hdr)
    lay.addWidget(sub)
    lay.addWidget(page._single_alert)
    lay.addWidget(page._validation_banner)
    lay.addWidget(_build_single_scroll(page, card), 1)
    return card


def _build_single_scroll(page, parent: QWidget) -> QScrollArea:
    scroll = QScrollArea(parent)
    scroll.setObjectName("PredScrollArea")
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    form_host = QWidget()
    page._inputs_layout = QGridLayout(form_host)
    page._inputs_layout.setContentsMargins(0, 4, 4, 0)
    page._inputs_layout.setHorizontalSpacing(14)
    page._inputs_layout.setVerticalSpacing(12)
    scroll.setWidget(form_host)
    return scroll


def _build_single_right(page, parent: QWidget) -> QWidget:
    col = QWidget(parent)
    col.setMinimumWidth(285)
    col.setMaximumWidth(350)
    lay = QVBoxLayout(col)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(12)
    lay.addWidget(_build_result_card(page, col))
    lay.addWidget(_build_options_card(page, col))
    lay.addStretch(1)
    return col


def _build_result_card(page, parent: QWidget) -> QFrame:
    res = QFrame(parent)
    res.setObjectName("PredCard")
    rl = QVBoxLayout(res)
    rl.setContentsMargins(16, 14, 16, 16)
    rl.setSpacing(8)
    page._result_eyebrow = QLabel("PREDICTION", res)
    page._result_eyebrow.setObjectName("PredEyebrow")
    page._result_eyebrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._result_hero = QLabel("—", res)
    page._result_hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._result_hero.setWordWrap(True)
    page._result_hero.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._result_sub = QLabel("Fill every field, then press Predict.", res)
    page._result_sub.setWordWrap(True)
    page._result_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._result_sub.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    page._result_label = QLabel("", res)
    page._result_label.setFixedSize(0, 0)
    page._result_label.setVisible(False)
    page._proba_host = QVBoxLayout()
    page._proba_host.setSpacing(6)
    for w in (page._result_eyebrow, page._result_hero, page._result_sub, page._result_label):
        rl.addWidget(w)
    rl.addLayout(page._proba_host)
    return res


def _build_options_card(page, parent: QWidget) -> QFrame:
    opts = QFrame(parent)
    opts.setObjectName("PredCard")
    ol = QVBoxLayout(opts)
    ol.setContentsMargins(16, 14, 16, 16)
    ol.setSpacing(10)
    ey = QLabel("OPTIONS", opts)
    ey.setObjectName("PredEyebrow")
    page._explain_check = QCheckBox("Include local explanation", opts)
    page._ai_include_values_cb = QCheckBox("Include values in AI explanation", opts)
    page._ai_include_values_cb.setChecked(False)
    page._predict_btn = QPushButton("Predict", opts)
    page._predict_btn.setObjectName("PrimaryButton")
    page._predict_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    page._predict_btn.clicked.connect(page._run_single)
    page._explain_ai_btn = QPushButton("Explain this prediction", opts)
    page._explain_ai_btn.setObjectName("GhostButton")
    page._explain_ai_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    page._explain_ai_btn.clicked.connect(lambda: page.explain_prediction_ai())
    page._ai_pred_card = QFrame(opts)
    page._ai_pred_card.setObjectName("PredSubCard")
    page._ai_pred_card.hide()
    al = QVBoxLayout(page._ai_pred_card)
    al.setContentsMargins(10, 8, 10, 8)
    page._ai_pred_label = QLabel("", page._ai_pred_card)
    page._ai_pred_label.setWordWrap(True)
    page._ai_pred_label.setStyleSheet("font-size: 12px; background: transparent;")
    page._ai_pred_label.hide()
    al.addWidget(page._ai_pred_label)
    page._opt_w1 = _option_row(page._explain_check, "Shows which features pushed this prediction up or down (SHAP, if available)", page._mode)
    page._opt_w2 = _option_row(page._ai_include_values_cb, "Sends the feature values you entered to the AI provider", page._mode)
    for w in (ey, page._opt_w1, page._opt_w2, page._predict_btn, page._explain_ai_btn, page._ai_pred_card):
        ol.addWidget(w)
    return opts


def build_batch_tab(page) -> QWidget:
    """Build 2-column Batch prediction tab with drag-and-drop CSV/Parquet zone & required columns."""
    root = QWidget()
    split = QHBoxLayout(root)
    split.setContentsMargins(0, 0, 0, 0)
    split.setSpacing(14)
    split.addWidget(_build_batch_left(page, root), 21)
    split.addWidget(_build_batch_right(page, root), 10)
    return root


def _build_batch_left(page, parent: QWidget) -> QFrame:
    left = QFrame(parent)
    left.setObjectName("PredCard")
    ll = QVBoxLayout(left)
    ll.setContentsMargins(18, 16, 18, 16)
    ll.setSpacing(12)
    title = QLabel("Predict many rows at once", left)
    title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
    page._batch_dropzone = FeatureDropZone(mode=page._mode, parent=left)
    page._batch_path = page._batch_dropzone.path_label
    page._batch_btn = page._batch_dropzone.pick_btn
    page._batch_btn.clicked.connect(page._pick_batch_file)
    page._batch_dropzone.file_dropped.connect(page._on_batch_file_chosen)
    foot = QHBoxLayout()
    page._batch_status = QLabel("", left)
    page._batch_status.setObjectName("ValidationError")
    page._batch_status.setWordWrap(True)
    page._batch_run = QPushButton("Run batch prediction", left)
    page._batch_run.setObjectName("PrimaryButton")
    page._batch_run.setCursor(Qt.CursorShape.PointingHandCursor)
    page._batch_run.setEnabled(False)
    constrain_primary_button(page._batch_run)
    page._batch_run.clicked.connect(page._run_batch)
    foot.addWidget(page._batch_status, 1)
    foot.addWidget(page._batch_run)
    ll.addWidget(title)
    ll.addWidget(page._batch_dropzone, 1)
    ll.addLayout(foot)
    return left


def _build_batch_right(page, parent: QWidget) -> QFrame:
    right = QFrame(parent)
    right.setObjectName("PredCard")
    right.setMinimumWidth(260)
    right.setMaximumWidth(340)
    rl = QVBoxLayout(right)
    rl.setContentsMargins(16, 14, 16, 16)
    rl.setSpacing(10)
    ey = QLabel("YOUR FILE NEEDS THESE COLUMNS", right)
    ey.setObjectName("PredEyebrow")
    page._batch_chips_host = QWidget(right)
    page._batch_chips_grid = QGridLayout(page._batch_chips_host)
    page._batch_chips_grid.setContentsMargins(0, 0, 0, 0)
    page._batch_chips_grid.setSpacing(6)
    page._batch_chips_grid.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
    page._batch_target_hint = QLabel("Predictions are added as a new column, and you can export the result as CSV.", right)
    page._batch_target_hint.setWordWrap(True)
    page._batch_target_hint.setStyleSheet(f"font-size: 12px; color: {color_token(page._mode, 'text_muted')}; background: transparent;")
    rl.addWidget(ey)
    rl.addWidget(page._batch_chips_host)
    rl.addWidget(page._batch_target_hint)
    rl.addStretch(1)
    return right


def populate_batch_columns(page, cols: list[str], target: str) -> None:
    """Populate expected feature column chips cleanly inside the Batch right card."""
    grid = page._batch_chips_grid
    while grid.count():
        it = grid.takeAt(0)
        w = it.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
    for i, c in enumerate(cols):
        chip = QLabel(str(c), page._batch_chips_host)
        chip.setObjectName("PredColumnChip")
        grid.addWidget(chip, i // 3, i % 3)
    if target:
        page._batch_target_hint.setText(
            f"The target column ({target}) is not needed. Predictions are added as a new column, and you can export the result as CSV."
        )
    else:
        page._batch_target_hint.setText("Predictions are added as a new column, and you can export the result as CSV.")
