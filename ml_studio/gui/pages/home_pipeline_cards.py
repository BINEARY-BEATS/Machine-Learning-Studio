"""Five stage card builders and snapshot updaters for HomePipelineView."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.home_pipeline_canvas import ClickableStageCard, PipelineCanvasFrame
from ml_studio.gui.pages.home_state import HomeRunSummary, HomeSnapshot
from ml_studio.gui.widgets.circular_gauge import (
    CircularMetricGauge,
    ColumnSquaresWidget,
    StageCheckBadge,
)


class _StageLinkLabel(QLabel):
    clicked = pyqtSignal()

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(text, parent)
        self.setObjectName("StageFooterLink")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


def _mini_run_box(task_txt: str, model_txt: str) -> QFrame:
    box = QFrame()
    box.setObjectName("MiniRunCard")
    col = QVBoxLayout(box)
    col.setContentsMargins(10, 7, 10, 7)
    col.setSpacing(2)
    t = QLabel(task_txt)
    t.setObjectName("MiniRunTask")
    m = QLabel(model_txt)
    m.setObjectName("MiniRunModel")
    col.addWidget(t)
    col.addWidget(m)
    return box


def _pick_eval_run(runs: list[HomeRunSummary]) -> HomeRunSummary | None:
    for run in runs:
        if run.primary_value is not None:
            return run
    return runs[0] if runs else None


class PipelineStagesController:
    """Owns the 5 pipeline cards inside PipelineCanvasFrame."""

    def __init__(
        self,
        canvas: PipelineCanvasFrame,
        mode: ThemeMode,
        navigate_cb,
        data_tab_cb,
        predict_tab_cb,
    ) -> None:
        self._canvas = canvas
        self._mode = mode
        self._verdict_token = "text_muted"
        self._navigate_cb = navigate_cb
        self._data_tab_cb = data_tab_cb
        self._predict_tab_cb = predict_tab_cb
        self._build_all()

    def _build_all(self) -> None:
        self.data_card = self._build_data_card()
        self.prepare_card = self._build_prepare_card()
        self.train_card = self._build_train_card()
        self.evaluate_card = self._build_evaluate_card()
        self.predict_card = self._build_predict_card()
        self._canvas.set_stage_widgets(
            [self.data_card, self.prepare_card, self.train_card, self.evaluate_card, self.predict_card],
            self.prepare_card,
        )

    def _stage_header(self, title: str, right_widget: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setObjectName("StageTitle")
        row.addWidget(lbl)
        row.addStretch()
        row.addWidget(right_widget)
        return row

    def _build_data_card(self) -> QFrame:
        card = ClickableStageCard("PipelineStageCard", "data")
        card.card_clicked.connect(self._navigate_cb)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 14, 12, 12)
        lay.setSpacing(8)
        self._data_badge = StageCheckBadge(checked=True, mode=self._mode)
        self._data_dims = QLabel("0 rows × 0 columns")
        self._data_dims.setObjectName("StageStatLine")
        self._data_dims.setMinimumWidth(0)
        self._data_squares = ColumnSquaresWidget(mode=self._mode)
        self._data_roles_lbl = QLabel("0 features · no target")
        self._data_roles_lbl.setObjectName("StageSubtleDesc")
        self._data_roles_lbl.setMinimumWidth(0)
        lay.addLayout(self._stage_header("Data", self._data_badge))
        lay.addWidget(self._data_dims)
        lay.addWidget(self._data_squares)
        lay.addWidget(self._data_roles_lbl)
        lay.addStretch(1)
        lay.addLayout(self._build_data_links())
        return card

    def _build_data_links(self) -> QVBoxLayout:
        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(4)
        for idx, (lbl_txt, sep) in enumerate([("Table", "·"), ("Profiling", "·"), ("Plots", "·")]):
            top.addWidget(self._footer_btn(lbl_txt, lambda i=idx: self._data_tab_cb(i)))
            dot = QLabel(sep)
            dot.setObjectName("StageSubtleDesc")
            top.addWidget(dot)
        top.addStretch()
        bottom = QHBoxLayout()
        bottom.addWidget(self._footer_btn("Quality", lambda: self._data_tab_cb(3)))
        bottom.addStretch()
        wrap.addLayout(top)
        wrap.addLayout(bottom)
        return wrap

    def _build_prepare_card(self) -> QFrame:
        card = ClickableStageCard("PipelinePrepareCard", "prepare")
        card.card_clicked.connect(self._navigate_cb)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 16, 16, 14)
        lay.setSpacing(10)
        self._prepare_pill = QLabel("optional")
        self._prepare_pill.setObjectName("StageOptionalPill")
        self._prepare_badge = StageCheckBadge(checked=True, mode=self._mode)
        self._prepare_badge.hide()
        hdr_right = self._prepare_hdr_right()
        self._prepare_count = QLabel("0 pipeline steps")
        self._prepare_count.setObjectName("StageStatLine")
        desc = QLabel("Imputation, scaling, encoding and recipes.")
        desc.setObjectName("StageSubtleDesc")
        desc.setWordWrap(True)
        self.add_step_btn = QPushButton("+ Add step")
        self.add_step_btn.setObjectName("PrimaryButton")
        self.add_step_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_step_btn.clicked.connect(lambda _c=False: self._navigate_cb("prepare"))
        lay.addLayout(self._stage_header("Prepare", hdr_right))
        lay.addWidget(self._prepare_count)
        lay.addWidget(desc)
        lay.addStretch(1)
        lay.addWidget(self.add_step_btn)
        return card

    def _prepare_hdr_right(self) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._prepare_pill)
        row.addWidget(self._prepare_badge)
        return holder

    def _build_train_card(self) -> QFrame:
        card = ClickableStageCard("PipelineStageCard", "train")
        card.card_clicked.connect(self._navigate_cb)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 16, 16, 14)
        lay.setSpacing(10)
        self._train_badge = StageCheckBadge(checked=False, mode=self._mode)
        self._train_count = QLabel("0 experiments")
        self._train_count.setObjectName("StageStatLine")
        self._train_runs_box = QVBoxLayout()
        self._train_runs_box.setSpacing(8)
        footer = QLabel("AutoML · Optuna")
        footer.setObjectName("StageSubtleDesc")
        lay.addLayout(self._stage_header("Train", self._train_badge))
        lay.addWidget(self._train_count)
        lay.addLayout(self._train_runs_box)
        lay.addStretch(1)
        lay.addWidget(footer)
        return card

    def _build_evaluate_card(self) -> QFrame:
        card = ClickableStageCard("PipelineStageCard", "evaluate")
        card.card_clicked.connect(self._navigate_cb)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 16, 16, 14)
        lay.setSpacing(8)
        self._eval_badge = StageCheckBadge(checked=False, mode=self._mode)
        self.gauge = CircularMetricGauge(mode=self._mode)
        self._eval_cv = QLabel("Run a model to evaluate")
        self._eval_cv.setObjectName("StageSubtleDesc")
        self._eval_cv.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._eval_verdict = QLabel("")
        self._eval_verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addLayout(self._stage_header("Evaluate", self._eval_badge))
        lay.addStretch(1)
        lay.addWidget(self.gauge, alignment=Qt.AlignmentFlag.AlignCenter)
        lay.addStretch(1)
        lay.addWidget(self._eval_cv)
        lay.addWidget(self._eval_verdict)
        return card

    def _build_predict_card(self) -> QFrame:
        card = ClickableStageCard("PipelineStageCard", "predict")
        card.card_clicked.connect(self._navigate_cb)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 16, 16, 14)
        lay.setSpacing(10)
        self._predict_status = QLabel("pending")
        self._predict_status.setObjectName("StageStatusPill")
        self._predict_model = QLabel("No model registered")
        self._predict_model.setObjectName("StageStatLine")
        self._predict_model.setWordWrap(True)
        self.open_predict_btn = QPushButton("Open Predict")
        self.open_predict_btn.setObjectName("HomeActionGhostBtn")
        self.open_predict_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_predict_btn.clicked.connect(lambda _c=False: self._navigate_cb("predict"))
        lay.addLayout(self._stage_header("Predict", self._predict_status))
        lay.addWidget(self._predict_model)
        lay.addLayout(self._build_predict_chips())
        lay.addStretch(1)
        lay.addWidget(self.open_predict_btn)
        return card

    def _build_predict_chips(self) -> QVBoxLayout:
        rows = [("Single", 0), ("Batch", 1), ("Forecast", 2), ("Explain", 3), ("Drift", 4)]
        box = QVBoxLayout()
        box.setSpacing(6)
        for pair in (rows[0:2], rows[2:4], rows[4:5]):
            r = QHBoxLayout()
            r.setSpacing(6)
            for label, tab_idx in pair:
                chip = QPushButton(label)
                chip.setObjectName("HomeModeChip")
                chip.setCursor(Qt.CursorShape.PointingHandCursor)
                chip.clicked.connect(lambda _c=False, idx=tab_idx: self._predict_tab_cb(idx))
                r.addWidget(chip)
            r.addStretch()
            box.addLayout(r)
        return box

    def _footer_btn(self, text: str, cb) -> _StageLinkLabel:
        lbl = _StageLinkLabel(text)
        lbl.clicked.connect(cb)
        return lbl

    def apply_snapshot(self, snap: HomeSnapshot) -> None:
        self._update_data_stage(snap)
        self._update_prepare_stage(snap)
        self._update_train_stage(snap)
        self._update_eval_stage(snap)
        self._update_predict_stage(snap)
        has_data = snap.row_count > 0 or bool(snap.column_roles)
        self._canvas.set_link_states(
            [has_data, snap.prepare_steps > 0, bool(snap.runs), snap.predictor_ready],
            show_suggested=(snap.prepare_steps == 0),
        )

    def _update_data_stage(self, snap: HomeSnapshot) -> None:
        self._data_badge.set_checked(snap.row_count > 0 or bool(snap.column_roles))
        self._data_dims.setText(f"{snap.row_count:,} rows × {snap.col_count} columns")
        self._data_squares.set_columns(snap.column_roles)
        target_part = "1 target" if snap.has_target else "no target"
        self._data_roles_lbl.setText(f"{snap.n_features} features · {target_part}")

    def _update_prepare_stage(self, snap: HomeSnapshot) -> None:
        n = snap.prepare_steps
        self._prepare_count.setText(f"{n} pipeline step" + ("" if n == 1 else "s"))
        configured = n > 0
        self._prepare_pill.setVisible(not configured)
        self._prepare_badge.setVisible(configured)
        self.prepare_card.setProperty("configured", "true" if configured else "false")
        self.prepare_card.style().unpolish(self.prepare_card)
        self.prepare_card.style().polish(self.prepare_card)
        self.add_step_btn.setText("Edit steps" if configured else "+ Add step")

    def _update_train_stage(self, snap: HomeSnapshot) -> None:
        n = len(snap.runs)
        self._train_badge.set_checked(n > 0)
        self._train_count.setText(f"{n} experiment" + ("" if n == 1 else "s"))
        while self._train_runs_box.count():
            item = self._train_runs_box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        if not snap.runs:
            self._train_runs_box.addWidget(_mini_run_box("Next step", "Guided wizard or AutoML"))
            return
        for run in snap.runs[:2]:
            self._train_runs_box.addWidget(_mini_run_box(run.task_label, run.model_name))

    def _update_eval_stage(self, snap: HomeSnapshot) -> None:
        run = _pick_eval_run(snap.runs)
        self._eval_badge.set_checked(run is not None)
        if run is None:
            self.gauge.set_metric(value_text="—", sub_text="—", fraction=0.0, accent_token="text_disabled")
            self._eval_cv.setText("Run a model to evaluate")
            self._eval_verdict.setText("")
            return
        val_txt = f"{run.primary_value:.3f}" if run.primary_value is not None else "—"
        accent = run.verdict_token if run.verdict_token != "text_muted" else "primary"
        self.gauge.set_metric(value_text=val_txt, sub_text=run.primary_label, fraction=run.score_fraction, accent_token=accent)
        self._eval_cv.setText(f"CV mean {run.cv_mean:.4f} · rated" if run.cv_mean is not None else "Rated on holdout")
        self._verdict_token = run.verdict_token if run.verdict_level else "text_muted"
        self._eval_verdict.setText(run.verdict_level or "Evaluated")
        self._apply_verdict_style()

    def _apply_verdict_style(self) -> None:
        color = color_token(self._mode, self._verdict_token)
        self._eval_verdict.setStyleSheet(
            f"color: {color}; font-size: 12px; font-weight: 700; background: transparent;"
        )

    def _update_predict_stage(self, snap: HomeSnapshot) -> None:
        ready = snap.predictor_ready
        self._predict_status.setText("ready" if ready else "pending")
        self._predict_status.setProperty("ready", "true" if ready else "false")
        self._predict_status.style().unpolish(self._predict_status)
        self._predict_status.style().polish(self._predict_status)
        self._predict_model.setText(snap.latest_model_label)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._canvas.set_theme_mode(mode)
        self._data_badge.set_theme_mode(mode)
        self._data_squares.set_theme_mode(mode)
        self._prepare_badge.set_theme_mode(mode)
        self._train_badge.set_theme_mode(mode)
        self._eval_badge.set_theme_mode(mode)
        self.gauge.set_theme_mode(mode)
        self._apply_verdict_style()
