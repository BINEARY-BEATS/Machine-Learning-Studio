"""Returning-user workspace pipeline view for HomePage."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.home_pipeline_canvas import PipelineCanvasFrame
from ml_studio.gui.pages.home_pipeline_cards import PipelineStagesController
from ml_studio.gui.pages.home_state import HomeRunSummary, HomeSnapshot
from ml_studio.gui.widgets.circular_gauge import StatusDotWidget


class HomePipelineView(QWidget):
    """Returning-user pipeline overview matching the ML Studio workspace layout."""

    navigate_requested = pyqtSignal(str)
    data_tab_requested = pyqtSignal(int)
    predict_tab_requested = pyqtSignal(int)
    start_api_requested = pyqtSignal()

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._timeline_dots: list[StatusDotWidget] = []
        self.setObjectName("HomePipelineRoot")
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 10)
        root.setSpacing(14)
        root.addLayout(self._build_header())
        self._canvas = PipelineCanvasFrame(mode=self._mode)
        self._canvas.setMinimumHeight(292)
        self._stages = PipelineStagesController(
            self._canvas,
            self._mode,
            self.navigate_requested.emit,
            self.data_tab_requested.emit,
            self.predict_tab_requested.emit,
        )
        root.addWidget(self._canvas, 3)
        root.addLayout(self._build_bottom_row(), 2)

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addLayout(self._build_header_left(), 1)
        row.addLayout(self._build_header_actions())
        return row

    def _build_header_left(self) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(4)
        eyebrow = QLabel("YOUR PIPELINE")
        eyebrow.setObjectName("HomeEyebrow")
        self._title_lbl = QLabel("ML Pipeline")
        self._title_lbl.setObjectName("HomePipelineTitle")
        meta_row = QHBoxLayout()
        meta_row.setSpacing(6)
        self._meta_dataset = QLabel("No dataset  ·  target")
        self._meta_dataset.setObjectName("HomeMetaText")
        self._meta_target = QLabel("unset")
        self._meta_target.setObjectName("HomeTargetBadge")
        self._meta_runs = QLabel("·  0 experiments")
        self._meta_runs.setObjectName("HomeMetaText")
        meta_row.addWidget(self._meta_dataset)
        meta_row.addWidget(self._meta_target)
        meta_row.addWidget(self._meta_runs)
        meta_row.addStretch()
        col.addWidget(eyebrow)
        col.addWidget(self._title_lbl)
        col.addLayout(meta_row)
        return col

    def _build_header_actions(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.import_btn = QPushButton("Import dataset")
        self.import_btn.setObjectName("HomeActionGhostBtn")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_btn = QPushButton("Open project")
        self.open_btn.setObjectName("HomeActionGhostBtn")
        self.open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn = QPushButton("New project")
        self.new_btn.setObjectName("PrimaryButton")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        constrain_primary_button(self.new_btn)
        row.addWidget(self.import_btn, alignment=Qt.AlignmentFlag.AlignBottom)
        row.addWidget(self.open_btn, alignment=Qt.AlignmentFlag.AlignBottom)
        row.addWidget(self.new_btn, alignment=Qt.AlignmentFlag.AlignBottom)
        return row

    def _build_bottom_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._build_timeline_card(), 33)
        row.addWidget(self._build_metrics_card(), 39)
        row.addWidget(self._build_api_card(), 28)
        return row

    def _make_telemetry_card(self, header: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("HomeTelemetryCard")
        card.setMinimumWidth(0)
        col = QVBoxLayout(card)
        col.setContentsMargins(14, 14, 14, 14)
        col.setSpacing(10)
        lbl = QLabel(header)
        lbl.setObjectName("HomeSectionEyebrow")
        col.addWidget(lbl)
        return card, col

    def _build_timeline_card(self) -> QFrame:
        card, col = self._make_telemetry_card("EXPERIMENT TIMELINE")
        self._timeline_box = QVBoxLayout()
        self._timeline_box.setSpacing(12)
        col.addLayout(self._timeline_box)
        col.addStretch(1)
        return card

    def _build_metrics_card(self) -> QFrame:
        card, col = self._make_telemetry_card("LATEST MODEL METRICS")
        self._metrics_row = QHBoxLayout()
        self._metrics_row.setSpacing(10)
        col.addLayout(self._metrics_row)
        col.addStretch(1)
        return card

    def _build_api_card(self) -> QFrame:
        card, col = self._make_telemetry_card("MODELS AND API")
        self._api_summary = QLabel("No registered models yet. Local API is stopped.")
        self._api_summary.setObjectName("StageSubtleDesc")
        self._api_summary.setWordWrap(True)
        self.start_api_btn = QPushButton("Start local API")
        self.start_api_btn.setObjectName("PrimaryButton")
        self.start_api_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_api_btn.clicked.connect(self.start_api_requested.emit)
        col.addWidget(self._api_summary)
        col.addStretch(1)
        col.addWidget(self.start_api_btn)
        return card

    def apply_snapshot(self, snap: HomeSnapshot) -> None:
        self._title_lbl.setText(snap.pipeline_title)
        self._meta_dataset.setText(f"{snap.dataset_name}  ·  target")
        self._meta_target.setText(snap.target_col)
        n = len(snap.runs)
        self._meta_runs.setText(f"·  {n} experiment" + ("" if n == 1 else "s"))
        self._stages.apply_snapshot(snap)
        self._populate_timeline(snap.runs)
        self._populate_metrics(snap.runs)
        self._api_summary.setText(snap.models_api_summary)
        self.start_api_btn.setText("Manage local API" if snap.api_running else "Start local API")

    def _clear_layout(self, lay) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    def _populate_timeline(self, runs: list[HomeRunSummary]) -> None:
        self._clear_layout(self._timeline_box)
        self._timeline_dots.clear()
        if not runs:
            empty = QLabel("No experiments yet. Train a model to start your timeline.")
            empty.setObjectName("StageSubtleDesc")
            empty.setWordWrap(True)
            self._timeline_box.addWidget(empty)
            return
        for idx, run in enumerate(runs[:3]):
            self._timeline_box.addWidget(self._make_timeline_row(run, active=(idx == 0)))

    def _make_timeline_row(self, run: HomeRunSummary, *, active: bool) -> QWidget:
        row_w = QWidget()
        outer = QVBoxLayout(row_w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        dot = StatusDotWidget(active=active, diameter=8, mode=self._mode)
        self._timeline_dots.append(dot)
        right_part = (
            f"{run.primary_label} {run.primary_value:.4f}"
            if run.primary_value is not None
            else run.task_label.lower()
        )
        t = QLabel(f"{run.model_name} · {right_part}")
        t.setObjectName("HomeTimelineTitle")
        top.addWidget(dot, alignment=Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(t, 1)
        m = QLabel(f"{run.timestamp_str} · {run.duration_sec:.1f} s")
        m.setObjectName("HomeTimelineMeta")
        m.setContentsMargins(dot.width() + 8, 0, 0, 0)
        outer.addLayout(top)
        outer.addWidget(m)
        return row_w

    def _populate_metrics(self, runs: list[HomeRunSummary]) -> None:
        self._clear_layout(self._metrics_row)
        metrics = self._pick_metrics_for_card(runs)
        if not metrics:
            for label in ("metric", "mae", "rmse", "score"):
                self._metrics_row.addWidget(self._make_metric_box(label, "—", highlight=False), 1)
            return
        for idx, (key, val_txt) in enumerate(metrics):
            self._metrics_row.addWidget(self._make_metric_box(key, val_txt, highlight=(idx == 0)), 1)

    @staticmethod
    def _pick_metrics_for_card(runs: list[HomeRunSummary]) -> list[tuple[str, str]]:
        for run in runs:
            if run.top_metrics:
                return run.top_metrics
        return []

    def _make_metric_box(self, key: str, val_txt: str, *, highlight: bool) -> QFrame:
        box = QFrame()
        box.setObjectName("HomeMetricBox")
        box.setMinimumWidth(0)
        col = QVBoxLayout(box)
        col.setContentsMargins(10, 10, 10, 10)
        col.setSpacing(4)
        k = QLabel(key)
        k.setObjectName("HomeMetricKey")
        v = QLabel(val_txt)
        v.setObjectName("HomeMetricValPrimary" if highlight else "HomeMetricVal")
        col.addWidget(k)
        col.addWidget(v)
        col.addStretch()
        return box

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._stages.set_theme_mode(mode)
        for dot in self._timeline_dots:
            dot.set_theme_mode(mode)
