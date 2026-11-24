"""Model registry page with empty onboarding view, 2-column table/details, and Local API card."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.metric_color import metric_color
from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.layout_utils import configure_table_header
from ml_studio.gui.pages import models_actions as ma
from ml_studio.gui.pages import models_serve as ms
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.models_widgets import ModelsEmptyView, ModelTableDelegate
from ml_studio.gui.widgets.search_bar import SearchBar
from ml_studio.gui.widgets.verdict_banner import VerdictBanner


class ModelsPage(BasePage):
    predict_requested = pyqtSignal(str)
    report_requested = pyqtSignal()

    def __init__(self, container, parent=None):
        self._registry = None
        self._models = []
        self._filtered_models = []
        self._selected_model = None
        self._mode = ThemeMode.DARK
        self._meta_values: dict[str, QLabel] = {}
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(20, 14, 20, 14)
        self._layout.setSpacing(10)
        self._layout.addLayout(self._build_header())

        self._search = SearchBar("Search models\u2026")
        self._search.search_changed.connect(self._apply_filter)
        self._layout.addWidget(self._search)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(12)
        splitter.addWidget(self._build_left_column())
        splitter.addWidget(self._build_serve_wrapper())
        splitter.setStretchFactor(0, 16)
        splitter.setStretchFactor(1, 10)
        splitter.setSizes([660, 360])
        self._content_splitter = splitter
        self._layout.addWidget(splitter, 1)

        self._empty = ModelsEmptyView(on_go_train=self._goto_train, mode=self._mode, parent=self)
        self._layout.addWidget(self._empty, 1)
        self._empty.hide()

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(2)
        title = QLabel("Models")
        title.setStyleSheet("font-size: 24px; font-weight: 800; background: transparent;")
        self._subtitle = QLabel("No models registered yet")
        self._subtitle.setObjectName("ModelsMutedText")
        left.addWidget(title)
        left.addWidget(self._subtitle)
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.setObjectName("GhostButton")
        self._refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        header.addLayout(left, 1)
        header.addWidget(self._refresh_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        return header

    def _build_left_column(self) -> QWidget:
        col = QWidget()
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self._table_card = self._build_table_card()
        lay.addWidget(self._table_card, 0)
        lay.addWidget(self._build_detail_card(), 1)
        return col

    def _build_table_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("ModelsPanelCard")
        card.setMinimumHeight(86)
        card.setMaximumHeight(180)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(1, 1, 1, 2)
        lay.setSpacing(0)
        self._table = QTableWidget(card)
        self._table.setObjectName("ModelRegistryTable")
        self._table.setColumnCount(8)
        self._table.setHorizontalHeaderLabels(
            ["NAME", "VERSION", "TASK", "SCORE", "DATASET", "DATE", "TAGS", "STATUS"]
        )
        configure_table_header(
            self._table.horizontalHeader(),
            contents_cols=(1, 2, 3, 5, 6, 7),
            stretch_cols=(0, 4),
        )
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.horizontalHeader().setMinimumSectionSize(32)
        self._table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.setMouseTracking(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table_delegate = ModelTableDelegate(mode=self._mode, parent=self._table)
        self._table.setItemDelegate(self._table_delegate)
        self._table.itemSelectionChanged.connect(self._show_detail)
        self._table.cellClicked.connect(lambda _r, _c: self._show_detail())
        lay.addWidget(self._table, 1)
        return card

    def _build_detail_card(self) -> QFrame:
        outer = QFrame()
        outer.setObjectName("ModelsPanelCard")
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(outer)
        scroll.setObjectName("ModelsScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(7)

        top = QHBoxLayout()
        ey = QLabel("MODEL DETAILS", body)
        ey.setObjectName("ModelsEyebrow")
        self._selection_badge = QLabel("Selected", body)
        self._selection_badge.setObjectName("SelectionBadge")
        self._selection_badge.hide()
        top.addWidget(ey)
        top.addStretch(1)
        top.addWidget(self._selection_badge)

        self._detail_title = QLabel("No model selected", body)
        self._detail_title.setStyleSheet("font-size: 18px; font-weight: 800; background: transparent;")
        self._detail_title.setWordWrap(True)
        self._verdict_banner = VerdictBanner(body, mode=self._mode)
        self._detail_actions = self._build_action_grid(body)
        self._detail_meta = QLabel("Compare needs two or more selected models (Ctrl+click).", body)
        self._detail_meta.setObjectName("ModelsMutedText")
        self._detail_meta.setWordWrap(True)

        lay.addLayout(top)
        lay.addWidget(self._detail_title)
        lay.addWidget(self._verdict_banner)
        lay.addLayout(self._build_meta_chips(body))
        lay.addLayout(self._detail_actions)
        lay.addWidget(self._detail_meta)
        lay.addStretch(1)
        scroll.setWidget(body)
        ol.addWidget(scroll)
        return outer

    def _build_meta_chips(self, parent: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        for key, caption in (("task", "Task"), ("score", "Score"), ("version", "Version"), ("dataset", "Dataset")):
            chip = QFrame(parent)
            chip.setObjectName("ModelsMetaChip")
            cl = QVBoxLayout(chip)
            cl.setContentsMargins(10, 7, 10, 7)
            cl.setSpacing(2)
            cap = QLabel(caption, chip)
            cap.setObjectName("ModelsMutedText")
            val = QLabel("\u2014", chip)
            val.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
            cl.addWidget(cap)
            cl.addWidget(val)
            self._meta_values[key] = val
            row.addWidget(chip, 1)
        return row

    def _build_serve_wrapper(self) -> QFrame:
        outer = QFrame()
        outer.setObjectName("ModelsPanelCard")
        outer.setMinimumWidth(346)
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(outer)
        scroll.setObjectName("ModelsScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidgetResizable(True)
        self._serve_card = ms.build_serve_card(self)
        self._serve_card.setObjectName("transparentWidget")
        scroll.setWidget(self._serve_card)
        ol.addWidget(scroll)
        return outer

    def _build_action_grid(self, parent: QWidget) -> QGridLayout:
        grid = QGridLayout()
        grid.setSpacing(7)
        self._btn_predict = QPushButton("Predict", parent)
        self._btn_report = QPushButton("Export report (PDF)", parent)
        self._btn_prod = QPushButton("Mark production", parent)
        self._btn_view = QPushButton("View", parent)
        self._btn_compare = QPushButton("Compare", parent)
        self._btn_export = QPushButton("Export", parent)
        self._btn_rename = QPushButton("Rename", parent)
        self._btn_notes = QPushButton("Notes / tags", parent)
        self._btn_delete = QPushButton("Delete", parent)
        order = (
            (self._btn_predict, "ModelsPrimaryBtn"),
            (self._btn_report, "ModelsCompactBtn"),
            (self._btn_prod, "ModelsProdBtn"),
            (self._btn_view, "ModelsCompactBtn"),
            (self._btn_compare, "ModelsCompactBtn"),
            (self._btn_export, "ModelsCompactBtn"),
            (self._btn_rename, "ModelsCompactBtn"),
            (self._btn_notes, "ModelsCompactBtn"),
            (self._btn_delete, "ModelsDangerBtn"),
        )
        self._action_btns = tuple(btn for btn, _ in order)
        for idx, (btn, obj_name) in enumerate(order):
            btn.setObjectName(obj_name)
            btn.setMinimumHeight(30)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setEnabled(False)
            grid.addWidget(btn, idx // 3, idx % 3)

        self._btn_predict.clicked.connect(self._action_predict)
        self._btn_report.clicked.connect(self.report_requested.emit)
        self._btn_prod.clicked.connect(self._action_production)
        self._btn_view.clicked.connect(self._action_view)
        self._btn_compare.clicked.connect(self._action_compare)
        self._btn_export.clicked.connect(self._action_export)
        self._btn_rename.clicked.connect(self._action_rename)
        self._btn_notes.clicked.connect(self._action_notes)
        self._btn_delete.clicked.connect(self._action_delete)
        return grid

    def _goto_train(self) -> None:
        win = self.window()
        if hasattr(win, "_navigate"):
            win._navigate("train")

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._empty.set_theme_mode(mode)
        self._verdict_banner.set_theme_mode(mode)
        self._table_delegate.set_theme_mode(mode)
        ms.sync_serve_theme(self, mode)
        if self._registry is not None:
            self._apply_filter(self._search.text())

    def refresh(self, registry) -> None:
        self._registry = registry
        self._models = registry.list_models()
        n = len(self._models)
        empty = n == 0
        self._subtitle.setText(
            "No models registered yet"
            if empty
            else f"{n} registered model{'s' if n != 1 else ''} \u00b7 Click a row to select. Ctrl+click to select several and compare."
        )
        self._empty.setVisible(empty)
        self._content_splitter.setVisible(not empty)
        self._apply_filter("" if not empty else self._search.text())

    def _apply_filter(self, query: str) -> None:
        q = query.lower().strip()
        self._filtered_models = [
            m for m in self._models if not q or q in m.name.lower() or q in m.task.value.lower()
        ]
        self._table.setRowCount(len(self._filtered_models))
        for i, model in enumerate(self._filtered_models):
            self._fill_model_row(i, model)
        target_h = min(180, max(82, 34 + 38 * len(self._filtered_models) + 6))
        self._table_card.setFixedHeight(target_h) if len(self._filtered_models) <= 3 else self._table_card.setMinimumHeight(140)
        if len(self._filtered_models) > 3:
            self._table_card.setMaximumHeight(185)
        if self._filtered_models:
            self._table.selectRow(0)
            self._show_detail()
        else:
            self._clear_selection_ui()

    def _primary_score(self, model) -> float | None:
        m = model.metrics or {}
        for key in ("r2", "f1", "accuracy", "silhouette"):
            if isinstance(m.get(key), float):
                return m[key]
        return None

    def _fill_model_row(self, i: int, model) -> None:
        score = self._primary_score(model)
        score_text = f"{score:.4f}" if score is not None else "\u2014"
        name_item = QTableWidgetItem(model.name)
        name_item.setToolTip(model.name)
        self._table.setItem(i, 0, name_item)
        self._table.setItem(i, 1, QTableWidgetItem(f"v{model.version}"))
        self._table.setItem(i, 2, QTableWidgetItem(model.task.value.replace("_", " ").title()))
        score_item = QTableWidgetItem(score_text)
        if score is not None:
            col = metric_color(self._mode, "r2" if model.task.value == "REGRESSION" else "f1", score, model.task.value)
            score_item.setForeground(QColor(col))
        self._table.setItem(i, 3, score_item)
        self._table.setItem(i, 4, QTableWidgetItem(ma.dataset_label(model)))
        self._table.setItem(i, 5, QTableWidgetItem(model.training_timestamp.strftime("%Y-%m-%d")))
        self._table.setItem(i, 6, QTableWidgetItem(", ".join(model.tags) if model.tags else "\u2014"))
        tags = model.tags or []
        status = "archived" if "archived" in tags else ("prod" if "production" in tags else "active")
        status_item = QTableWidgetItem(f"\u25cf {status}")
        if status != "archived":
            status_item.setForeground(QColor(color_token(self._mode, "success")))
        self._table.setItem(i, 7, status_item)
        self._table.setRowHeight(i, 38)

    def _clear_selection_ui(self) -> None:
        self._selected_model = None
        self._detail_title.setText("No model selected")
        for val in self._meta_values.values():
            val.setText("\u2014")
        self._detail_meta.setText("Click a row in the table to select a model.")
        self._verdict_banner.clear()
        self._selection_badge.hide()
        for btn in self._action_btns:
            btn.setEnabled(False)
        ms.update_serve_buttons(self, False)

    def _show_detail(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return self._clear_selection_ui()
        row_idx = rows[0].row()
        if row_idx < 0 or row_idx >= len(self._filtered_models):
            return self._clear_selection_ui()
        model = self._filtered_models[row_idx]
        self._selected_model = model
        n = len(rows)
        self._selection_badge.setText("Selected" if n == 1 else f"{n} models selected")
        self._selection_badge.show()
        self._detail_title.setText(model.name)
        score = self._primary_score(model)
        self._meta_values["task"].setText(model.task.value)
        self._meta_values["score"].setText(f"{score:.4f}" if score is not None else "\u2014")
        self._meta_values["version"].setText(f"v{model.version}")
        self._meta_values["dataset"].setText(ma.dataset_label(model))
        self._detail_meta.setText("Compare needs two or more selected models (Ctrl+click).")
        self._verdict_banner.set_verdict((model.metrics or {}).get("verdict"))
        for btn in self._action_btns:
            btn.setEnabled(True)
        self._btn_compare.setEnabled(n >= 2)
        ms.update_serve_buttons(self, True)

    def _action_rename(self) -> None:
        if getattr(self, "_selected_model", None) and self._registry and ma.rename_model(self, self._registry, self._selected_model):
            self.refresh(self._registry)

    def _action_notes(self) -> None:
        if getattr(self, "_selected_model", None) and self._registry and ma.edit_notes_tags(self, self._registry, self._selected_model):
            self.refresh(self._registry)

    def _action_delete(self) -> None:
        if getattr(self, "_selected_model", None) and self._registry and ma.delete_model(self, self._registry, self._selected_model):
            self.refresh(self._registry)

    def _action_production(self) -> None:
        if getattr(self, "_selected_model", None) and self._registry and ma.mark_production(self, self._registry, self._selected_model):
            self.refresh(self._registry)

    def _action_view(self) -> None:
        if getattr(self, "_selected_model", None):
            ma.view_model_json(self, self._selected_model)

    def _action_compare(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        ma.compare_models(self, [self._filtered_models[r.row()] for r in rows])

    def _action_predict(self) -> None:
        if getattr(self, "_selected_model", None):
            self.predict_requested.emit(self._selected_model.model_id)

    def _action_export(self) -> None:
        if getattr(self, "_selected_model", None) and self._registry:
            ma.export_model(self, self._registry, self._selected_model)

    def stop_server(self) -> None:
        ms.stop_local_server(self)
