"""Model registry with full-width table, Model details panel, action grid, and Local API card."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.metric_color import metric_color
from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.app.theme_tokens import palette_for
from ml_studio.gui.layout_utils import configure_table_header
from ml_studio.gui.pages import models_actions as ma
from ml_studio.gui.pages import models_serve as ms
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.evaluate_tabs import _blend
from ml_studio.gui.widgets.empty_state import EmptyState
from ml_studio.gui.widgets.search_bar import SearchBar
from ml_studio.gui.widgets.verdict_banner import VerdictBanner


class _ModelRowDelegate(QStyledItemDelegate):
    """Paints #ModelRegistryTable rows cleanly without Windows selection indicator bars."""

    def __init__(self, mode: ThemeMode = ThemeMode.LIGHT, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def sizeHint(self, option, index) -> QSize:
        sh = super().sizeHint(option, index)
        return QSize(sh.width() + 26, max(36, sh.height()))

    def paint(self, painter: QPainter, option, index) -> None:
        p = palette_for(self._mode)
        painter.save()
        rect = option.rect
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected:
            painter.fillRect(rect, _blend(p.surface, p.primary, 0.14))
            if index.column() == 0:
                painter.fillRect(rect.left(), rect.top() + 2, 3, max(4, rect.height() - 4), QColor(p.primary))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, _blend(p.surface, p.surface_raised, 0.55))
        else:
            painter.fillRect(rect, QColor(p.surface))
        painter.setPen(QPen(QColor(p.border_subtle), 1))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())
        fg = index.data(Qt.ItemDataRole.ForegroundRole)
        painter.setPen(fg.color() if fg is not None else QColor(p.text if index.column() in (0, 3) else p.text_muted))
        f = QFont(option.font)
        f.setWeight(QFont.Weight.DemiBold if index.column() == 0 else QFont.Weight.Normal)
        painter.setFont(f)
        txt = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        painter.drawText(rect.adjusted(10, 0, -10, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, txt)
        painter.restore()


class ModelsPage(BasePage):
    predict_requested = pyqtSignal(str)
    report_requested = pyqtSignal()

    def __init__(self, container, parent=None):
        self._registry = None
        self._models = []
        self._filtered_models = []
        self._mode = ThemeMode.LIGHT
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(20, 16, 20, 16)
        self._layout.setSpacing(10)
        self._layout.addLayout(self._build_header())

        self._search = SearchBar("Search models…")
        self._search.search_changed.connect(self._apply_filter)
        self._layout.addWidget(self._search)

        hint = QLabel("Click a row to select a model. Hold Ctrl and click to select several for Compare.")
        hint.setObjectName("TextMuted")
        hint.setWordWrap(True)
        self._layout.addWidget(hint)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        splitter.addWidget(self._build_table_card())
        splitter.addWidget(self._build_bottom_panels())
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        splitter.setSizes([168, 430])
        self._content_splitter = splitter
        self._layout.addWidget(splitter, 1)

        self._empty = EmptyState("No models registered", "Train a model to populate the registry.", icon_name="clipboard")
        self._layout.addWidget(self._empty, 1)
        self._selected_model = None

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        title = QLabel("Model Registry")
        title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.setObjectName("GhostButton")
        self._refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self._refresh_btn)
        return header

    def _build_table_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("ModelsPanelCard")
        card.setMinimumHeight(140)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)
        ey = QLabel("REGISTERED MODELS", card)
        ey.setObjectName("ModelsEyebrow")
        self._table = QTableWidget(card)
        self._table.setObjectName("ModelRegistryTable")
        self._table.setColumnCount(8)
        self._table.setHorizontalHeaderLabels(["NAME", "VERSION", "TASK", "SCORE", "DATASET", "DATE", "TAGS", "STATUS"])
        configure_table_header(
            self._table.horizontalHeader(),
            contents_cols=(1, 2, 3, 5, 6, 7),
            stretch_cols=(0, 4),
        )
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.horizontalHeader().setMinimumSectionSize(56)
        self._table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.setMouseTracking(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table_delegate = _ModelRowDelegate(mode=self._mode, parent=self._table)
        self._table.setItemDelegate(self._table_delegate)
        self._table.itemSelectionChanged.connect(self._show_detail)
        self._table.cellClicked.connect(lambda _r, _c: self._show_detail())
        lay.addWidget(ey)
        lay.addWidget(self._table, 1)
        return card

    def _build_bottom_panels(self) -> QWidget:
        row = QWidget()
        split = QHBoxLayout(row)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(12)
        split.addWidget(self._build_detail_card(), 11)
        split.addWidget(self._build_serve_wrapper(), 10)
        return row

    def _build_detail_card(self) -> QFrame:
        outer = QFrame()
        outer.setObjectName("ModelsPanelCard")
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(outer)
        scroll.setObjectName("ModelsScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(10)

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
        self._detail_title.setStyleSheet("font-size: 18px; font-weight: 700; background: transparent;")
        self._detail_title.setWordWrap(True)
        self._verdict_banner = VerdictBanner(body, mode=self._mode)
        self._detail_meta = QLabel("Click a row in the table to select a model.", body)
        self._detail_meta.setWordWrap(True)
        self._detail_meta.setObjectName("TextMuted")

        self._detail_actions = self._build_action_grid(body)
        lay.addLayout(top)
        lay.addWidget(self._detail_title)
        lay.addWidget(self._verdict_banner)
        lay.addWidget(self._detail_meta)
        lay.addLayout(self._detail_actions)
        lay.addStretch(1)
        scroll.setWidget(body)
        ol.addWidget(scroll)
        return outer

    def _build_serve_wrapper(self) -> QFrame:
        outer = QFrame()
        outer.setObjectName("ModelsPanelCard")
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(outer)
        scroll.setObjectName("ModelsScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(14, 12, 14, 12)
        self._serve_card = ms.build_serve_card(self)
        self._serve_card.setObjectName("transparentWidget")
        if self._serve_card.layout() is not None:
            self._serve_card.layout().setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self._serve_card)
        lay.addStretch(1)
        scroll.setWidget(body)
        ol.addWidget(scroll)
        return outer

    def _build_action_grid(self, parent: QWidget) -> QGridLayout:
        grid = QGridLayout()
        grid.setSpacing(8)
        self._btn_predict = QPushButton("Predict", parent)
        self._btn_report = QPushButton("Export report (PDF)", parent)
        self._btn_prod = QPushButton("Mark production", parent)
        self._btn_view = QPushButton("View", parent)
        self._btn_compare = QPushButton("Compare", parent)
        self._btn_export = QPushButton("Export", parent)
        self._btn_rename = QPushButton("Rename", parent)
        self._btn_notes = QPushButton("Notes/Tags", parent)
        self._btn_delete = QPushButton("Delete", parent)
        self._action_btns = (
            self._btn_view,
            self._btn_compare,
            self._btn_predict,
            self._btn_export,
            self._btn_report,
            self._btn_rename,
            self._btn_notes,
            self._btn_delete,
            self._btn_prod,
        )
        grid_order = (
            (self._btn_predict, "ModelsPrimaryBtn"),
            (self._btn_report, "ModelsCompactBtn"),
            (self._btn_prod, "ModelsCompactBtn"),
            (self._btn_view, "ModelsCompactBtn"),
            (self._btn_compare, "ModelsCompactBtn"),
            (self._btn_export, "ModelsCompactBtn"),
            (self._btn_rename, "ModelsCompactBtn"),
            (self._btn_notes, "ModelsCompactBtn"),
            (self._btn_delete, "ModelsDangerBtn"),
        )
        for idx, (btn, obj_name) in enumerate(grid_order):
            btn.setObjectName(obj_name)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setEnabled(False)
            grid.addWidget(btn, idx // 3, idx % 3)

        self._btn_view.clicked.connect(self._action_view)
        self._btn_compare.clicked.connect(self._action_compare)
        self._btn_predict.clicked.connect(self._action_predict)
        self._btn_export.clicked.connect(self._action_export)
        self._btn_report.clicked.connect(self.report_requested.emit)
        self._btn_rename.clicked.connect(self._action_rename)
        self._btn_notes.clicked.connect(self._action_notes)
        self._btn_delete.clicked.connect(self._action_delete)
        self._btn_prod.clicked.connect(self._action_production)
        return grid

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._empty.set_theme_mode(mode)
        self._verdict_banner.set_theme_mode(mode)
        self._table_delegate.set_theme_mode(mode)
        if self._registry is not None:
            self._apply_filter(self._search.text())

    def refresh(self, registry) -> None:
        self._registry = registry
        self._models = registry.list_models()
        empty = len(self._models) == 0
        self._empty.setVisible(empty)
        self._content_splitter.setVisible(not empty)
        self._apply_filter("")

    def _apply_filter(self, query: str) -> None:
        q = query.lower().strip()
        self._filtered_models = [
            m for m in self._models if not q or q in m.name.lower() or q in m.task.value.lower()
        ]
        self._table.setRowCount(len(self._filtered_models))
        for i, model in enumerate(self._filtered_models):
            self._fill_model_row(i, model)
        if self._filtered_models:
            self._table.selectRow(0)
            self._show_detail()
        else:
            self._clear_selection_ui()

    def _fill_model_row(self, i: int, model) -> None:
        score = model.metrics.get("r2") or model.metrics.get("f1") or model.metrics.get("accuracy") or model.metrics.get("silhouette")
        score_text = f"{score:.4f}" if isinstance(score, float) else "—"
        name_item = QTableWidgetItem(model.name)
        name_item.setToolTip(model.name)
        self._table.setItem(i, 0, name_item)
        self._table.setItem(i, 1, QTableWidgetItem(f"v{model.version}"))
        self._table.setItem(i, 2, QTableWidgetItem(model.task.value.replace("_", " ").title()))
        score_item = QTableWidgetItem(score_text)
        if isinstance(score, float):
            color = metric_color(self._mode, "r2" if model.task.value == "REGRESSION" else "f1", score, model.task.value)
            score_item.setForeground(QColor(color))
        self._table.setItem(i, 3, score_item)
        self._table.setItem(i, 4, QTableWidgetItem(ma.dataset_label(model)))
        self._table.setItem(i, 5, QTableWidgetItem(model.training_timestamp.strftime("%Y-%m-%d")))
        self._table.setItem(i, 6, QTableWidgetItem(", ".join(model.tags) if model.tags else "—"))
        status = "archived" if "archived" in (model.tags or []) else "active"
        status_item = QTableWidgetItem(status)
        if status == "active":
            status_item.setForeground(QColor(color_token(self._mode, "success")))
        self._table.setItem(i, 7, status_item)
        self._table.setRowHeight(i, 36)

    def _clear_selection_ui(self) -> None:
        self._selected_model = None
        self._detail_title.setText("No model selected")
        self._detail_meta.setText("Click a row in the table to select a model.")
        self._verdict_banner.clear()
        self._selection_badge.hide()
        for btn in self._action_btns:
            btn.setEnabled(False)
        ms.update_serve_buttons(self, False)

    def _show_detail(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            self._clear_selection_ui()
            return
        row_idx = rows[0].row()
        if row_idx < 0 or row_idx >= len(self._filtered_models):
            self._clear_selection_ui()
            return
        self._selected_model = self._filtered_models[row_idx]
        n = len(rows)
        self._selection_badge.setText("Selected" if n == 1 else f"{n} models selected")
        self._selection_badge.show()
        self._detail_title.setText(self._selected_model.name)
        task = self._selected_model.task.value
        score = (
            self._selected_model.metrics.get("r2")
            or self._selected_model.metrics.get("f1")
            or self._selected_model.metrics.get("accuracy")
            or self._selected_model.metrics.get("silhouette")
        )
        score_txt = f"{score:.4f}" if isinstance(score, float) else "—"
        ds_lbl = ma.dataset_label(self._selected_model)
        self._detail_meta.setText(
            f"Task: {task}  ·  Score: {score_txt}  ·  Version: v{self._selected_model.version}  ·  Dataset: {ds_lbl}\n"
            "View opens details. Compare needs 2+ rows (Ctrl+click)."
        )
        self._verdict_banner.set_verdict((self._selected_model.metrics or {}).get("verdict"))
        for btn in self._action_btns:
            btn.setEnabled(True)
        self._btn_compare.setEnabled(n >= 1)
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
