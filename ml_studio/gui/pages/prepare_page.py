"""Prepare page: dataset column role assignment and preprocessing pipeline builder."""

from __future__ import annotations

import logging

import yaml
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.recipes import RECIPES_DIR, apply_recipe, get_available_recipes
from ml_studio.core.schema import ColumnRole, infer_schema
from ml_studio.gui.dialogs.step_config import StepConfigDialog
from ml_studio.gui.dialogs.transform_picker import TransformPickerDialog
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox
from ml_studio.gui.pages.prepare_empty import (
    FlowBreadcrumbBar,
    PrepareEmptyPanel,
    compute_pipeline_warnings,
)
from ml_studio.gui.widgets.pipeline_step import PipelineStepWidget
from ml_studio.gui.widgets.schema_editor import SchemaEditor
from ml_studio.transforms.registry import get as get_transform

log = logging.getLogger(__name__)


class PreparePage(BasePage):
    """Dual-panel preprocessing workspace: Dataset schema + Pipeline steps."""

    preview_requested = pyqtSignal()
    roles_changed = pyqtSignal(dict)

    def __init__(self, container=None, parent=None) -> None:
        self.dataset = None
        self.pipeline = Pipeline()
        self.schema_overrides: dict[str, str] = {}
        self.current_project = None
        self._schema_columns: list = []
        self._mode = ThemeMode.DARK
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(24, 20, 24, 20)
        self._layout.setSpacing(16)
        self._layout.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._build_schema_card(), stretch=1)
        body.addWidget(self._build_pipeline_card(), stretch=1)
        self._layout.addLayout(body, stretch=1)
        self._refresh_ui()

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Prepare")
        font = QFont()
        font.setPointSize(20)
        font.setWeight(QFont.Weight.Bold)
        title.setFont(font)
        sub = QLabel("Set column roles and build preprocessing steps that run before training.")
        sub.setProperty("muted", "true")
        titles.addWidget(title)
        titles.addWidget(sub)
        row.addLayout(titles)
        row.addStretch()

        self._preview_btn = QPushButton("Preview")
        self._preview_btn.setObjectName("PrepareSecondaryBtn")
        self._preview_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preview_btn.clicked.connect(self._on_preview)
        self._save_btn = QPushButton("Save pipeline")
        self._save_btn.setObjectName("PrimaryButton")
        constrain_primary_button(self._save_btn)
        self._save_btn.clicked.connect(self._on_save_pipeline)
        row.addWidget(self._preview_btn)
        row.addWidget(self._save_btn)
        return row

    def _build_schema_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("PreparePanelCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        eyebrow = QLabel("COLUMN ROLES")
        eyebrow.setObjectName("PrepareEyebrow")
        lbl = QLabel("Dataset schema")
        f = QFont()
        f.setPointSize(11)
        f.setWeight(QFont.Weight.Bold)
        lbl.setFont(f)
        titles.addWidget(eyebrow)
        titles.addWidget(lbl)
        hdr.addLayout(titles)
        hdr.addStretch()

        self._feature_pill = QLabel("0 features")
        self._feature_pill.setObjectName("PrepareNeutralPill")
        self._target_pill = QLabel("0 targets")
        self._target_pill.setObjectName("PrepareNeutralPill")
        hdr.addWidget(self._feature_pill)
        hdr.addWidget(self._target_pill)
        lay.addLayout(hdr)

        self._suggest_bar = QWidget()
        self._suggest_lay = QHBoxLayout(self._suggest_bar)
        self._suggest_lay.setContentsMargins(0, 0, 0, 0)
        self._suggest_lay.setSpacing(6)
        self._suggest_bar.hide()
        lay.addWidget(self._suggest_bar)

        self.schema_editor = SchemaEditor()
        self.schema_editor.role_changed.connect(self._on_role_changed)
        lay.addWidget(self.schema_editor, stretch=1)
        return card

    def _build_pipeline_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("PreparePanelCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)
        lay.addLayout(self._build_pipeline_header())

        self._flow_bar = FlowBreadcrumbBar()
        lay.addWidget(self._flow_bar)

        self._empty = PrepareEmptyPanel(mode=self._mode)
        self._empty.recipe_clicked.connect(lambda name: self._load_recipe_by_name(name, confirm=bool(self.pipeline.steps)))
        lay.addWidget(self._empty, stretch=1)

        self._pipeline_list = self._build_step_list()
        lay.addWidget(self._pipeline_list, stretch=1)

        self._warn_banner = QLabel()
        self._warn_banner.setObjectName("PrepareWarnBanner")
        self._warn_banner.setWordWrap(True)
        self._warn_banner.setMinimumWidth(120)
        self._warn_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._warn_banner.hide()
        lay.addWidget(self._warn_banner)

        self._dashed_add_btn = QPushButton("+ Add another step")
        self._dashed_add_btn.setObjectName("PrepareDashedAddBtn")
        self._dashed_add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dashed_add_btn.clicked.connect(self._add_step)
        self._dashed_add_btn.hide()
        lay.addWidget(self._dashed_add_btn)
        return card

    def _build_pipeline_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        title = QLabel("Pipeline steps")
        f = QFont()
        f.setPointSize(11)
        f.setWeight(QFont.Weight.Bold)
        title.setFont(f)
        self._status = QLabel("0 steps")
        self._status.setObjectName("PrepareNeutralPill")
        row.addWidget(title)
        row.addWidget(self._status)
        row.addStretch()

        self._recipe_combo = CleanComboBox(mode=self._mode)
        self._recipe_combo.setObjectName("PrepareRecipeCombo")
        self._recipe_combo.setMinimumWidth(108)
        self._recipe_combo.addItem("Load recipe")
        for r in get_available_recipes():
            self._recipe_combo.addItem(r)
        self._recipe_combo.currentIndexChanged.connect(self._on_recipe_selected)

        self._clear_btn = QPushButton("Clear")
        self._clear_btn.setObjectName("PrepareSecondaryBtn")
        self._clear_btn.setMinimumWidth(56)
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.clicked.connect(self._clear_pipeline)

        self._add_btn = QPushButton("+ Add step")
        self._add_btn.setObjectName("PrimaryButton")
        constrain_primary_button(self._add_btn)
        self._add_btn.clicked.connect(self._add_step)

        row.addWidget(self._recipe_combo)
        row.addWidget(self._clear_btn)
        row.addWidget(self._add_btn)
        return row

    def _build_step_list(self) -> QListWidget:
        lw = QListWidget()
        lw.setObjectName("PipelineStepsList")
        lw.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        lw.setDefaultDropAction(Qt.DropAction.MoveAction)
        lw.setSpacing(8)
        lw.model().rowsMoved.connect(self._on_rows_moved)
        return lw

    def on_show(self) -> None:
        self._refresh_ui()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.schema_editor.set_theme_mode(mode)
        self._recipe_combo.set_theme_mode(mode)
        self._empty.set_theme_mode(mode)
        for i in range(self._pipeline_list.count()):
            w = self._pipeline_list.itemWidget(self._pipeline_list.item(i))
            if isinstance(w, PipelineStepWidget):
                w.set_theme_mode(mode)

    def set_dataset(self, dataset, schema_overrides: dict | None = None) -> None:
        self.dataset = dataset
        if schema_overrides is not None:
            self.schema_overrides = dict(schema_overrides)
        if dataset is None or dataset.dataframe is None:
            self._schema_columns = []
        else:
            self._schema_columns = infer_schema(dataset.dataframe).columns
        self.schema_editor.set_schema(self._schema_columns, self.schema_overrides)
        self._update_role_pills()
        self._refresh_ui()

    def set_project(self, project) -> None:
        self.current_project = project
        overrides = getattr(project, "schema_overrides", None) or {}
        self.schema_overrides = dict(overrides)
        pipeline = getattr(project, "pipeline", None)
        if pipeline is not None:
            self.pipeline = pipeline
        dataset = getattr(project, "dataset", None)
        self.set_dataset(dataset, self.schema_overrides)

    def _update_role_pills(self) -> None:
        roles = [self.schema_overrides.get(c.name, c.role.value) for c in self._schema_columns]
        n_feat = sum(1 for r in roles if r == ColumnRole.FEATURE.value)
        n_tgt = sum(1 for r in roles if r == ColumnRole.TARGET.value)
        self._feature_pill.setText(f"{n_feat} {'feature' if n_feat == 1 else 'features'}")
        self._target_pill.setText(f"{n_tgt} {'target' if n_tgt == 1 else 'targets'}")
        self._target_pill.setObjectName("PrepareTealPill" if n_tgt >= 1 else "PrepareNeutralPill")
        if self._target_pill.style() is not None:
            self._target_pill.style().unpolish(self._target_pill)
            self._target_pill.style().polish(self._target_pill)

    def _on_role_changed(self, col_name: str, new_role: str) -> None:
        self.schema_overrides[col_name] = new_role
        self._update_role_pills()
        self.emit_roles()
        self._mark_dirty()

    def emit_roles(self) -> None:
        self.roles_changed.emit(self.collect_roles())

    def collect_roles(self) -> dict[str, str]:
        return {
            c.name: self.schema_overrides.get(c.name, c.role.value)
            for c in self._schema_columns
        } or dict(self.schema_overrides)

    def apply_role_suggestions(self, suggestions: list) -> None:
        while self._suggest_lay.count():
            item = self._suggest_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not suggestions:
            self._suggest_bar.hide()
            return
        lbl = QLabel("Suggested:")
        lbl.setProperty("muted", "true")
        self._suggest_lay.addWidget(lbl)
        for s in suggestions[:3]:
            btn = QPushButton(f"{s.column} → {s.role}")
            btn.setObjectName("PickerCategoryPill")
            btn.setToolTip(getattr(s, "message", ""))
            btn.clicked.connect(lambda _ok=False, col=s.column, r=s.role: self._apply_suggested_role(col, r))
            self._suggest_lay.addWidget(btn)
        self._suggest_lay.addStretch()
        self._suggest_bar.show()

    def _apply_suggested_role(self, col_name: str, role: str) -> None:
        self.schema_overrides[col_name] = role
        self.schema_editor.set_schema(self._schema_columns, self.schema_overrides)
        self._update_role_pills()
        self.emit_roles()
        self._mark_dirty()

    def _selectable_columns(self) -> list[str]:
        feats = [
            c.name
            for c in self._schema_columns
            if self.schema_overrides.get(c.name, c.role.value) not in (ColumnRole.TARGET.value, ColumnRole.DROP.value)
        ]
        return feats or self._column_names()

    def _add_step(self) -> None:
        picker = TransformPickerDialog(self, mode=self._mode)
        if not picker.exec() or not picker.selected_transform:
            return
        name = picker.selected_transform
        cfg = StepConfigDialog(name, {}, self._selectable_columns(), self, mode=self._mode)
        if cfg.exec():
            cls = get_transform(name)
            step = cls(**cfg.final_params)
            step.enabled = True
            self.pipeline.add(step)
            self._sync_and_refresh()

    def _edit_step(self, index: int) -> None:
        if not (0 <= index < len(self.pipeline.steps)):
            return
        step = self.pipeline.steps[index]
        name = getattr(step, "name", None) or type(step).__name__
        cfg = StepConfigDialog(name, step.params, self._selectable_columns(), self, mode=self._mode)
        if cfg.exec():
            cls = get_transform(name)
            updated = cls(**cfg.final_params)
            updated.enabled = getattr(step, "enabled", True)
            self.pipeline.steps[index] = updated
            self._sync_and_refresh()

    def _toggle_step(self, index: int, enabled: bool) -> None:
        if 0 <= index < len(self.pipeline.steps):
            self.pipeline.steps[index].enabled = enabled
            self._mark_dirty()
            self._refresh_warnings()

    def _move_up(self, index: int) -> None:
        if 0 < index < len(self.pipeline.steps):
            step = self.pipeline.steps.pop(index)
            self.pipeline.steps.insert(index - 1, step)
            self._sync_and_refresh()

    def _move_down(self, index: int) -> None:
        if 0 <= index < len(self.pipeline.steps) - 1:
            step = self.pipeline.steps.pop(index)
            self.pipeline.steps.insert(index + 1, step)
            self._sync_and_refresh()

    def _delete_step(self, index: int) -> None:
        if 0 <= index < len(self.pipeline.steps):
            self.pipeline.steps.pop(index)
            self._sync_and_refresh()

    def _on_rows_moved(self, parent, start, end, dest, row) -> None:
        new_steps = []
        for i in range(self._pipeline_list.count()):
            w = self._pipeline_list.itemWidget(self._pipeline_list.item(i))
            if w and hasattr(w, "step"):
                new_steps.append(w.step)
        if len(new_steps) == len(self.pipeline.steps):
            self.pipeline.steps = new_steps
            self._sync_and_refresh()

    def _on_preview(self) -> None:
        if self.dataset is None:
            self._show_toast("Load a dataset first to preview.", "warning")
            return
        self.preview_requested.emit()

    def _on_save_pipeline(self) -> None:
        self._mark_dirty()
        n = len(self.pipeline.steps)
        self._show_toast(
            f"Pipeline ready for training ({n} step{'s' if n != 1 else ''}). Use File → Save (Ctrl+S) to write the project.",
            "success",
        )

    def _on_recipe_selected(self, idx: int) -> None:
        if idx <= 0:
            return
        recipe_name = self._recipe_combo.currentText()
        self._recipe_combo.blockSignals(True)
        self._recipe_combo.setCurrentIndex(0)
        self._recipe_combo.blockSignals(False)
        self._load_recipe_by_name(recipe_name, confirm=True)

    def _load_recipe_by_name(self, recipe_name: str, confirm: bool = True) -> None:
        if confirm:
            desc = self._recipe_desc(recipe_name)
            ans = QMessageBox.question(
                self,
                "Apply Recipe",
                f"Apply the '{recipe_name}' recipe?\n\n{desc}\n\nThis will replace your current pipeline.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        if self.dataset is None and not self._schema_columns:
            self._show_toast("Load a dataset before applying a recipe.", "warning")
            return
        try:
            self.pipeline = apply_recipe(recipe_name, self._schema_columns_dict())
            for step in self.pipeline.steps:
                if not hasattr(step, "enabled"):
                    step.enabled = True
            self._sync_and_refresh()
            self._show_toast(f"Applied recipe: {recipe_name}", "success")
        except Exception as exc:
            self._show_toast(f"Error applying recipe: {exc}", "danger")

    @staticmethod
    def _recipe_desc(recipe_name: str) -> str:
        path = RECIPES_DIR / f"{recipe_name}.yaml"
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return str(data.get("description") or (data.get("metadata") or {}).get("description") or "Apply this recipe?")
        return "Apply this recipe?"

    def _clear_pipeline(self) -> None:
        self.pipeline = Pipeline()
        self._sync_and_refresh()

    def _sync_and_refresh(self) -> None:
        self._mark_dirty()
        self._refresh_ui()
        win = self.window()
        if hasattr(win, "_sync_sidebar_context"):
            win._sync_sidebar_context()

    def _mark_dirty(self) -> None:
        pm = getattr(self.container, "project_manager", None) if self.container else None
        if pm and pm.current is not None:
            pm.current.pipeline = self.pipeline
            pm.current.schema_overrides = dict(self.schema_overrides)
            pm.current.mark_dirty()
        win = self.window()
        if hasattr(win, "controller"):
            win.controller.mark_project_dirty()

    def _show_toast(self, message: str, variant: str = "default") -> None:
        win = self.window()
        toast = getattr(win, "_toast", None)
        if toast is not None and hasattr(toast, "show_message"):
            toast.show_message(message, variant=variant)

    def _column_names(self) -> list[str]:
        if self.dataset is None:
            return []
        return [str(c) for c in self.dataset.dataframe.columns]

    def _schema_columns_dict(self) -> dict:
        result = {
            c.name: {"role": self.schema_overrides.get(c.name, c.role.value), "kind": c.kind.value}
            for c in self._schema_columns
        }
        if not result and self.dataset is not None:
            for name in self.dataset.dataframe.columns:
                result[str(name)] = {"role": self.schema_overrides.get(str(name), "feature"), "kind": "numeric"}
        return result

    def _refresh_warnings(self) -> None:
        msg = compute_pipeline_warnings(self.pipeline, self._schema_columns)
        self._warn_banner.setText(msg)
        self._warn_banner.setVisible(bool(msg))

    def _refresh_ui(self) -> None:
        n = len(self.pipeline.steps)
        has_steps = n > 0
        self._empty.setVisible(not has_steps)
        self._pipeline_list.setVisible(has_steps)
        self._dashed_add_btn.setVisible(has_steps)
        self._clear_btn.setVisible(has_steps)
        self._clear_btn.setEnabled(has_steps)

        self._status.setText(f"{n} {'step' if n == 1 else 'steps'}")
        self._status.setObjectName("PrepareTealPill" if has_steps else "PrepareNeutralPill")
        if self._status.style() is not None:
            self._status.style().unpolish(self._status)
            self._status.style().polish(self._status)
        self._flow_bar.set_step_count(n)

        self._pipeline_list.clear()
        for idx, step in enumerate(self.pipeline.steps):
            self._append_step_item(idx, step, n)
        self._refresh_warnings()

    def _append_step_item(self, idx: int, step, total: int) -> None:
        item = QListWidgetItem(self._pipeline_list)
        w = PipelineStepWidget(step, idx, total, mode=self._mode)
        w.move_up_requested.connect(lambda _=False, i=idx: self._move_up(i))
        w.move_down_requested.connect(lambda _=False, i=idx: self._move_down(i))
        w.edit_requested.connect(lambda _=False, i=idx: self._edit_step(i))
        w.delete_requested.connect(lambda _=False, i=idx: self._delete_step(i))
        w.toggle_requested.connect(lambda val, i=idx: self._toggle_step(i, val))
        sz = w.sizeHint()
        sz.setHeight(max(70, sz.height()))
        item.setSizeHint(sz)
        self._pipeline_list.setItemWidget(item, w)
