"""Redesigned 5-step Train wizard with live setup sidebar and AutoML integration."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.core.training.registry import MODEL_REGISTRY, get_models_for_task
from ml_studio.core.training.task import TaskType
from ml_studio.core.training.trainer import TrainingConfig
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.train_setup_sidebar import TrainSetupSidebar
from ml_studio.gui.pages.train_step_model_tune import ModelStepPanel, TuneStepPanel
from ml_studio.gui.pages.train_step_run import RunStepPanel, populate_automl_table
from ml_studio.gui.pages.train_step_task_data import DataStepPanel, TaskStepPanel
from ml_studio.gui.widgets.stepper import Stepper

_STEP_SUBTITLES = [
    "Step 1 · Choose the task",
    "Step 2 · Target and features",
    "Step 3 · Algorithm and validation",
    "Step 4 · Tuning",
    "Step 5 · Review and run",
]
_NEXT_LABELS = ["Next: Data", "Next: Model", "Next: Tune", "Next: Run", "Start training"]


class _ActiveStepStack(QStackedWidget):
    """Stacked widget reporting only the active page's size hints cleanly inside scroll."""

    def sizeHint(self):
        w = self.currentWidget()
        return w.sizeHint() if w is not None else super().sizeHint()

    def minimumSizeHint(self):
        w = self.currentWidget()
        return w.minimumSizeHint() if w is not None else super().minimumSizeHint()


class TrainPage(BasePage):
    """5-step ML training wizard matching the Studio design system."""

    STEPS = ["Task", "Data", "Model", "Tune", "Run"]
    train_requested = pyqtSignal()
    automl_requested = pyqtSignal()
    automl_model_chosen = pyqtSignal(str)
    automl_tune_best = pyqtSignal(str)

    _LOCKED_ROLES = frozenset({"id", "group", "weight", "time_index", "drop", "target"})

    def __init__(self, container, parent=None) -> None:
        self._columns: list[str] = []
        self._dataset_name = "No dataset"
        self._role_map: dict[str, str] = {}
        self._group_column: str | None = None
        self._weight_column: str | None = None
        self._time_column: str | None = None
        self._max_visited = 0
        self._last_automl_entries: list = []
        self._mode = ThemeMode.DARK
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(24, 20, 24, 20)
        self._layout.setSpacing(14)
        self._layout.addLayout(self._build_title_bar())

        self._stepper = Stepper(self.STEPS, mode=self._mode)
        self._stepper.step_clicked.connect(self._on_step_clicked)
        self._layout.addWidget(self._stepper)

        self._init_backing_widgets()
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._build_main_card(), stretch=1)
        self._setup_sidebar = TrainSetupSidebar()
        body.addWidget(self._setup_sidebar)
        self._layout.addLayout(body, stretch=1)

        self._connect_signals()
        self._update_models()
        self._on_model_or_tune_changed()
        self._goto_step(0)

    def _build_title_bar(self) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("Train model")
        f = QFont()
        f.setPointSize(20)
        f.setWeight(QFont.Weight.Bold)
        title.setFont(f)
        self._step_sub = QLabel(_STEP_SUBTITLES[0])
        self._step_sub.setProperty("muted", "true")
        col.addWidget(title)
        col.addWidget(self._step_sub)
        return col

    def _init_backing_widgets(self) -> None:
        self._task_combo = QComboBox()
        for task, label in (
            (TaskType.CLASSIFICATION, "CLASSIFICATION"),
            (TaskType.REGRESSION, "REGRESSION"),
            (TaskType.CLUSTERING, "CLUSTERING"),
            (TaskType.ANOMALY_DETECTION, "ANOMALY_DETECTION"),
            (TaskType.TIME_SERIES, "TIME_SERIES (regression models + time CV)"),
        ):
            self._task_combo.addItem(label, task.value)
        self._feature_list = QListWidget()
        self._model_combo = QComboBox()
        self._tune_combo = QComboBox()
        self._tune_combo.addItems(["None", "Grid search", "Optuna"])
        self._train_btn = QPushButton("Start Training")
        self._train_btn.hide()
        self._train_btn.clicked.connect(self.train_requested.emit)

    def _build_main_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("TrainMainCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)

        self._stack = _ActiveStepStack()
        self._stack.currentChanged.connect(lambda _i: self._stack.updateGeometry())
        self._task_panel = TaskStepPanel()
        self._data_panel = DataStepPanel(self._feature_list, mode=self._mode)
        self._model_panel = ModelStepPanel(mode=self._mode)
        self._tune_panel = TuneStepPanel(mode=self._mode)
        self._run_panel = RunStepPanel(mode=self._mode)
        self._alias_subwidgets()
        for panel in (self._task_panel, self._data_panel, self._model_panel, self._tune_panel, self._run_panel):
            panel.setContentsMargins(0, 0, 10, 0)
            self._stack.addWidget(panel)
        scroll = QScrollArea()
        scroll.setObjectName("TrainScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._stack)
        lay.addWidget(scroll, stretch=1)
        lay.addWidget(self._build_footer())
        return card

    def _alias_subwidgets(self) -> None:
        self._target_combo = self._data_panel.target_combo
        self._dataset_label = self._data_panel.dataset_label
        self._prepare_label = self._data_panel.prepare_label
        self._test_spin = self._model_panel.test_spin
        self._cv_spin = self._model_panel.cv_spin
        self._horizon_spin = self._model_panel.horizon_spin
        self._backtest_spin = self._model_panel.backtest_spin
        self._quick_leaderboard = self._model_panel.quick_leaderboard
        self._tune_trials = self._tune_panel.tune_trials
        self._tune_hint = self._tune_panel.tune_hint
        self._automl_btn = self._run_panel.automl_btn
        self._automl_status = self._run_panel.automl_status
        self._automl_table = self._run_panel.automl_table
        self._automl_tune_btn = self._run_panel.automl_tune_btn
        sg = self._run_panel.summary_grid
        self._sum_task, self._sum_dataset, self._sum_target = sg.sum_task, sg.sum_dataset, sg.sum_target
        self._sum_features, self._sum_prep, self._sum_model = sg.sum_features, sg.sum_prep, sg.sum_model
        self._sum_tune, self._sum_split, self._sum_forecast = sg.sum_tune, sg.sum_split, sg.sum_forecast

    def _build_footer(self) -> QFrame:
        wrap = QFrame()
        wrap.setObjectName("TrainFooterSep")
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 12, 0, 0)
        self._back_btn = QPushButton("Back")
        self._back_btn.setObjectName("PrepareSecondaryBtn")
        self._back_btn.setMinimumHeight(34)
        self._back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._back_btn.clicked.connect(self._prev_step)
        self._step_counter = QLabel("Step 1 of 5")
        self._step_counter.setProperty("muted", "true")
        self._step_counter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._next_btn = QPushButton("Next: Data")
        self._next_btn.setObjectName("PrimaryButton")
        self._next_btn.setMinimumHeight(34)
        constrain_primary_button(self._next_btn)
        self._next_btn.clicked.connect(self._next_step)
        row.addWidget(self._back_btn)
        row.addStretch()
        row.addWidget(self._step_counter)
        row.addStretch()
        row.addWidget(self._next_btn)
        return wrap

    def _connect_signals(self) -> None:
        self._task_combo.currentIndexChanged.connect(self._on_task_combo_changed)
        self._task_panel.task_selected.connect(self._select_task_value)
        self._target_combo.currentTextChanged.connect(self._on_target_changed)
        self._feature_list.itemChanged.connect(lambda _it: self._refresh_summary())
        self._model_combo.currentTextChanged.connect(self._on_model_or_tune_changed)
        self._model_panel.model_selected.connect(lambda name: self._model_combo.setCurrentText(name))
        self._model_panel.split_changed.connect(self._refresh_summary)
        self._horizon_spin.valueChanged.connect(self._refresh_summary)
        self._backtest_spin.valueChanged.connect(self._refresh_summary)
        self._tune_combo.currentTextChanged.connect(self._on_model_or_tune_changed)
        self._tune_panel.tune_selected.connect(lambda m: self._tune_combo.setCurrentText(m))
        self._tune_trials.valueChanged.connect(self._on_model_or_tune_changed)
        self._data_panel.prepare_link_clicked.connect(self._open_prepare_page)
        self._run_panel.automl_requested.connect(self.automl_requested.emit)
        self._run_panel.automl_row_activated.connect(self._on_automl_row_activated)
        self._run_panel.tune_best_clicked.connect(self._emit_tune_best)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._stepper.set_theme_mode(mode)
        self._data_panel.set_theme_mode(mode)
        self._model_panel.set_theme_mode(mode)
        self._tune_panel.set_theme_mode(mode)
        self._run_panel.set_theme_mode(mode)

    def _select_task_value(self, task_val: str) -> None:
        idx = self._task_combo.findData(task_val)
        if idx >= 0:
            self._task_combo.setCurrentIndex(idx)

    def _on_task_combo_changed(self) -> None:
        self._task_panel.set_selected_task(self.get_task().value)
        self._update_models()

    def _on_target_changed(self) -> None:
        self._data_panel.sync_from_feature_list(self._target_combo.currentText())
        self._refresh_summary()

    def _open_prepare_page(self) -> None:
        win = self.window()
        if hasattr(win, "_navigate"):
            win._navigate("prepare")

    def _refresh_prepare_label(self) -> None:
        win = self.window()
        prepare = (getattr(win, "_pages", None) or {}).get("prepare")
        if prepare is None:
            return
        steps = getattr(getattr(prepare, "pipeline", None), "steps", None) or []
        if not steps:
            teal = color_token(self._mode, "primary")
            self._prepare_label.setText(
                f'No preprocessing steps yet. Optional: open <a href="prepare" style="color:{teal};font-weight:600;text-decoration:none;">Prepare</a> '
                "to add imputation, encoding or scaling. Training will use the raw prepared features."
            )
            return
        active = sum(1 for s in steps if getattr(s, "enabled", True))
        self._prepare_label.setText(f"Prepare pipeline: {active} enabled / {len(steps)} total steps will run before the model.")

    def set_dataset(self, name: str, columns: list[str], suggested_target: str, suggested_task: TaskType) -> None:
        self._columns = list(columns)
        self._dataset_name = name
        self._dataset_label.setText(f"{name} · {len(columns):,} columns loaded")
        self._target_combo.blockSignals(True)
        self._target_combo.clear()
        self._target_combo.addItems(columns)
        if suggested_target in columns:
            self._target_combo.setCurrentText(suggested_target)
        self._target_combo.blockSignals(False)

        self._populate_feature_list(columns, suggested_target)
        self._task_panel.set_suggestion(suggested_task.value, suggested_target)
        idx = self._task_combo.findData(suggested_task.value)
        if idx >= 0:
            self._task_combo.setCurrentIndex(idx)
        if self._role_map:
            self.apply_roles(self._role_map)
        else:
            self._data_panel.sync_from_feature_list(self._target_combo.currentText())
        self._update_models()
        self._refresh_summary()

    def _populate_feature_list(self, columns: list[str], target: str) -> None:
        self._feature_list.blockSignals(True)
        self._feature_list.clear()
        for col in columns:
            item = QListWidgetItem(col)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if col != target else Qt.CheckState.Unchecked)
            self._feature_list.addItem(item)
        self._feature_list.blockSignals(False)

    def apply_roles(self, roles: dict[str, str]) -> None:
        self._role_map = dict(roles or {})
        self._group_column = next((c for c, r in self._role_map.items() if r == "group"), None)
        self._weight_column = next((c for c, r in self._role_map.items() if r == "weight"), None)
        self._time_column = next((c for c, r in self._role_map.items() if r == "time_index"), None)
        target = next((c for c, r in self._role_map.items() if r == "target"), None)
        if target and target in self._columns:
            self._target_combo.setCurrentText(target)
        self._apply_role_locks(target)
        self._task_panel.set_suggestion(self.get_task().value, target or self._target_combo.currentText())
        self._data_panel.sync_from_feature_list(self._target_combo.currentText())
        self._refresh_summary()

    def _apply_role_locks(self, target: str | None) -> None:
        self._feature_list.blockSignals(True)
        for i in range(self._feature_list.count()):
            item = self._feature_list.item(i)
            col, role = item.text(), self._role_map.get(item.text(), "feature")
            was_locked = not bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
            if role in self._LOCKED_ROLES:
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                item.setToolTip(f"Role '{role}' — excluded from model features")
            else:
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                item.setToolTip("")
                if col == target:
                    item.setCheckState(Qt.CheckState.Unchecked)
                elif was_locked:
                    item.setCheckState(Qt.CheckState.Checked)
        self._feature_list.blockSignals(False)

    def build_config(self) -> TrainingConfig | None:
        task = self.get_task()
        unsupervised = task in (TaskType.CLUSTERING, TaskType.ANOMALY_DETECTION)
        target = self._target_combo.currentText()
        features = self._selected_features(target, unsupervised)
        if (not features and task != TaskType.TIME_SERIES) or (not unsupervised and not target):
            return None
        if (task == TaskType.TIME_SERIES and not self._time_column) or not self._model_combo.currentText():
            return None
        model_id = next((k for k, v in MODEL_REGISTRY.items() if v.name == self._model_combo.currentText()), "linear_regression")
        tune_method = "none" if unsupervised else {"None": "none", "Grid search": "grid", "Optuna": "optuna"}.get(self._tune_combo.currentText(), "none")
        has_time = bool(self._time_column) or task == TaskType.TIME_SERIES
        return TrainingConfig(
            task=task, model_id=model_id, target_column=target or (features[0] if features else ""),
            feature_columns=features, test_size=float(self._test_spin.value()), cv_splits=int(self._cv_spin.value()),
            tune_method=tune_method, tune_trials=int(self._tune_trials.value()), is_time_series=has_time,
            group_column=self._group_column, weight_column=self._weight_column, time_column=self._time_column,
            horizon=int(self._horizon_spin.value()), backtest_windows=int(self._backtest_spin.value()),
        )

    def _selected_features(self, target: str, unsupervised: bool) -> list[str]:
        return [
            self._feature_list.item(i).text()
            for i in range(self._feature_list.count())
            if self._feature_list.item(i).checkState() == Qt.CheckState.Checked
            and (unsupervised or self._feature_list.item(i).text() != target)
            and self._role_map.get(self._feature_list.item(i).text(), "feature") == "feature"
        ]

    def validate_step(self, index: int) -> str | None:
        if index <= 0:
            return None
        if index >= 1 and not self._columns:
            return "Import a dataset on the Data page first."
        is_ts = self._current_task_value() == TaskType.TIME_SERIES.value
        if index >= 2 and is_ts and not self._time_column:
            return "TIME_SERIES requires a column with role 'time_index'. Set a time_index role on the Prepare page first."
        if index >= 2 and self._columns:
            err = self._validate_data_cols(is_ts)
            if err:
                return err
        if index >= 2 and not self._model_combo.currentText():
            return "Select a model algorithm."
        if index >= 3 and self._tune_combo.currentText() == "Optuna":
            try:
                import optuna  # noqa: F401
            except ImportError:
                return "Optuna is not installed. Choose None/Grid, or: pip install optuna"
        return "Finish Task, Data, and Model before training." if (index >= 4 and self.build_config() is None) else None

    def _validate_data_cols(self, is_ts: bool) -> str | None:
        target = self._target_combo.currentText()
        feats = [self._feature_list.item(i).text() for i in range(self._feature_list.count()) if self._feature_list.item(i).checkState() == Qt.CheckState.Checked and self._feature_list.item(i).text() != target]
        unsup = self._current_task_value() in (TaskType.CLUSTERING.value, TaskType.ANOMALY_DETECTION.value)
        if not unsup and not is_ts and (not target or not feats):
            return "Select a target column and at least one feature."
        if is_ts and not target:
            return "Select a target column to forecast."
        if unsup and not feats:
            return "Select at least one feature column."
        return None

    def _update_models(self) -> None:
        task = self.get_task()
        self._model_panel.set_time_series_mode(task == TaskType.TIME_SERIES)
        models = get_models_for_task(task) or (get_models_for_task(TaskType.REGRESSION) if task == TaskType.TIME_SERIES else [])
        names = [m.name for m in models]
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        self._model_combo.addItems(names)
        self._model_combo.blockSignals(False)
        self._model_panel.set_models(names, self._model_combo.currentText())
        self._on_model_or_tune_changed()

    def _on_model_or_tune_changed(self, *_args) -> None:
        method = self._tune_combo.currentText()
        self._model_panel.set_selected_model(self._model_combo.currentText())
        self._tune_panel.set_selected_method(method)
        self._tune_trials.setEnabled(method == "Optuna")
        model_id = next((k for k, v in MODEL_REGISTRY.items() if v.name == self._model_combo.currentText()), None)
        space = MODEL_REGISTRY[model_id].hyperparameters if model_id else {}
        if method == "None":
            self._tune_hint.setText("Only used when Optuna is selected. Uses model defaults (fastest).")
        elif not space:
            self._tune_hint.setText("This model has no registered search space — tuning will be skipped.")
        elif method == "Optuna":
            self._tune_hint.setText(f"Optuna will search: {', '.join(space.keys())} ({self._tune_trials.value()} trials).")
        else:
            self._tune_hint.setText(f"Grid search over: {', '.join(space.keys())}.")
        self._refresh_summary()

    def _dataset_row_count(self) -> int:
        win = self.window()
        ctrl = getattr(win, "controller", None)
        ds = getattr(ctrl, "current_dataset", None)
        return int(getattr(ds, "row_count", 0) or 0)

    def _summary_prepare_text(self) -> str:
        win = self.window()
        prepare = (getattr(win, "_pages", None) or {}).get("prepare")
        if prepare is None:
            return "None"
        steps = getattr(getattr(prepare, "pipeline", None), "steps", None) or []
        if not steps:
            return "None"
        active = sum(1 for s in steps if getattr(s, "enabled", True))
        return f"{active} of {len(steps)} steps"

    def _refresh_summary(self) -> None:
        n_rows = self._dataset_row_count()
        if n_rows > 0:
            self._model_panel.set_row_count(n_rows)
        self._refresh_prepare_label()
        config, prep_txt = self.build_config(), self._summary_prepare_text()
        self._run_panel.summary_grid.set_forecast_visible(self.get_task() == TaskType.TIME_SERIES)
        if not config:
            self._fill_empty_summary(prep_txt)
            return
        tune_txt = {"none": "None", "grid": "Grid search", "optuna": f"Optuna ({config.tune_trials} trials)"}.get(config.tune_method, config.tune_method)
        split_txt = f"{config.test_size:.0%} test · {config.cv_splits}-fold CV"
        self._sum_task.setText(config.task.value)
        self._sum_dataset.setText(self._dataset_name)
        self._sum_target.setText(config.target_column)
        self._sum_features.setText(str(len(config.feature_columns)))
        self._sum_prep.setText(prep_txt)
        self._sum_model.setText(self._model_combo.currentText())
        self._sum_tune.setText(tune_txt)
        self._sum_split.setText(split_txt)
        self._sum_forecast.setText(f"horizon={config.horizon} · {config.backtest_windows} windows · time={config.time_column}" if config.task == TaskType.TIME_SERIES else "—")
        self._setup_sidebar.update_values({
            "task": config.task.value, "dataset": self._dataset_name, "target": config.target_column,
            "features": str(len(config.feature_columns)), "prepare": prep_txt,
            "model": self._model_combo.currentText(), "tuning": tune_txt, "split": split_txt,
        }, self._max_visited)

    def _fill_empty_summary(self, prep_txt: str) -> None:
        self._sum_task.setText(self.get_task().value)
        self._sum_dataset.setText(self._dataset_name)
        self._sum_target.setText(self._target_combo.currentText() or "Select target and features")
        self._sum_features.setText("—")
        self._sum_prep.setText(prep_txt)
        self._sum_model.setText("—")
        self._sum_tune.setText("—")
        self._sum_split.setText("—")
        self._sum_forecast.setText(f"horizon={self._horizon_spin.value()} · {self._backtest_spin.value()} windows" if self.get_task() == TaskType.TIME_SERIES else "—")
        self._setup_sidebar.update_values({"task": self.get_task().value, "dataset": self._dataset_name}, self._max_visited)

    def set_automl_busy(self, busy: bool, message: str = "") -> None:
        self._automl_btn.setEnabled(not busy)
        self._automl_btn.setText("Running AutoML…" if busy else "Run AutoML leaderboard")
        if busy:
            self._automl_status.setText(message or "Comparing models…")
            self._automl_table.setRowCount(0)
            self._run_panel.sync_empty_state()
        elif message:
            self._automl_status.setText(message)

    def wants_quick_leaderboard(self) -> bool:
        return bool(self._quick_leaderboard.isChecked())

    def set_quick_leaderboard(self, checked: bool) -> None:
        self._quick_leaderboard.setChecked(checked)

    def select_model_id(self, model_id: str) -> bool:
        meta = MODEL_REGISTRY.get(model_id)
        if meta is None or (idx := self._model_combo.findText(meta.name)) < 0:
            return False
        self._model_combo.setCurrentIndex(idx)
        return True

    def enable_optuna_tune(self) -> None:
        idx = self._tune_combo.findText("Optuna")
        if idx >= 0:
            self._tune_combo.setCurrentIndex(idx)

    def show_automl_leaderboard(self, entries: list, failures: list | None = None) -> None:
        self._last_automl_entries = list(entries or [])
        self._automl_tune_btn.setEnabled(bool(entries))
        if not entries:
            n_fail = len(failures or [])
            self._automl_table.setRowCount(0)
            self._automl_status.setText(f"No models completed ({n_fail} failed)." if n_fail else "No models completed.")
            self._run_panel.sync_empty_state()
            return
        best = entries[0]
        fail_note = f"  ·  {len(failures)} failed" if failures else ""
        self._automl_status.setText(f"Best: {best.model_name}  ·  CV {best.cv_score:.4f}±{best.cv_std:.4f}{fail_note}  ·  double-click to select")
        populate_automl_table(self._automl_table, entries)
        self._run_panel.sync_empty_state()

    def _on_automl_row_activated(self, row: int, _col: int) -> None:
        item = self._automl_table.item(row, 0)
        if item and item.data(Qt.ItemDataRole.UserRole):
            self.automl_model_chosen.emit(str(item.data(Qt.ItemDataRole.UserRole)))

    def _emit_tune_best(self) -> None:
        if self._last_automl_entries:
            self.automl_tune_best.emit(self._last_automl_entries[0].model_id)

    def on_show(self) -> None:
        self._refresh_summary()
        self._run_panel.sync_empty_state()

    def _on_step_clicked(self, index: int) -> None:
        if index > self._stepper.current_index():
            err = self.validate_step(index)
            if err:
                QMessageBox.warning(self, "Complete this step", err)
                return
        self._goto_step(index)

    def _goto_step(self, index: int) -> None:
        self._max_visited = max(self._max_visited, index)
        self._stack.setCurrentIndex(index)
        self._stepper.set_current(index)
        self._step_sub.setText(_STEP_SUBTITLES[index])
        self._step_counter.setText(f"Step {index + 1} of {len(self.STEPS)}")
        self._back_btn.setEnabled(index > 0)
        self._next_btn.setText(_NEXT_LABELS[index])
        self._setup_sidebar.setVisible(index < len(self.STEPS) - 1)
        self._refresh_summary()
        if index == len(self.STEPS) - 1:
            self._run_panel.sync_empty_state()

    def _next_step(self) -> None:
        idx = self._stepper.current_index()
        if idx >= len(self.STEPS) - 1:
            self.train_requested.emit()
            return
        err = self.validate_step(idx + 1)
        if err:
            QMessageBox.warning(self, "Complete this step", err)
            return
        self._goto_step(idx + 1)

    def _prev_step(self) -> None:
        self._goto_step(max(self._stepper.current_index() - 1, 0))

    def get_target_column(self) -> str:
        return self._target_combo.currentText()

    def get_task(self) -> TaskType:
        data = self._task_combo.currentData()
        return TaskType(data) if data else TaskType(self._task_combo.currentText().split(" ")[0])

    def _current_task_value(self) -> str:
        data = self._task_combo.currentData()
        return str(data) if data else self._task_combo.currentText().split(" ")[0]

    def get_model_name(self) -> str:
        return self._model_combo.currentText()
