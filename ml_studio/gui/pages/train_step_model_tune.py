"""Step 3 (Model & Split) and Step 4 (Hyperparameter Tuning) panels."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.dialogs.step_config_meta import StepIntSpinBox, _paint_spin_arrows
from ml_studio.gui.pages.train_step_task_data import TaskOptionCard

_LINEAR_NAMES = frozenset({"Linear Regression", "Ridge", "Lasso", "ElasticNet", "Logistic Regression"})
_TREE_PREFIXES = ("Random Forest", "Extra Trees", "HistGradientBoosting", "XGBoost", "LightGBM")
_TUNE_SPECS = [
    ("None", "None", "Use the model defaults. Fastest."),
    ("Grid search", "Grid search", "Search every parameter grid combination."),
    ("Optuna", "Optuna", "Search for better settings across several trials. Slower, often more accurate."),
]


class _SpinDoubleTwoDec(QDoubleSpinBox):
    """Fixed 2-decimal spinbox (#StepParamSpin) with painted vector arrows."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setObjectName("StepParamSpin")
        self.setDecimals(2)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spin_arrows(self, self._mode)


def _group_models(model_names: list[str]) -> list[tuple[str, list[str]]]:
    linear, trees, other = [], [], []
    for name in model_names:
        if name in _LINEAR_NAMES:
            linear.append(name)
        elif name.startswith(_TREE_PREFIXES):
            trees.append(name)
        else:
            other.append(name)
    groups: list[tuple[str, list[str]]] = []
    if linear:
        groups.append(("LINEAR", linear))
    if trees:
        groups.append(("TREE ENSEMBLES", trees))
    if other:
        groups.append(("OTHER", other))
    return groups


def _chunk_pills(names: list[str]) -> list[list[str]]:
    rows: list[list[str]] = [[]]
    chars = 0
    for n in names:
        cost = len(n) + 4
        if rows[-1] and chars + cost > 68:
            rows.append([])
            chars = 0
        rows[-1].append(n)
        chars += cost
    return rows


class ModelStepPanel(QWidget):
    """Wizard Step 3: grouped model pills, test-size slider + spin, CV folds, leaderboard."""

    model_selected = pyqtSignal(str)
    split_changed = pyqtSignal()

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._row_count = 0
        self._algo_btns: dict[str, QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(9)

        title = QLabel("Algorithm")
        f = QFont()
        f.setPointSize(12)
        f.setWeight(QFont.Weight.Bold)
        title.setFont(f)
        self._sub = QLabel("Start with a simple baseline, then compare stronger models.")
        self._sub.setProperty("muted", "true")
        lay.addWidget(title)
        lay.addWidget(self._sub)

        self._groups_host = QWidget()
        self._groups_host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._groups_host.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self._groups_lay = QVBoxLayout(self._groups_host)
        self._groups_lay.setContentsMargins(0, 0, 0, 0)
        self._groups_lay.setSpacing(7)
        lay.addWidget(self._groups_host)

        lay.addLayout(self._build_split_row())
        lay.addWidget(self._build_bottom_bar())
        lay.addStretch(1)

    def _build_split_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(18)
        row.addLayout(self._build_test_size_col(), stretch=1)
        row.addLayout(self._build_cv_col(), stretch=1)
        return row

    def _build_test_size_col(self) -> QVBoxLayout:
        left = QVBoxLayout()
        left.setSpacing(6)
        ts_lbl = QLabel("TEST SIZE")
        ts_lbl.setObjectName("TrainEyebrow")
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setObjectName("TrainTestSlider")
        self._slider.setRange(5, 50)
        self._slider.setValue(20)
        self.test_spin = _SpinDoubleTwoDec(mode=self._mode)
        self.test_spin.setRange(0.05, 0.50)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setValue(0.20)
        self.test_spin.setFixedWidth(96)
        self._slider.valueChanged.connect(lambda v: self.test_spin.setValue(round(v / 100.0, 2)))
        self.test_spin.valueChanged.connect(self._on_spin_changed)
        ctrl.addWidget(self._slider, stretch=1)
        ctrl.addWidget(self.test_spin)
        self._rows_hint = QLabel("Adjust fraction reserved for final holdout testing")
        self._rows_hint.setProperty("muted", "true")
        left.addWidget(ts_lbl)
        left.addLayout(ctrl)
        left.addWidget(self._rows_hint)
        return left

    def _build_cv_col(self) -> QVBoxLayout:
        right = QVBoxLayout()
        right.setSpacing(6)
        cv_lbl = QLabel("CV FOLDS")
        cv_lbl.setObjectName("TrainEyebrow")
        self.cv_spin = StepIntSpinBox(mode=self._mode)
        self.cv_spin.setObjectName("StepParamSpin")
        self.cv_spin.setMinimumWidth(80)
        self.cv_spin.setRange(2, 10)
        self.cv_spin.setValue(5)
        self.cv_spin.valueChanged.connect(lambda _v: self.split_changed.emit())
        right.addWidget(cv_lbl)
        right.addWidget(self.cv_spin)
        right.addStretch()
        return right

    def _build_bottom_bar(self) -> QFrame:
        box = QFrame()
        box.setObjectName("TrainStatBox")
        lay = QHBoxLayout(box)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(12)
        self.quick_leaderboard = QCheckBox("Run quick leaderboard")
        self.quick_leaderboard.setObjectName("TrainQuickCheck")
        self.quick_leaderboard.setToolTip("Compare models with leak-free CV (cheapest first) before training.")
        lay.addWidget(self.quick_leaderboard)
        lay.addStretch()

        self._ts_note = QLabel("Forecast horizon and backtest windows appear for Time series only")
        self._ts_note.setProperty("muted", "true")
        self._ts_note.setWordWrap(True)
        self._ts_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._ts_note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._ts_note.setMinimumWidth(80)
        lay.addWidget(self._ts_note, stretch=1)
        self._ts_controls = self._make_ts_controls()
        self._ts_controls.hide()
        lay.addWidget(self._ts_controls)
        return box

    def _make_ts_controls(self) -> QWidget:
        panel = QWidget()
        ts_lay = QHBoxLayout(panel)
        ts_lay.setContentsMargins(0, 0, 0, 0)
        ts_lay.setSpacing(8)
        h_lbl = QLabel("Horizon")
        h_lbl.setProperty("muted", "true")
        self.horizon_spin = StepIntSpinBox(mode=self._mode)
        self.horizon_spin.setObjectName("StepParamSpin")
        self.horizon_spin.setRange(1, 365)
        self.horizon_spin.setValue(14)
        self.horizon_spin.setFixedWidth(74)
        b_lbl = QLabel("Windows")
        b_lbl.setProperty("muted", "true")
        self.backtest_spin = StepIntSpinBox(mode=self._mode)
        self.backtest_spin.setObjectName("StepParamSpin")
        self.backtest_spin.setRange(1, 20)
        self.backtest_spin.setValue(5)
        self.backtest_spin.setFixedWidth(68)
        for w in (h_lbl, self.horizon_spin, b_lbl, self.backtest_spin):
            ts_lay.addWidget(w)
        return panel

    def _on_spin_changed(self, val: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(int(round(val * 100)))
        self._slider.blockSignals(False)
        self._refresh_row_split_text()
        self.split_changed.emit()

    def set_row_count(self, n_rows: int) -> None:
        self._row_count = max(0, int(n_rows))
        self._refresh_row_split_text()

    def _refresh_row_split_text(self) -> None:
        if self._row_count <= 0:
            self._rows_hint.setText(f"{self.test_spin.value():.0%} held out for testing")
            return
        test_n = max(1, int(round(self._row_count * self.test_spin.value())))
        train_n = max(0, self._row_count - test_n)
        self._rows_hint.setText(f"{train_n:,} train rows · {test_n:,} test rows")

    def set_time_series_mode(self, enabled: bool) -> None:
        self.horizon_spin.setEnabled(enabled)
        self.backtest_spin.setEnabled(enabled)
        self._ts_controls.setVisible(enabled)
        self._ts_note.setVisible(not enabled)

    def set_models(self, model_names: list[str], selected: str = "") -> None:
        while self._groups_lay.count():
            it = self._groups_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._algo_btns.clear()
        if model_names:
            self._sub.setText(f"Start with {model_names[0]} as a baseline, then compare stronger models.")
        for group_title, names in _group_models(model_names):
            self._groups_lay.addWidget(self._make_group_box(group_title, names))
        self.set_selected_model(selected or (model_names[0] if model_names else ""))

    def _make_group_box(self, title: str, names: list[str]) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        ey = QLabel(title)
        ey.setObjectName("TrainEyebrow")
        v.addWidget(ey)
        for row_names in _chunk_pills(names):
            hb = QHBoxLayout()
            hb.setSpacing(8)
            for name in row_names:
                btn = QPushButton(name)
                btn.setObjectName("TrainAlgoPill")
                btn.setProperty("selected", "false")
                btn.setFixedHeight(34)
                btn.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _ok=False, n=name: self.model_selected.emit(n))
                self._algo_btns[name] = btn
                hb.addWidget(btn)
            hb.addStretch()
            v.addLayout(hb)
        return box

    def set_selected_model(self, model_name: str) -> None:
        for name, btn in self._algo_btns.items():
            btn.setProperty("selected", "true" if name == model_name else "false")
            if btn.style() is not None:
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.test_spin.set_theme_mode(mode)
        self.cv_spin._mode = mode
        self.horizon_spin._mode = mode
        self.backtest_spin._mode = mode
        for w in (self.cv_spin, self.horizon_spin, self.backtest_spin):
            w.update()


class TuneStepPanel(QWidget):
    """Wizard Step 4: Tuning strategy cards (None / Grid search / Optuna) + trials."""

    tune_selected = pyqtSignal(str)
    trials_changed = pyqtSignal(int)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._cards: dict[str, TaskOptionCard] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        title = QLabel("Hyperparameter tuning")
        f = QFont()
        f.setPointSize(12)
        f.setWeight(QFont.Weight.Bold)
        title.setFont(f)
        sub = QLabel("Decide how much effort to spend finding the best settings.")
        sub.setProperty("muted", "true")
        lay.addWidget(title)
        lay.addWidget(sub)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        for key, label, desc in _TUNE_SPECS:
            card = TaskOptionCard(key, label, desc, badge_text="Selected")
            card.clicked.connect(self.tune_selected.emit)
            self._cards[key] = card
            cards.addWidget(card, stretch=1)
        lay.addLayout(cards)
        lay.addSpacing(4)
        self._add_trials_section(lay)
        lay.addStretch(1)

    def _add_trials_section(self, lay: QVBoxLayout) -> None:
        tr_lbl = QLabel("OPTUNA TRIALS")
        tr_lbl.setObjectName("TrainEyebrow")
        self.tune_trials = StepIntSpinBox(mode=self._mode)
        self.tune_trials.setObjectName("StepParamSpin")
        self.tune_trials.setRange(5, 100)
        self.tune_trials.setValue(20)
        self.tune_trials.setFixedWidth(220)
        self.tune_trials.valueChanged.connect(self.trials_changed.emit)
        self.tune_hint = QLabel("Only used when Optuna is selected.")
        self.tune_hint.setProperty("muted", "true")
        self.tune_hint.setWordWrap(True)
        lay.addWidget(tr_lbl)
        lay.addWidget(self.tune_trials)
        lay.addWidget(self.tune_hint)

    def set_selected_method(self, method_name: str) -> None:
        for key, card in self._cards.items():
            sel = key == method_name
            card.set_selected(sel)
            card.set_suggested(sel)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.tune_trials._mode = mode
        self.tune_trials.update()
