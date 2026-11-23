"""Step 1 (Task) and Step 2 (Data: target and features) panels for TrainPage."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.core.training.task import TaskType
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox

_TASK_SPECS: list[tuple[TaskType, str, str, int, int]] = [
    (TaskType.CLASSIFICATION, "Classification", "Predict a category, such as spam or not spam.", 0, 0),
    (TaskType.REGRESSION, "Regression", "Predict a number, such as a house price.", 0, 1),
    (TaskType.CLUSTERING, "Clustering", "Group similar rows together without labels.", 0, 2),
    (TaskType.ANOMALY_DETECTION, "Anomaly detection", "Find rows that look unusual.", 1, 0),
    (TaskType.TIME_SERIES, "Time series", "Forecast future values. Uses regression models with time-based cross-validation.", 1, 1),
]


class TaskOptionCard(QFrame):
    """Selectable option card with optional badge pill (e.g. Suggested / Selected)."""

    clicked = pyqtSignal(str)

    def __init__(self, task_val: str, title: str, desc: str, badge_text: str = "Suggested", parent=None) -> None:
        super().__init__(parent)
        self._task_val = task_val
        self.setObjectName("TrainOptionCard")
        self.setProperty("selected", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(104)
        self._build_ui(title, desc, badge_text)

    def _build_ui(self, title: str, desc: str, badge_text: str) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(6)
        top = QHBoxLayout()
        self._title_lbl = QLabel(title)
        self._title_lbl.setObjectName("TrainOptionTitle")
        self._title_lbl.setProperty("selected", "false")
        self._badge = QLabel(badge_text)
        self._badge.setObjectName("TrainTaskBadge")
        self._badge.hide()
        top.addWidget(self._title_lbl)
        top.addStretch()
        top.addWidget(self._badge)
        lay.addLayout(top)
        desc_lbl = QLabel(desc)
        desc_lbl.setProperty("muted", "true")
        desc_lbl.setWordWrap(True)
        desc_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        lay.addWidget(desc_lbl)
        lay.addStretch()

    def set_selected(self, selected: bool) -> None:
        val = "true" if selected else "false"
        for w in (self, self._title_lbl):
            w.setProperty("selected", val)
            if w.style() is not None:
                w.style().unpolish(w)
                w.style().polish(w)

    def set_suggested(self, suggested: bool) -> None:
        self._badge.setVisible(suggested)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._task_val)
        super().mousePressEvent(event)


class TaskStepPanel(QWidget):
    """Wizard Step 1: pick problem type with smart suggestion rationale."""

    task_selected = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cards: dict[str, TaskOptionCard] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        title = QLabel("What do you want to do?")
        f = QFont()
        f.setPointSize(12)
        f.setWeight(QFont.Weight.Bold)
        title.setFont(f)
        sub = QLabel("Pick the kind of problem. You can change it later.")
        sub.setProperty("muted", "true")
        lay.addWidget(title)
        lay.addWidget(sub)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        for task, label, desc, r, c in _TASK_SPECS:
            card = TaskOptionCard(task.value, label, desc)
            card.clicked.connect(self.task_selected.emit)
            self._cards[task.value] = card
            grid.addWidget(card, r, c)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        lay.addLayout(grid)

        self._banner = QLabel("Regression is suggested for continuous numeric targets.")
        self._banner.setObjectName("TrainInfoBanner")
        self._banner.setWordWrap(True)
        lay.addWidget(self._banner)
        lay.addStretch(1)

    def set_selected_task(self, task_val: str) -> None:
        for val, card in self._cards.items():
            card.set_selected(val == task_val)

    def set_suggestion(self, task_val: str, target_name: str) -> None:
        for val, card in self._cards.items():
            card.set_suggested(val == task_val)
        col_part = f"set in Prepare, {target_name}," if target_name else "detected"
        if task_val == TaskType.REGRESSION.value:
            msg = f"Regression is suggested because the target role {col_part} is a continuous number."
        elif task_val == TaskType.CLASSIFICATION.value:
            msg = f"Classification is suggested because the target role {col_part} contains discrete classes."
        else:
            msg = f"{task_val.replace('_', ' ').capitalize()} is suggested for the current dataset."
        self._banner.setText(msg)


class FeatureChipButton(QPushButton):
    """Checkbox chip drawing a custom teal vector checkmark box + feature name."""

    def __init__(self, col_name: str, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(col_name, parent)
        self._col_name = col_name
        self._mode = mode
        self._locked = False
        self.setObjectName("TrainFeatureChip")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(36)
        self.setText("")

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def set_locked(self, locked: bool, reason: str = "") -> None:
        self._locked = locked
        self.setEnabled(not locked)
        self.setProperty("locked", "true" if locked else "false")
        self.setToolTip(reason)
        if self.style() is not None:
            self.style().unpolish(self)
            self.style().polish(self)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(10.0, (self.height() - 16.0) / 2.0, 16.0, 16.0)
        checked = self.isChecked() and not self._locked
        primary = color_token(self._mode, "primary")
        painter.setBrush(QColor(primary if checked else color_token(self._mode, "surface_raised")))
        painter.setPen(QPen(QColor(primary if checked else color_token(self._mode, "border")), 1.2))
        painter.drawRoundedRect(box, 4.0, 4.0)
        if checked:
            self._paint_check(painter, box)
        txt_key = "text_disabled" if self._locked else "text"
        painter.setPen(QColor(color_token(self._mode, txt_key)))
        painter.drawText(QRectF(34.0, 0.0, self.width() - 42.0, float(self.height())), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._col_name)

    def _paint_check(self, painter: QPainter, box: QRectF) -> None:
        pen = QPen(QColor(color_token(self._mode, "on_primary")), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx, cy = box.center().x(), box.center().y()
        path = QPainterPath()
        path.moveTo(cx - 3.6, cy + 0.2)
        path.lineTo(cx - 1.0, cy + 2.8)
        path.lineTo(cx + 3.8, cy - 2.6)
        painter.drawPath(path)


class DataStepPanel(QWidget):
    """Wizard Step 2: Target dropdown, 4-column feature toggle grid, Prepare hint."""

    prepare_link_clicked = pyqtSignal()

    def __init__(self, feature_list: QListWidget, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._feature_list = feature_list
        self._chips: dict[str, FeatureChipButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        title = QLabel("Target and features")
        f = QFont()
        f.setPointSize(12)
        f.setWeight(QFont.Weight.Bold)
        title.setFont(f)
        self.dataset_label = QLabel("Import a dataset on the Data page.")
        self.dataset_label.setProperty("muted", "true")
        lay.addWidget(title)
        lay.addWidget(self.dataset_label)

        tgt_lbl = QLabel("TARGET")
        tgt_lbl.setObjectName("TrainEyebrow")
        self.target_combo = CleanComboBox(mode=self._mode)
        self.target_combo.setFixedHeight(36)
        lay.addWidget(tgt_lbl)
        lay.addWidget(self.target_combo)

        self._build_features_header(lay)
        self._grid_host = QWidget()
        self._grid_host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self._grid_host)
        lay.addWidget(scroll, stretch=1)

        self._build_prepare_box(lay)

    def _build_features_header(self, lay: QVBoxLayout) -> None:
        row = QHBoxLayout()
        self._feat_eyebrow = QLabel("FEATURES · 0 OF 0 SELECTED")
        self._feat_eyebrow.setObjectName("TrainEyebrow")
        sel_all = QPushButton("Select all")
        sel_all.setObjectName("TrainLinkBtn")
        sel_all.setCursor(Qt.CursorShape.PointingHandCursor)
        sel_all.clicked.connect(lambda: self._bulk_set_features(True))
        dot = QLabel("·")
        dot.setProperty("muted", "true")
        clr = QPushButton("Clear")
        clr.setObjectName("TrainLinkBtn")
        clr.setCursor(Qt.CursorShape.PointingHandCursor)
        clr.clicked.connect(lambda: self._bulk_set_features(False))
        row.addWidget(self._feat_eyebrow)
        row.addStretch()
        row.addWidget(sel_all)
        row.addWidget(dot)
        row.addWidget(clr)
        lay.addLayout(row)

    def _build_prepare_box(self, lay: QVBoxLayout) -> None:
        box = QFrame()
        box.setObjectName("TrainNoticeDashed")
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        self.prepare_label = QLabel()
        self.prepare_label.setProperty("muted", "true")
        self.prepare_label.setWordWrap(True)
        self.prepare_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.prepare_label.linkActivated.connect(lambda _u: self.prepare_link_clicked.emit())
        v.addWidget(self.prepare_label)
        lay.addWidget(box)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.target_combo.set_theme_mode(mode)
        for chip in self._chips.values():
            chip.set_theme_mode(mode)

    def sync_from_feature_list(self, target_name: str = "") -> None:
        while self._grid.count():
            it = self._grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for r in range(self._grid.rowCount()):
            self._grid.setRowStretch(r, 0)
        self._chips.clear()
        tgt = target_name or self.target_combo.currentText()
        shown, checked_cnt, eligible_cnt = 0, 0, 0
        for idx in range(self._feature_list.count()):
            item = self._feature_list.item(idx)
            if tgt and item.text() == tgt:
                continue
            chip = self._make_chip_from_item(item)
            self._chips[item.text()] = chip
            if chip.isEnabled():
                eligible_cnt += 1
                if chip.isChecked():
                    checked_cnt += 1
            self._grid.addWidget(chip, shown // 4, shown % 4)
            shown += 1
        for c in range(4):
            self._grid.setColumnStretch(c, 1)
        self._grid.setRowStretch((shown + 3) // 4, 1)
        self._feat_eyebrow.setText(f"FEATURES · {checked_cnt} OF {eligible_cnt} SELECTED")

    def _make_chip_from_item(self, item) -> FeatureChipButton:
        chip = FeatureChipButton(item.text(), mode=self._mode)
        locked = not bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
        chip.setChecked(item.checkState() == Qt.CheckState.Checked)
        chip.set_locked(locked, item.toolTip())
        chip.toggled.connect(lambda on, it=item: self._on_chip_toggled(it, on))
        return chip

    def _on_chip_toggled(self, item, checked: bool) -> None:
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._refresh_count_label()

    def _bulk_set_features(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._feature_list.blockSignals(True)
        for i in range(self._feature_list.count()):
            item = self._feature_list.item(i)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                item.setCheckState(state)
        self._feature_list.blockSignals(False)
        self.sync_from_feature_list()
        if self._feature_list.count():
            self._feature_list.itemChanged.emit(self._feature_list.item(0))

    def _refresh_count_label(self) -> None:
        eligible = sum(1 for c in self._chips.values() if c.isEnabled())
        selected = sum(1 for c in self._chips.values() if c.isEnabled() and c.isChecked())
        self._feat_eyebrow.setText(f"FEATURES · {selected} OF {eligible} SELECTED")
