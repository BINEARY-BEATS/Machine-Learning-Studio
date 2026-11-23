"""Visible modal progress card for training, AutoML leaderboard, and long jobs."""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.widgets.task_progress_rows import ModelSlotRow, parse_progress_slot


class TaskProgressPanel(QWidget):
    """Centered progress overlay card supporting structured AutoML model checklists."""

    cancel_requested = pyqtSignal()

    def __init__(self, parent=None, mode: ThemeMode = ThemeMode.DARK) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setObjectName("TaskProgressPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._elapsed_s = 0
        self._last_message = "Starting…"
        self._slots: list[ModelSlotRow] = []

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick_elapsed)
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(80)
        self._spin_timer.timeout.connect(self._tick_spinners)

        self._build_ui()
        self.hide()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._card = QFrame()
        self._card.setObjectName("ProgressModalCard")
        self._card.setMinimumWidth(560)
        self._card.setMaximumWidth(620)
        self._card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        lay = QVBoxLayout(self._card)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(10)

        lay.addLayout(self._build_header())
        self._subtitle = QLabel("")
        self._subtitle.setWordWrap(True)
        self._subtitle.setProperty("muted", "true")
        lay.addWidget(self._subtitle)
        lay.addLayout(self._build_progress_row())

        self._bar = QProgressBar()
        self._bar.setObjectName("ProgressBarSlim")
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        lay.addWidget(self._bar)

        self._slots_host = QWidget()
        self._slots_lay = QVBoxLayout(self._slots_host)
        self._slots_lay.setContentsMargins(0, 4, 0, 4)
        self._slots_lay.setSpacing(4)
        self._slots_host.hide()
        lay.addWidget(self._slots_host)

        act_lbl = QLabel("ACTIVITY")
        act_lbl.setObjectName("TrainEyebrow")
        self._log = QListWidget()
        self._log.setObjectName("ProgressLogBox")
        self._log.setMaximumHeight(124)
        self._log.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        lay.addWidget(act_lbl)
        lay.addWidget(self._log)
        lay.addLayout(self._build_footer())
        outer.addWidget(self._card)

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._title = QLabel("Working…")
        tf = QFont()
        tf.setPointSize(13)
        tf.setWeight(QFont.Weight.Bold)
        self._title.setFont(tf)
        self._status_pill = QLabel("• Running")
        self._status_pill.setObjectName("AutoMLStatusPill")
        self._status_pill.setProperty("status", "running")
        self._status_pill.setFixedHeight(24)
        row.addWidget(self._title)
        row.addStretch()
        row.addWidget(self._status_pill, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return row

    def _build_progress_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        self._pct_lbl = QLabel("0%")
        pf = QFont()
        pf.setPointSize(18)
        pf.setWeight(QFont.Weight.Bold)
        self._pct_lbl.setFont(pf)
        self._step = QLabel("Starting…")
        self._step.setProperty("muted", "true")
        self._step.setWordWrap(True)
        self._elapsed = QLabel("Elapsed  0:00")
        ef = QFont("Consolas")
        ef.setPointSize(9)
        self._elapsed.setFont(ef)
        self._elapsed.setProperty("muted", "true")
        row.addWidget(self._pct_lbl)
        row.addWidget(self._step, stretch=1, alignment=Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._elapsed, alignment=Qt.AlignmentFlag.AlignVCenter)
        return row

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addStretch()
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setObjectName("PrepareSecondaryBtn")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self._on_cancel)
        row.addWidget(self._cancel_btn)
        return row

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        for row in self._slots:
            row.set_theme_mode(mode)

    def _format_elapsed(self) -> str:
        m, s = divmod(self._elapsed_s, 60)
        return f"Elapsed  {m}:{s:02d}"

    def _on_cancel(self) -> None:
        self._title.setText("Cancelling…")
        self._step.setText("Stopping after the current step…")
        self._cancel_btn.setEnabled(False)
        self.cancel_requested.emit()

    def _tick_elapsed(self) -> None:
        self._elapsed_s += 1
        self._elapsed.setText(self._format_elapsed())

    def _tick_spinners(self) -> None:
        for row in self._slots:
            row.advance_spinner()

    def _clear_slots(self) -> None:
        while self._slots_lay.count():
            it = self._slots_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._slots.clear()
        self._slots_host.hide()

    def _ensure_slots(self, total: int) -> None:
        if len(self._slots) == total:
            return
        self._clear_slots()
        for idx in range(1, total + 1):
            row = ModelSlotRow(idx, total, mode=self._mode)
            self._slots.append(row)
            self._slots_lay.addWidget(row)
        self._slots_host.show()

    def begin(self, title: str, subtitle: str = "") -> None:
        self._title.setText(title)
        self._subtitle.setText(subtitle)
        self._pct_lbl.setText("0%")
        self._step.setText("Initializing…")
        self._last_message = "Initializing…"
        self._bar.setValue(0)
        self._log.clear()
        self._clear_slots()
        self._elapsed_s = 0
        self._elapsed.setText(self._format_elapsed())
        self._cancel_btn.setEnabled(True)
        if self.parentWidget():
            self.setGeometry(self.parentWidget().rect())
        self._timer.start()
        self._spin_timer.start()
        self.show()
        self.raise_()

    def update(self, percent: int, message: str) -> None:
        val = max(0, min(100, percent))
        self._bar.setValue(val)
        self._pct_lbl.setText(f"{val}%")
        parsed = parse_progress_slot(message)
        if parsed is not None:
            idx, total, name, state, detail = parsed
            self._ensure_slots(total)
            self._slots[idx - 1].update_status(name, state, detail)
            self._step.setText(f"Model {idx} of {total}")
        else:
            self._step.setText(message)
        if message != self._last_message:
            self._append_log_line(message, is_active=(parsed is not None and parsed[3] == "running"))
            self._last_message = message

    def _append_log_line(self, message: str, is_active: bool) -> None:
        muted = QColor(color_token(self._mode, "text_muted"))
        for i in range(self._log.count()):
            self._log.item(i).setForeground(muted)
        item = QListWidgetItem(message)
        if is_active:
            item.setForeground(QColor(color_token(self._mode, "warning")))
        else:
            item.setForeground(muted)
        self._log.addItem(item)
        self._log.scrollToBottom()

    def end(self) -> None:
        self._timer.stop()
        self._spin_timer.stop()
        self.hide()
