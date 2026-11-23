"""AutoML leaderboard results modal with score bars and guided recommendation."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.train_step_run import build_automl_table, populate_automl_table


def _build_suggestion_html(entries: list, failures: list) -> str:
    if not entries:
        n_fail = len(failures)
        return f"<b>No models completed</b> ({n_fail} failed). Try a different feature set or Check Prepare steps."
    best = entries[0]
    parts = [f"<b>Suggested: {best.model_name}.</b>"]
    if len(entries) >= 2:
        sec = entries[1]
        s1 = best.validation_score if best.validation_score is not None else best.cv_score
        s2 = sec.validation_score if sec.validation_score is not None else sec.cv_score
        if abs(s1 - s2) < 0.015:
            parts.append(f"It is nearly tied with {sec.model_name} (test {s1:.4f} vs {s2:.4f}).")
        else:
            parts.append(f"It leads {sec.model_name} cleanly (test {s1:.4f} vs {s2:.4f}).")
    neg = [e for e in entries if (e.validation_score if e.validation_score is not None else e.cv_score) < 0]
    if neg:
        parts.append(f"{neg[-1].model_name} scores below zero, so it does worse than always predicting the average.")
    if failures:
        parts.append(f"{len(failures)} candidate(s) skipped due to errors.")
    parts.append("Scores come from a quick 3-fold comparison sample, so a full training run may differ.")
    return " ".join(parts)


class AutoMLLeaderboardDialog(QDialog):
    """Completed AutoML leaderboard modal — double-click or click Train to select model."""

    model_chosen = pyqtSignal(str)
    tune_best_requested = pyqtSignal(str)

    def __init__(self, entries: list, failures: list | None = None, parent=None, mode: ThemeMode = ThemeMode.DARK) -> None:
        super().__init__(parent)
        self._mode = mode
        self._entries = list(entries or [])
        self._failures = list(failures or [])
        self.setObjectName("PrepareModal")
        self.setWindowTitle("AutoML leaderboard")
        self.setMinimumSize(760, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)
        lay.addLayout(self._build_header())

        hint = QLabel("Double-click a row to train that model with defaults. Use Tune best with Optuna to open the Tune step.")
        hint.setProperty("muted", "true")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self._table, _delegate = build_automl_table(mode=self._mode)
        populate_automl_table(self._table, self._entries)
        self._table.cellDoubleClicked.connect(self._on_double_click)
        self._table.itemSelectionChanged.connect(self._sync_train_button)
        lay.addWidget(self._table, stretch=1)

        banner = QLabel(_build_suggestion_html(self._entries, self._failures))
        banner.setObjectName("TrainInfoBanner")
        banner.setTextFormat(Qt.TextFormat.RichText)
        banner.setWordWrap(True)
        lay.addWidget(banner)
        lay.addLayout(self._build_footer())
        self._sync_train_button()

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        title = QLabel("AutoML leaderboard")
        tf = QFont()
        tf.setPointSize(13)
        tf.setWeight(QFont.Weight.Bold)
        title.setFont(tf)
        count = len(self._entries)
        pill = QLabel(f"Complete · {count} {'model' if count == 1 else 'models'}")
        pill.setObjectName("AutoMLStatusPill")
        pill.setProperty("status", "complete")
        row.addWidget(title)
        row.addStretch()
        row.addWidget(pill)
        return row

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        self._tune_btn = QPushButton("Tune best with Optuna")
        self._tune_btn.setObjectName("PrepareSecondaryBtn")
        self._tune_btn.setEnabled(bool(self._entries))
        self._tune_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tune_btn.clicked.connect(self._on_tune_best)

        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrepareSecondaryBtn")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.reject)

        self._train_btn = QPushButton("Train model")
        self._train_btn.setObjectName("PrimaryButton")
        constrain_primary_button(self._train_btn)
        self._train_btn.setEnabled(bool(self._entries))
        self._train_btn.clicked.connect(self._on_accept_selected)

        row.addWidget(self._tune_btn)
        row.addStretch()
        row.addWidget(close_btn)
        row.addWidget(self._train_btn)
        return row

    def _selected_row(self) -> int:
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        return rows[0].row() if rows else 0

    def _sync_train_button(self) -> None:
        if not self._entries:
            self._train_btn.setText("Train model")
            return
        r = min(max(self._selected_row(), 0), len(self._entries) - 1)
        self._train_btn.setText(f"Train {self._entries[r].model_name}")

    def _selected_model_id(self) -> str:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return self._entries[0].model_id if self._entries else ""
        item = self._table.item(rows[0].row(), 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else ""

    def _on_accept_selected(self) -> None:
        mid = self._selected_model_id()
        if mid:
            self.model_chosen.emit(mid)
            self.accept()

    def _on_double_click(self, row: int, _col: int) -> None:
        item = self._table.item(row, 0)
        if item and item.data(Qt.ItemDataRole.UserRole):
            self.model_chosen.emit(str(item.data(Qt.ItemDataRole.UserRole)))
            self.accept()

    def _on_tune_best(self) -> None:
        if self._entries:
            self.tune_best_requested.emit(self._entries[0].model_id)
            self.accept()
