"""Dialog showing AutoML leaderboard results."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ml_studio.gui.layout_utils import configure_table_header


class AutoMLLeaderboardDialog(QDialog):
    """Rank / model / CV / test / times — double-click selects a model."""

    model_chosen = pyqtSignal(str)
    tune_best_requested = pyqtSignal(str)

    def __init__(self, entries: list, failures: list | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AutoML leaderboard")
        self.setMinimumSize(640, 360)
        self._entries = list(entries or [])
        self._failures = list(failures or [])
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Double-click a row to train that model with defaults. "
            "Use Tune best with Optuna to open the Tune step."
        )
        hint.setObjectName("TextMuted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._table = QTableWidget()
        self._table.setColumnCount(6)
        self._table.setHorizontalHeaderLabels(
            ["Rank", "Model", "CV mean±std", "Test score", "Train time", "Infer time"]
        )
        configure_table_header(
            self._table.horizontalHeader(),
            contents_cols=(0, 2, 3, 4, 5),
            stretch_cols=(1,),
        )
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.cellDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self._table, 1)
        self._fill()

        if self._failures:
            fail_lbl = QLabel(
                f"{len(self._failures)} model(s) failed: "
                + ", ".join(f"{f.model_name} ({f.error})" for f in self._failures[:3])
            )
            fail_lbl.setObjectName("TextMuted")
            fail_lbl.setWordWrap(True)
            layout.addWidget(fail_lbl)

        row = QHBoxLayout()
        self._tune_btn = QPushButton("Tune best with Optuna")
        self._tune_btn.setObjectName("GhostButton")
        self._tune_btn.setEnabled(bool(self._entries))
        self._tune_btn.clicked.connect(self._on_tune_best)
        row.addWidget(self._tune_btn)
        row.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        close = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close is not None:
            close.clicked.connect(self.reject)
        row.addWidget(buttons)
        layout.addLayout(row)

    def _fill(self) -> None:
        self._table.setRowCount(len(self._entries))
        for i, e in enumerate(self._entries):
            test = f"{e.validation_score:.4f}" if e.validation_score is not None else "—"
            cells = [
                f"#{e.rank}",
                e.model_name,
                f"{e.cv_score:.4f}±{e.cv_std:.4f}",
                test,
                f"{e.training_time:.1f}s",
                f"{e.inference_time * 1000:.1f}ms",
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, e.model_id)
                if col != 1:
                    item.setTextAlignment(
                        int(Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter)
                    )
                self._table.setItem(i, col, item)
        if self._entries:
            self._table.selectRow(0)

    def _selected_model_id(self) -> str:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return self._entries[0].model_id if self._entries else ""
        item = self._table.item(rows[0].row(), 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else ""

    def _on_double_click(self, row: int, _col: int) -> None:
        item = self._table.item(row, 0)
        if item is None:
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid:
            self.model_chosen.emit(str(mid))
            self.accept()

    def _on_tune_best(self) -> None:
        if not self._entries:
            return
        self.tune_best_requested.emit(self._entries[0].model_id)
        self.accept()
