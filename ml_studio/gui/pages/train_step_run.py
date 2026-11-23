"""Step 5 (Review & Run) panel plus shared AutoML leaderboard table and delegate."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyledItemDelegate,
    QStyle,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.pages.train_setup_sidebar import SummaryStatGrid

ROLE_IS_BEST = Qt.ItemDataRole.UserRole + 2
ROLE_SCORE_VAL = Qt.ItemDataRole.UserRole + 3


def _qcolor(hex_str: str, alpha: int = 255) -> QColor:
    c = QColor(hex_str)
    c.setAlpha(alpha)
    return c


class AutoMLScoreDelegate(QStyledItemDelegate):
    """Paints the inline Best badge (col 1) and proportional Test Score bar (col 3)."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def paint(self, painter: QPainter, option, index) -> None:
        if index.column() == 1 and index.data(ROLE_IS_BEST):
            self._paint_best_model(painter, option, index)
            return
        if index.column() == 3:
            self._paint_score_bar(painter, option, index)
            return
        painter.save()
        self._paint_row_bg(painter, option, index)
        painter.restore()
        opt = QStyleOptionViewItem(option)
        opt.state &= ~(QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_HasFocus)
        super().paint(painter, opt, index)

    def _paint_row_bg(self, painter: QPainter, option, index) -> None:
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, _qcolor(color_token(self._mode, "primary"), 34))
        elif index.row() == 0:
            painter.fillRect(option.rect, _qcolor(color_token(self._mode, "primary"), 16))

    def _paint_best_model(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_row_bg(painter, option, index)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        rect = QRectF(option.rect)
        f = QFont(painter.font())
        f.setWeight(QFont.Weight.DemiBold)
        painter.setFont(f)
        painter.setPen(QColor(color_token(self._mode, "text")))
        txt_w = min(painter.fontMetrics().horizontalAdvance(text), int(rect.width() - 56))
        painter.drawText(QRectF(rect.left() + 8, rect.top(), txt_w, rect.height()), Qt.AlignmentFlag.AlignVCenter, text)

        pill = QRectF(rect.left() + 18 + txt_w, rect.center().y() - 9, 40, 18)
        primary = color_token(self._mode, "primary")
        painter.setPen(_qcolor(primary, 130))
        painter.setBrush(_qcolor(primary, 36))
        painter.drawRoundedRect(pill, 5.0, 5.0)
        bf = QFont(painter.font())
        bf.setPointSize(8)
        bf.setWeight(QFont.Weight.Bold)
        painter.setFont(bf)
        painter.setPen(QColor(primary))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, "Best")
        painter.restore()

    def _paint_score_bar(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_row_bg(painter, option, index)
        val = index.data(ROLE_SCORE_VAL)
        rect = QRectF(option.rect)
        if val is None:
            painter.setPen(QColor(color_token(self._mode, "text_muted")))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "—")
            painter.restore()
            return
        score = float(val)
        bar_w = max(36.0, rect.width() - 84.0)
        track = QRectF(rect.left() + 8, rect.center().y() - 3.0, bar_w, 6.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, "surface_raised")))
        painter.drawRoundedRect(track, 3.0, 3.0)
        frac = max(0.0, min(1.0, score))
        if frac > 0.01:
            fill = QRectF(track.left(), track.top(), max(4.0, track.width() * frac), 6.0)
            painter.setBrush(QColor(color_token(self._mode, "primary")))
            painter.drawRoundedRect(fill, 3.0, 3.0)
        f = QFont("Consolas")
        f.setPointSize(9)
        f.setWeight(QFont.Weight.DemiBold)
        painter.setFont(f)
        painter.setPen(QColor(color_token(self._mode, "danger" if score < 0 else "text")))
        painter.drawText(QRectF(track.right() + 10, rect.top(), 62, rect.height()), Qt.AlignmentFlag.AlignVCenter, f"{score:.4f}")
        painter.restore()


def build_automl_table(mode: ThemeMode = ThemeMode.DARK) -> tuple[QTableWidget, AutoMLScoreDelegate]:
    """Create shared 6-column AutoML leaderboard table with Best/score-bar delegate."""
    table = QTableWidget(0, 6)
    table.setObjectName("AutoMLTable")
    table.setHorizontalHeaderLabels(["RANK", "MODEL", "CV MEAN ± STD", "TEST SCORE", "TRAIN", "INFER"])
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setAlternatingRowColors(False)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    hdr = table.horizontalHeader()
    hdr.setFixedHeight(36)
    hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    for col, w in ((0, 62), (2, 154), (3, 162), (4, 68), (5, 76)):
        hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(col, w)

    delegate = AutoMLScoreDelegate(mode=mode, parent=table)
    table.setItemDelegate(delegate)
    return table, delegate


def populate_automl_table(table: QTableWidget, entries: list) -> None:
    """Fill table with LeaderboardEntry items preserving model_id in col 0 UserRole."""
    table.setRowCount(len(entries))
    mono = QFont("Consolas")
    mono.setPointSize(9)
    for i, e in enumerate(entries):
        val_txt = f"{e.validation_score:.4f}" if e.validation_score is not None else "—"
        cells = [
            f"#{e.rank}",
            e.model_name,
            f"{e.cv_score:.4f}±{e.cv_std:.4f}",
            val_txt,
            f"{e.training_time:.1f}s",
            f"{e.inference_time * 1000:.1f}ms",
        ]
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, e.model_id)
            if col == 1:
                item.setData(ROLE_IS_BEST, i == 0)
            if col == 3:
                item.setData(ROLE_SCORE_VAL, float(e.validation_score) if e.validation_score is not None else None)
            if col != 1:
                item.setFont(mono)
            table.setItem(i, col, item)
        table.setRowHeight(i, 38)
    if entries:
        table.selectRow(0)


class RunStepPanel(QWidget):
    """Wizard Step 5: Ready-to-train 4x2 summary grid + embedded AutoML leaderboard."""

    automl_requested = pyqtSignal()
    automl_row_activated = pyqtSignal(int, int)
    tune_best_clicked = pyqtSignal()

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        title = QLabel("Ready to train")
        tf = QFont()
        tf.setPointSize(12)
        tf.setWeight(QFont.Weight.Bold)
        title.setFont(tf)
        sub = QLabel("Review your setup, then start. Training runs on this computer.")
        sub.setProperty("muted", "true")
        lay.addWidget(title)
        lay.addWidget(sub)

        self.summary_grid = SummaryStatGrid()
        lay.addWidget(self.summary_grid)

        lay.addSpacing(4)
        lay.addLayout(self._build_automl_header())
        self.automl_table, self._delegate = build_automl_table(mode=self._mode)
        self.automl_table.setMinimumHeight(150)
        self.automl_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.automl_table.cellDoubleClicked.connect(self.automl_row_activated.emit)
        self._empty_overlay = QLabel("No results yet", self.automl_table.viewport())
        self._empty_overlay.setProperty("muted", "true")
        self._empty_overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.automl_table, stretch=1)

        self.automl_tune_btn = QPushButton("Tune best with Optuna")
        self.automl_tune_btn.setObjectName("PrepareSecondaryBtn")
        self.automl_tune_btn.setMinimumHeight(32)
        self.automl_tune_btn.setEnabled(False)
        self.automl_tune_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.automl_tune_btn.clicked.connect(self.tune_best_clicked.emit)
        lay.addWidget(self.automl_tune_btn, alignment=Qt.AlignmentFlag.AlignLeft)

    def _build_automl_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        left = QVBoxLayout()
        left.setSpacing(2)
        hdr = QLabel("AutoML leaderboard")
        hf = QFont()
        hf.setPointSize(11)
        hf.setWeight(QFont.Weight.Bold)
        hdr.setFont(hf)
        self.automl_status = QLabel("Run AutoML to compare models. Double-click a row to select it.")
        self.automl_status.setProperty("muted", "true")
        left.addWidget(hdr)
        left.addWidget(self.automl_status)

        self.automl_btn = QPushButton("Run AutoML leaderboard")
        self.automl_btn.setObjectName("PrepareSecondaryBtn")
        self.automl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.automl_btn.setToolTip("Runs in the background (UI stays responsive). Leak-free CV, cheapest models first.")
        self.automl_btn.clicked.connect(self.automl_requested.emit)
        row.addLayout(left)
        row.addStretch()
        row.addWidget(self.automl_btn, alignment=Qt.AlignmentFlag.AlignVCenter)
        return row

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_empty_overlay()

    def sync_empty_state(self) -> None:
        self._empty_overlay.setVisible(self.automl_table.rowCount() == 0)
        self._position_empty_overlay()

    def _position_empty_overlay(self) -> None:
        vp = self.automl_table.viewport()
        self._empty_overlay.setGeometry(0, 0, vp.width(), vp.height())

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._delegate.set_theme_mode(mode)
        self.automl_table.viewport().update()
