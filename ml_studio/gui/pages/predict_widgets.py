"""Reusable Predict page widgets: underline tab bar, alert banner, drop zone, and importance bar chart."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token


def _icon_pen(hex_color: str) -> QPen:
    pen = QPen(QColor(hex_color), 2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


class PredictUnderlineTabs(QWidget):
    """Underline tab bar + QStackedWidget with optional inline pill badge on a tab."""

    changed = pyqtSignal(int)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._buttons: list[QPushButton] = []
        self._current = 0
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        self._bar_frame = QFrame(self)
        self._bar_frame.setObjectName("PredTabsHeaderSep")
        self._bar = QHBoxLayout(self._bar_frame)
        self._bar.setContentsMargins(0, 0, 0, 0)
        self._bar.setSpacing(18)
        self._bar.addStretch()
        self._stack = QStackedWidget(self)
        root.addWidget(self._bar_frame)
        root.addWidget(self._stack, 1)

    def add_tab(self, label: str, page: QWidget, badge: str = "") -> int:
        idx = self._stack.addWidget(page)
        slot = QWidget(self._bar_frame)
        slot_lay = QHBoxLayout(slot)
        slot_lay.setContentsMargins(0, 0, 0, 0)
        slot_lay.setSpacing(6)
        btn = QPushButton(label, slot)
        btn.setObjectName("PredTabBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setProperty("active", idx == 0)
        btn.clicked.connect(lambda _=False, i=idx: self._select(i, emit=True))
        slot_lay.addWidget(btn)
        if badge:
            chip = QLabel(badge, slot)
            chip.setObjectName("PredTabBadge")
            chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            slot_lay.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        self._bar.insertWidget(self._bar.count() - 1, slot)
        self._buttons.append(btn)
        return idx

    def _select(self, index: int, emit: bool = False) -> None:
        if not (0 <= index < self._stack.count()):
            return
        self._current = index
        self._stack.setCurrentIndex(index)
        for i, btn in enumerate(self._buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if emit:
            self.changed.emit(index)

    def set_index(self, index: int) -> None:
        self._select(index, emit=False)

    def current_index(self) -> int:
        return self._current

    def widget(self, index: int) -> QWidget | None:
        return self._stack.widget(index)

    def count(self) -> int:
        return self._stack.count()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        for btn in self._buttons:
            btn.style().unpolish(btn)
            btn.style().polish(btn)


class InlineAlertBanner(QFrame):
    """Error or warning alert banner with optional 'Technical details' drawer & action button."""

    action_clicked = pyqtSignal()

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._variant = "error"
        self._details = ""
        self._open = False
        self.setObjectName("PredErrorBanner")
        self.setVisible(False)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(10)
        self._glyph = QLabel("!", self)
        self._glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._glyph.setFixedWidth(16)
        self._glyph.setStyleSheet("font-weight: 700; font-size: 13px; background: transparent;")
        col = QVBoxLayout()
        col.setSpacing(3)
        self._headline = QLabel("", self)
        self._headline.setWordWrap(True)
        self._headline.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
        self._details_btn = QPushButton("Technical details ▾", self)
        self._details_btn.setObjectName("PredDetailsBtn")
        self._details_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._details_btn.clicked.connect(self._toggle_details)
        self._details_lbl = QLabel("", self)
        self._details_lbl.setWordWrap(True)
        self._details_lbl.setStyleSheet("font-size: 11px; background: transparent;")
        self._details_lbl.setVisible(False)
        col.addWidget(self._headline)
        col.addWidget(self._details_btn)
        col.addWidget(self._details_lbl)
        self._action_btn = QPushButton("", self)
        self._action_btn.setObjectName("GhostButton")
        self._action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._action_btn.clicked.connect(self.action_clicked.emit)
        self._action_btn.setVisible(False)
        root.addWidget(self._glyph, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(col, 1)
        root.addWidget(self._action_btn, 0, Qt.AlignmentFlag.AlignVCenter)

    def _toggle_details(self) -> None:
        self._open = not self._open
        self._details_lbl.setVisible(self._open and bool(self._details))
        self._details_btn.setText("Technical details ▴" if self._open else "Technical details ▾")

    def show_message(self, headline: str, details: str = "", variant: str = "error", action_text: str = "") -> None:
        self._variant = variant
        self._details = details.strip()
        self._open = False
        self.setObjectName("PredWarnBanner" if variant == "warning" else "PredErrorBanner")
        self.style().unpolish(self)
        self.style().polish(self)
        col_key = "warning" if variant == "warning" else "danger"
        self._glyph.setStyleSheet(f"color: {color_token(self._mode, col_key)}; font-weight: 700; font-size: 13px; background: transparent;")
        self._headline.setStyleSheet(f"color: {color_token(self._mode, 'text')}; font-size: 12px; font-weight: 600; background: transparent;")
        self._details_lbl.setStyleSheet(f"color: {color_token(self._mode, 'text_muted')}; font-size: 11px; background: transparent;")
        self._headline.setText(headline)
        self._details_lbl.setText(self._details)
        self._details_lbl.setVisible(False)
        self._details_btn.setVisible(bool(self._details))
        self._details_btn.setText("Technical details ▾")
        self._action_btn.setText(action_text)
        self._action_btn.setVisible(bool(action_text))
        self.setVisible(True)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        if self.isVisible():
            self.show_message(self._headline.text(), self._details, self._variant, self._action_btn.text())


class UploadTrayIcon(QWidget):
    """Crisp painted upload tray/arrow vector icon for Batch dropzone."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setFixedSize(26, 26)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(_icon_pen(color_token(self._mode, "primary")))
        p.drawLine(QPointF(13, 16), QPointF(13, 5))
        p.drawLine(QPointF(9, 9), QPointF(13, 5))
        p.drawLine(QPointF(17, 9), QPointF(13, 5))
        for a, b in ((QPointF(5, 16), QPointF(5, 21)), (QPointF(5, 21), QPointF(21, 21)), (QPointF(21, 21), QPointF(21, 16))):
            p.drawLine(a, b)


class BarChartIcon(QWidget):
    """Crisp painted 3-bar chart icon for Explain empty state."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setFixedSize(26, 26)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(_icon_pen(color_token(self._mode, "primary")))
        p.drawLine(QPointF(5, 21), QPointF(21, 21))
        for x, top in ((8, 12), (13, 6), (18, 15)):
            p.drawLine(QPointF(x, 21), QPointF(x, top))


class FeatureDropZone(QFrame):
    """Dashed CSV / Parquet drag-and-drop card with embedded Select button."""

    file_dropped = pyqtSignal(str)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setObjectName("PredDropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(240)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 24, 20, 24)
        lay.setSpacing(8)
        lay.addStretch(1)
        icon_box = QFrame(self)
        icon_box.setObjectName("PredUploadIconBox")
        icon_box.setFixedSize(48, 48)
        il = QVBoxLayout(icon_box)
        il.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon = UploadTrayIcon(mode, icon_box)
        il.addWidget(self._icon)
        self._title = QLabel("Drop a CSV or Parquet file here", self)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setStyleSheet("font-size: 13px; font-weight: 700; background: transparent;")
        self.path_label = QLabel("No file selected", self)
        self.path_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.path_label.setWordWrap(True)
        self.path_label.setStyleSheet(f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;")
        self.pick_btn = QPushButton("Select CSV / Parquet", self)
        self.pick_btn.setObjectName("GhostButton")
        self.pick_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        for w in (icon_box, self._title, self.path_label, self.pick_btn):
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addStretch(1)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._icon.set_theme_mode(mode)
        self.path_label.setStyleSheet(f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;")

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if any(Path(u.toLocalFile()).suffix.lower() in (".csv", ".parquet") for u in urls):
            self.setProperty("dragActive", True)
            self.style().unpolish(self)
            self.style().polish(self)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        for u in event.mimeData().urls():
            p = u.toLocalFile()
            if Path(p).suffix.lower() in (".csv", ".parquet"):
                self.file_dropped.emit(p)
                break


class ImportanceBarChart(QFrame):
    """Interactive horizontal bar chart showing permutation feature importance scores."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._items: list[tuple[str, float]] = []
        self._rows: list[tuple[QRectF, str, float]] = []
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(210)

    def set_scores(self, ranked: list[tuple[str, float]]) -> None:
        self._items = [(str(k), float(v)) for k, v in ranked[:12]]
        self.setMinimumHeight(max(180, len(self._items) * 28 + 12))
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._rows = []
        if not self._items:
            return
        max_v = max((abs(v) for _, v in self._items), default=1.0) or 1.0
        lbl_w = min(145.0, max((painter.fontMetrics().horizontalAdvance(f) + 16 for f, _ in self._items), default=96.0))
        val_w = 82.0
        bar_x = lbl_w + 8.0
        bar_w = max(60.0, self.width() - bar_x - val_w - 14.0)
        step = max(24.0, (self.height() - 8.0) / max(len(self._items), 1))
        y = 4.0
        for feat, val in self._items:
            self._paint_bar_row(painter, feat, val, max_v, lbl_w, bar_x, bar_w, y, step)
            y += step

    def _paint_bar_row(self, p: QPainter, feat: str, val: float, max_v: float, lbl_w: float, bx: float, bw: float, y: float, step: float) -> None:
        f = QFont(p.font())
        f.setPointSize(9)
        p.setFont(f)
        p.setPen(QColor(color_token(self._mode, "text")))
        lbl = feat if len(feat) <= 18 else feat[:17] + "…"
        p.drawText(QRectF(0, y, lbl_w, step), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, lbl)
        track = QRectF(bx, y + (step - 8.0) / 2.0, bw, 8.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_token(self._mode, "surface_raised")))
        p.drawRoundedRect(track, 4.0, 4.0)
        fill_w = max(5.0, bw * (abs(val) / max_v))
        bar_col = color_token(self._mode, "danger" if val < 0 else "primary")
        p.setBrush(QColor(bar_col))
        p.drawRoundedRect(QRectF(track.left(), track.top(), fill_w, 8.0), 4.0, 4.0)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(9)
        p.setFont(mono)
        p.setPen(QColor(color_token(self._mode, "text_muted")))
        p.drawText(QRectF(bx + bw + 8, y, self.width() - bx - bw - 8, step), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{val:.6f}")
        self._rows.append((QRectF(0, y, self.width(), step), feat, val))

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        for rect, feat, val in self._rows:
            if rect.contains(pos):
                QToolTip.showText(event.globalPosition().toPoint(), f"{feat}: {val:.6f}", self)
                return
        QToolTip.hideText()
        super().mouseMoveEvent(event)
