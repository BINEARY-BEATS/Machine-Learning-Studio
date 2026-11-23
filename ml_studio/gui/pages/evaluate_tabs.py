"""Custom delegates, underline tab bar, and AI explanation banner for EvaluatePage."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import color_token
from ml_studio.app.theme_tokens import ColorPalette, ThemeMode, palette_for


def _alpha(hex_color: str, a: int) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(a)
    return c


def _blend(base_hex: str, tint_hex: str, ratio: float) -> QColor:
    a, b = QColor(base_hex), QColor(tint_hex)
    inv = 1.0 - ratio
    return QColor(int(a.red() * inv + b.red() * ratio), int(a.green() * inv + b.green() * ratio), int(a.blue() * inv + b.blue() * ratio))


def _mono_font(size_pt: int = 9, bold: bool = False) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    f.setPointSize(size_pt)
    f.setBold(bold)
    return f


class HistoryRowDelegate(QStyledItemDelegate):
    """Paints the 8-column experiment history table with left teal selection bar and TASK pill."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        sh = super().sizeHint(option, index)
        col = index.column()
        extra = 28 if col == 2 else (24 if col in (3, 4, 5, 7) else 16)
        return QSize(sh.width() + extra, max(38, sh.height()))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        p = palette_for(self._mode)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        self._paint_row_chrome(painter, option, index.column(), selected, p)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if index.column() == 2 and text:
            self._paint_task_pill(painter, option, text, p)
        else:
            self._paint_cell_text(painter, option, index, text, selected, p)
        painter.restore()

    def _paint_row_chrome(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        col: int,
        selected: bool,
        p: ColorPalette,
    ) -> None:
        rect = option.rect
        if selected:
            painter.fillRect(rect, _blend(p.surface, p.primary, 0.14))
            if col == 0:
                painter.fillRect(rect.left(), rect.top() + 2, 3, max(4, rect.height() - 4), QColor(p.primary))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, _blend(p.surface, p.surface_raised, 0.55))
        else:
            painter.fillRect(rect, QColor(p.surface))
        painter.setPen(QPen(QColor(p.border_subtle), 1))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())

    def _paint_task_pill(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        text: str,
        p: ColorPalette,
    ) -> None:
        f = QFont(option.font)
        f.setPointSize(8)
        f.setWeight(QFont.Weight.DemiBold)
        painter.setFont(f)
        tw = painter.fontMetrics().horizontalAdvance(text) + 18
        pill = QRectF(option.rect.left() + 8, option.rect.center().y() - 10, min(tw, option.rect.width() - 14), 20)
        painter.setPen(QPen(QColor(p.border), 1))
        painter.setBrush(QColor(p.surface_raised))
        painter.drawRoundedRect(pill, 5, 5)
        painter.setPen(QColor(p.text_muted))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_cell_text(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index,
        text: str,
        selected: bool,
        p: ColorPalette,
    ) -> None:
        col = index.column()
        if col in (0, 3, 4, 5, 7):
            painter.setFont(_mono_font(9, bold=(col == 3 or (col == 0 and selected))))
        else:
            f = QFont(option.font)
            f.setWeight(QFont.Weight.DemiBold if col == 1 else QFont.Weight.Normal)
            painter.setFont(f)
        fg = index.data(Qt.ItemDataRole.ForegroundRole)
        color = fg.color() if fg is not None else self._default_fg(col, selected, p)
        painter.setPen(color)
        align = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter if col in (3, 4, 5, 7) else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(option.rect.adjusted(10, 0, -10, 0), align, text)

    def _default_fg(self, col: int, selected: bool, p: ColorPalette) -> QColor:
        if col == 0:
            return QColor(p.primary if selected else p.text_muted)
        if col in (1, 3):
            return QColor(p.text)
        return QColor(p.text_muted)


class F1BarDelegate(QStyledItemDelegate):
    """Draws inline teal progress bar + monospace score in Per-class F1 column."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        p = palette_for(self._mode)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(option.rect, QColor(p.surface))
        painter.setPen(QPen(QColor(p.border_subtle), 1))
        painter.drawLine(option.rect.left(), option.rect.bottom(), option.rect.right(), option.rect.bottom())
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        is_macro = index.data(Qt.ItemDataRole.UserRole) == "macro"
        painter.setFont(_mono_font(9, bold=is_macro))
        if is_macro:
            painter.setPen(QColor(p.primary))
            painter.drawText(option.rect.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            painter.restore()
            return
        self._paint_bar_and_score(painter, option.rect, text, p)
        painter.restore()

    def _paint_bar_and_score(self, painter: QPainter, rect, text: str, p: ColorPalette) -> None:
        try:
            ratio = max(0.0, min(1.0, float(text)))
        except (TypeError, ValueError):
            ratio = 0.0
        inner = rect.adjusted(8, 0, -8, 0)
        bar_w = max(80, min(260, int(inner.width() * 0.62)))
        bar_y = inner.center().y() - 3.5
        track = QRectF(inner.left(), bar_y, bar_w, 7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_alpha(p.border_subtle, 160))
        painter.drawRoundedRect(track, 3.5, 3.5)
        if ratio > 0:
            fill = QRectF(inner.left(), bar_y, max(5.0, bar_w * ratio), 7)
            painter.setBrush(QColor(p.primary))
            painter.drawRoundedRect(fill, 3.5, 3.5)
        painter.setPen(QColor(p.text))
        val_rect = QRectF(inner.left() + bar_w + 12, inner.top(), max(44, inner.width() - bar_w - 12), inner.height())
        painter.drawText(val_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class EvaluateUnderlineTabs(QWidget):
    """Underline tab bar + QStackedWidget supporting contextual tab visibility."""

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
        self._bar_frame.setObjectName("EvalTabsHeaderSep")
        self._bar = QHBoxLayout(self._bar_frame)
        self._bar.setContentsMargins(0, 0, 0, 0)
        self._bar.setSpacing(18)
        self._bar.addStretch()
        self._stack = QStackedWidget(self)
        root.addWidget(self._bar_frame)
        root.addWidget(self._stack, 1)

    def add_tab(self, label: str, page: QWidget) -> int:
        idx = self._stack.addWidget(page)
        btn = QPushButton(label, self._bar_frame)
        btn.setObjectName("EvalTabBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setProperty("active", idx == 0)
        btn.clicked.connect(lambda _=False, i=idx: self._select(i, emit=True))
        self._bar.insertWidget(len(self._buttons), btn)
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

    def set_tab_visible(self, index: int, visible: bool) -> None:
        if 0 <= index < len(self._buttons):
            self._buttons[index].setVisible(visible)
            if not visible and self._current == index:
                self._select(0, emit=False)

    def is_tab_visible(self, index: int) -> bool:
        return 0 <= index < len(self._buttons) and not self._buttons[index].isHidden()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        for btn in self._buttons:
            btn.style().unpolish(btn)
            btn.style().polish(btn)


class AiExplanationBanner(QFrame):
    """Collapsible AI warning / explanation banner with Retry and Details controls."""

    retry_requested = pyqtSignal()

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._raw_details = ""
        self._details_open = False
        self.setObjectName("EvalAiWarnBanner")
        self.setVisible(False)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(10)
        self._icon = QLabel("!", self)
        self._icon.setStyleSheet("font-weight: 700; font-size: 13px; background: transparent;")
        self._headline = QLabel("", self)
        self._headline.setWordWrap(True)
        self._headline.setTextFormat(Qt.TextFormat.RichText)
        self._headline.setStyleSheet("background: transparent; font-size: 12px;")
        self._headline.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._details_btn = QPushButton("Details ▾", self)
        self._details_btn.setObjectName("EvalAiDetailsBtn")
        self._details_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._details_btn.clicked.connect(self._toggle_details)
        self._retry_btn = QPushButton("Retry", self)
        self._retry_btn.setObjectName("EvalAiRetryBtn")
        self._retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._retry_btn.clicked.connect(self.retry_requested.emit)
        self._close_btn = QPushButton("×", self)
        self._close_btn.setObjectName("EvalAiCloseBtn")
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self.clear)
        for w in (self._icon, self._headline, self._details_btn, self._retry_btn, self._close_btn):
            top.addWidget(w)
        top.setAlignment(self._icon, Qt.AlignmentFlag.AlignTop)
        root.addLayout(top)
        self._detail_lbl = QLabel("", self)
        self._detail_lbl.setWordWrap(True)
        self._detail_lbl.setVisible(False)
        self._detail_lbl.setStyleSheet("background: transparent; font-size: 11px;")
        root.addWidget(self._detail_lbl)

    def _toggle_details(self) -> None:
        self._details_open = not self._details_open
        self._detail_lbl.setVisible(self._details_open and bool(self._raw_details))
        self._details_btn.setText("Details ▴" if self._details_open else "Details ▾")

    def show_error(self, raw_message: str) -> None:
        p = palette_for(self._mode)
        self._raw_details = raw_message.strip()
        self.setObjectName("EvalAiWarnBanner")
        self._repolish()
        self._icon.setText("!")
        self._icon.setStyleSheet(f"color: {p.warning}; font-weight: 700; font-size: 13px; background: transparent;")
        hint = (
            "Ollama is not running at localhost:11434. Start Ollama, then try again."
            if ("ollama" in raw_message.lower() or "11434" in raw_message or "offline" in raw_message.lower())
            else "Check your AI provider settings, then try again."
        )
        self._headline.setText(f"<b style='color:{p.text};'>AI explanation unavailable.</b> <span style='color:{p.text_muted};'>{hint}</span>")
        self._detail_lbl.setText(self._raw_details)
        self._detail_lbl.setStyleSheet(f"color: {p.text_muted}; background: transparent; font-size: 11px;")
        self._details_open = False
        self._detail_lbl.setVisible(False)
        self._details_btn.setText("Details ▾")
        self._details_btn.setVisible(True)
        self._retry_btn.setVisible(True)
        self._close_btn.setVisible(False)
        self.setVisible(True)

    def show_success(self, explanation: str) -> None:
        p = palette_for(self._mode)
        self._raw_details = ""
        self.setObjectName("EvalAiOkBanner")
        self._repolish()
        self._icon.setText("✦")
        self._icon.setStyleSheet(f"color: {p.primary}; font-weight: 700; font-size: 13px; background: transparent;")
        safe = explanation.strip().replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self._headline.setText(f"<b style='color:{p.primary};'>AI Explanation</b> <span style='color:{p.text};'>{safe}</span>")
        self._detail_lbl.setVisible(False)
        self._details_btn.setVisible(False)
        self._retry_btn.setVisible(False)
        self._close_btn.setVisible(True)
        self.setVisible(True)

    def clear(self) -> None:
        self._raw_details = ""
        self._details_open = False
        self._detail_lbl.setVisible(False)
        self.setVisible(False)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._repolish()

    def _repolish(self) -> None:
        self.style().unpolish(self)
        self.style().polish(self)


class BacktestTrendIcon(QWidget):
    """Crisp vector trendline icon inside the dashed Backtest empty card."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setFixedSize(28, 20)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color_token(self._mode, "text_muted")), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        pts = [QPointF(3, 15), QPointF(10, 9), QPointF(16, 13), QPointF(25, 4)]
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
