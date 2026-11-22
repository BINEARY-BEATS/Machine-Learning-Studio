"""Dotted lab canvas frame and clickable stage frame for HomePipelineView."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QWidget

from ml_studio.app.theme import ThemeMode, color_token


class ClickableStageCard(QFrame):
    """Pipeline stage card that emits navigate on direct card click."""

    card_clicked = pyqtSignal(str)

    def __init__(self, obj_name: str, page_key: str, parent=None) -> None:
        super().__init__(parent)
        self._page_key = page_key
        self.setObjectName(obj_name)
        self.setMinimumWidth(0)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.card_clicked.emit(self._page_key)
        super().mouseReleaseEvent(event)


class PipelineCanvasFrame(QFrame):
    """Dotted lab canvas drawing stage connectors and hosting the 5 cards."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._links_active = [True, False, False, False]
        self._cards: list[QWidget] = []
        self._prepare_card: QWidget | None = None
        self.setObjectName("PipelineCanvas")
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(14, 20, 14, 16)
        self._row.setSpacing(16)
        self.suggested_pill = QLabel("Suggested next", self)
        self.suggested_pill.setObjectName("SuggestedNextPill")
        self.suggested_pill.adjustSize()

    def set_stage_widgets(self, cards: list[QWidget], prepare_card: QWidget) -> None:
        self._cards = list(cards)
        self._prepare_card = prepare_card
        for card in cards:
            self._row.addWidget(card, 1)
        self.suggested_pill.raise_()

    def set_link_states(self, links: list[bool], show_suggested: bool) -> None:
        self._links_active = list(links)
        self.suggested_pill.setVisible(show_suggested)
        self._position_suggested_pill()
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_suggested_pill()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._position_suggested_pill()

    def _position_suggested_pill(self) -> None:
        if self._prepare_card is None or not self.suggested_pill.isVisible():
            return
        self.suggested_pill.adjustSize()
        pw = self.suggested_pill.width()
        ph = self.suggested_pill.height()
        x = self._prepare_card.x() + (self._prepare_card.width() - pw) // 2
        y = max(2, self._prepare_card.y() - ph // 2)
        self.suggested_pill.move(x, y)
        self.suggested_pill.raise_()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_dots(painter)
        self._paint_connectors(painter)

    def _paint_dots(self, painter: QPainter) -> None:
        dot = QColor(color_token(self._mode, "border"))
        dot.setAlpha(110)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot)
        for y in range(14, self.height() - 8, 18):
            for x in range(14, self.width() - 8, 18):
                painter.drawEllipse(QPointF(x, y), 0.9, 0.9)

    def _paint_connectors(self, painter: QPainter) -> None:
        if len(self._cards) < 2:
            return
        for idx, (left, right) in enumerate(zip(self._cards, self._cards[1:])):
            active = idx < len(self._links_active) and self._links_active[idx]
            color = QColor(color_token(self._mode, "primary" if active else "border"))
            style = Qt.PenStyle.SolidLine if active else Qt.PenStyle.DashLine
            pen = QPen(color, 1.8 if active else 1.4, style)
            painter.setPen(pen)
            y = left.y() + left.height() * 0.48
            x1 = left.x() + left.width()
            x2 = right.x()
            if x2 > x1:
                painter.drawLine(QPointF(x1, y), QPointF(x2, y))
