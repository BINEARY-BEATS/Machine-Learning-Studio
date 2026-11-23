"""Category labels, descriptions, and item delegate for TransformPickerDialog."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import QStyledItemDelegate, QStyle

from ml_studio.app.theme import ThemeMode, color_token

CATEGORY_ORDER: list[str] = [
    "missing",
    "scaling",
    "encoding",
    "feature_eng",
    "outliers",
    "selection",
    "timeseries",
]

CATEGORY_LABELS: dict[str, str] = {
    "missing": "Imputation",
    "scaling": "Scaling",
    "encoding": "Encoding",
    "feature_eng": "Feature engineering",
    "outliers": "Outliers",
    "selection": "Selection",
    "timeseries": "Time series",
}

TRANSFORM_SUMMARIES: dict[str, str] = {
    "OneHot": "One binary column per category",
    "Ordinal": "One integer code per category",
    "Frequency": "Replace each category with how often it appears",
    "Hashing": "Hash categories into a fixed number of buckets",
    "Target": "Replace each category with its mean target value",
    "WOE": "Weight of evidence for binary targets",
    "LeaveOneOut": "Leave-one-out target mean per category",
    "Standard": "Zero mean and unit variance scaling",
    "MinMax": "Scale features to a bounded range",
    "Robust": "Median and IQR scaling robust to outliers",
    "Quantile": "Map features to a uniform or normal distribution",
    "Power": "Power transform to make features more Gaussian",
    "GaussRank": "Rank transform mapped to inverse normal quantiles",
    "Impute": "Fill missing values using column statistics",
    "DropRows": "Drop rows exceeding missingness threshold",
    "DropColumns": "Drop columns exceeding missingness threshold",
    "FillForward": "Propagate previous valid observation forward",
    "FillBackward": "Propagate next valid observation backward",
}

ROLE_NAME = Qt.ItemDataRole.UserRole
ROLE_CATEGORY = Qt.ItemDataRole.UserRole + 1
ROLE_SUMMARY = Qt.ItemDataRole.UserRole + 2
ROLE_SHOW_HEADER = Qt.ItemDataRole.UserRole + 3


def _qcolor(hex_str: str, alpha: int = 255) -> QColor:
    c = QColor(hex_str)
    c.setAlpha(alpha)
    return c


def category_label(cat: str) -> str:
    return CATEGORY_LABELS.get(cat, cat.replace("_", " ").capitalize())


def summarize_transform(name: str, doc: str | None) -> str:
    if name in TRANSFORM_SUMMARIES:
        return TRANSFORM_SUMMARIES[name]
    raw = (doc or "").strip().splitlines()[0] if (doc or "").strip() else ""
    return raw.rstrip(".") or "Preprocessing transform"


class TransformItemDelegate(QStyledItemDelegate):
    """Paints section headers (when first visible) and 2-line transform cards."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def sizeHint(self, option, index) -> QSize:
        extra = 24 if index.data(ROLE_SHOW_HEADER) else 0
        return QSize(max(120, option.rect.width() - 12), 54 + extra)

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect)
        if index.data(ROLE_SHOW_HEADER):
            rect = self._draw_section_header(painter, rect, index)
        card = rect.adjusted(2, 2, -2, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        self._draw_card_bg(painter, card, selected, hovered)
        self._draw_card_text(painter, card, index)
        painter.restore()

    def _draw_section_header(self, painter: QPainter, rect: QRectF, index) -> QRectF:
        cat = str(index.data(ROLE_CATEGORY) or "")
        hdr_font = QFont(painter.font())
        hdr_font.setPointSize(8)
        hdr_font.setWeight(QFont.Weight.DemiBold)
        hdr_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        painter.setFont(hdr_font)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(rect.left() + 8, rect.top() + 4, rect.width() - 16, 18), Qt.AlignmentFlag.AlignVCenter, category_label(cat).upper())
        return QRectF(rect.left(), rect.top() + 24, rect.width(), rect.height() - 24)

    def _draw_card_bg(self, painter: QPainter, card: QRectF, selected: bool, hovered: bool) -> None:
        if not (selected or hovered):
            return
        primary = color_token(self._mode, "primary")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(primary, 36 if selected else 18))
        painter.drawRoundedRect(card, 8.0, 8.0)
        if selected:
            painter.setBrush(QColor(primary))
            painter.drawRoundedRect(QRectF(card.left() + 1, card.top() + 5, 3.0, card.height() - 10), 1.5, 1.5)

    def _draw_card_text(self, painter: QPainter, card: QRectF, index) -> None:
        title_font = QFont(painter.font())
        title_font.setPointSize(10)
        title_font.setWeight(QFont.Weight.Bold)
        painter.setFont(title_font)
        painter.setPen(QColor(color_token(self._mode, "text")))
        painter.drawText(QRectF(card.left() + 12, card.top() + 6, card.width() - 24, 20), Qt.AlignmentFlag.AlignVCenter, str(index.data(ROLE_NAME) or ""))

        desc_font = QFont(painter.font())
        desc_font.setPointSize(8)
        desc_font.setWeight(QFont.Weight.Normal)
        painter.setFont(desc_font)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(card.left() + 12, card.top() + 26, card.width() - 24, 18), Qt.AlignmentFlag.AlignVCenter, str(index.data(ROLE_SUMMARY) or ""))
