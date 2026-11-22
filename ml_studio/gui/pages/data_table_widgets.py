"""Underline tab bar, rich table headers, target cell delegate, and range marker."""

from __future__ import annotations

from PyQt6.QtCore import QModelIndex, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token


class DataUnderlineTabs(QWidget):
    """Underline tab strip (Table, Profiling, Plots, Quality issues [badge])."""

    changed = pyqtSignal(int)

    def __init__(
        self,
        tabs: list[tuple[str, QWidget]],
        mode: ThemeMode = ThemeMode.DARK,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._buttons: list[QPushButton] = []
        self._stack = QStackedWidget()
        self._issue_badge = QLabel("0")
        self._issue_badge.setObjectName("DataTabCountBadge")
        self._issue_badge.hide()
        self._build(tabs)

    def _build(self, tabs: list[tuple[str, QWidget]]) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        bar = QFrame()
        bar.setObjectName("DataTabBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(22)
        for idx, (label, widget) in enumerate(tabs):
            if label.lower().startswith("quality"):
                row.addLayout(self._make_quality_tab_slot(idx, label))
            else:
                btn = self._make_tab_btn(idx, label)
                row.addWidget(btn)
            self._stack.addWidget(widget)
        row.addStretch(1)
        root.addWidget(bar)
        root.addWidget(self._stack, 1)
        self.set_index(0)

    def _make_tab_btn(self, index: int, label: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setObjectName("DataTabBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _c=False, i=index: self.set_index(i))
        self._buttons.append(btn)
        return btn

    def _make_quality_tab_slot(self, index: int, label: str) -> QHBoxLayout:
        slot = QHBoxLayout()
        slot.setContentsMargins(0, 0, 0, 0)
        slot.setSpacing(6)
        btn = self._make_tab_btn(index, label)
        slot.addWidget(btn)
        slot.addWidget(self._issue_badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        return slot

    def set_index(self, index: int) -> None:
        if not (0 <= index < self._stack.count()):
            return
        self._stack.setCurrentIndex(index)
        for i, btn in enumerate(self._buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.changed.emit(index)

    def set_issues_count(self, count: int) -> None:
        self._issue_badge.setText(str(count))
        self._issue_badge.setVisible(count > 0)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def widget(self, index: int) -> QWidget:
        return self._stack.widget(index)


class RichColumnHeader(QHeaderView):
    """2-line horizontal header showing column name and dtype / TARGET tag."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._mode = mode
        self._dtypes: dict[int, str] = {}
        self._target_col: str | None = None
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setFixedHeight(44)
        self.setSectionsClickable(True)

    def set_schema_meta(self, dtypes: list[str], target_col: str | None) -> None:
        self._dtypes = dict(enumerate(dtypes))
        self._target_col = target_col
        self.viewport().update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.viewport().update()

    def sizeHint(self) -> QSize:
        sh = super().sizeHint()
        return QSize(sh.width(), 44)

    def paintSection(self, painter: QPainter, rect, logicalIndex: int) -> None:
        if not rect.isValid() or self.model() is None:
            return
        painter.save()
        bg = QColor(color_token(self._mode, "surface_raised"))
        bg.setAlpha(180 if self._mode == ThemeMode.DARK else 255)
        painter.fillRect(rect, bg)
        painter.setPen(QColor(color_token(self._mode, "border_subtle")))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())
        self._paint_header_labels(painter, rect, logicalIndex)
        painter.restore()

    def _paint_header_labels(self, painter: QPainter, rect, col: int) -> None:
        name = str(self.model().headerData(col, Qt.Orientation.Horizontal) or "")
        is_target = bool(self._target_col and name == self._target_col)
        dtype = self._dtypes.get(col, "")
        sub = f"{dtype} · TARGET" if is_target and dtype else ("TARGET" if is_target else dtype)
        title_color = color_token(self._mode, "primary" if is_target else "text")
        f_top = QFont(self.font())
        f_top.setPointSize(9)
        f_top.setBold(True)
        painter.setFont(f_top)
        painter.setPen(QColor(title_color))
        prefix = ""
        if self.isSortIndicatorShown() and self.sortIndicatorSection() == col:
            asc = self.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder
            prefix = "▲ " if asc else "▼ "
        pad = QRectF(rect.left() + 8, rect.top() + 5, max(10, rect.width() - 18), 18)
        painter.drawText(pad, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{prefix}{name}")
        f_sub = QFont(self.font())
        f_sub.setFamily("Consolas")
        f_sub.setPointSize(7)
        painter.setFont(f_sub)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        sub_r = QRectF(rect.left() + 4, rect.top() + 23, max(10, rect.width() - 12), 16)
        painter.drawText(sub_r, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, sub)


class TargetCellDelegate(QStyledItemDelegate):
    """Paints target column text in teal and draws a teal outline on active cells."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._target_index: int | None = None

    def set_target_column_index(self, col_idx: int | None) -> None:
        self._target_index = col_idx

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        opt = QStyleOptionViewItem(option)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        if self._target_index is not None and index.column() == self._target_index:
            opt.palette.setColor(opt.palette.ColorRole.Text, QColor(color_token(self._mode, "primary")))
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        super().paint(painter, opt, index)
        if selected:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            pen = QPen(QColor(color_token(self._mode, "primary")), 1.5)
            painter.setPen(pen)
            painter.drawRoundedRect(QRectF(option.rect).adjusted(1.5, 1.5, -1.5, -1.5), 3.0, 3.0)
            painter.restore()


class RangeMarkerWidget(QWidget):
    """Horizontal range track with teal mean position marker for Profiling col 9."""

    def __init__(self, fraction: float, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._fraction = max(0.0, min(1.0, float(fraction)))
        self._mode = mode
        self.setFixedHeight(26)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pad_x = 8.0
        w = max(20.0, self.width() - 2 * pad_x)
        cy = self.height() / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_token(self._mode, "border_subtle")))
        painter.drawRoundedRect(QRectF(pad_x, cy - 2.0, w, 4.0), 2.0, 2.0)
        mx = pad_x + self._fraction * w
        glow = QColor(color_token(self._mode, "primary"))
        glow.setAlpha(60)
        painter.setBrush(glow)
        painter.drawRoundedRect(QRectF(mx - 4.0, cy - 8.0, 8.0, 16.0), 3.0, 3.0)
        painter.setBrush(QColor(color_token(self._mode, "primary")))
        painter.drawRoundedRect(QRectF(mx - 1.5, cy - 7.0, 3.0, 14.0), 1.5, 1.5)
