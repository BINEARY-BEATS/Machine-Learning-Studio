"""Interactive table editor for dataset column roles with rich role dropdown."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QStyledItemDelegate,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.core.schema import ColumnRole, ColumnSchema
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox

_ROLE_DESCRIPTIONS: dict[str, str] = {
    ColumnRole.FEATURE.value: "Used as a model input",
    ColumnRole.TARGET.value: "The value to predict",
    ColumnRole.ID.value: "Identifier, ignored by models",
    ColumnRole.GROUP.value: "Keeps related rows in the same fold",
    ColumnRole.TIME_INDEX.value: "Orders rows in time",
    ColumnRole.WEIGHT.value: "Sample weight",
    ColumnRole.DROP.value: "Excluded from training",
}
_DESC_ROLE = Qt.ItemDataRole.UserRole + 1


def _qcolor(hex_str: str, alpha: int = 255) -> QColor:
    c = QColor(hex_str)
    c.setAlpha(alpha)
    return c


class RolePopupDelegate(QStyledItemDelegate):
    """Paints each role item with title + helper description in the dropdown popup."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def sizeHint(self, option, index) -> QSize:
        return QSize(max(256, option.rect.width()), 46)

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect)
        painter.fillRect(rect, QColor(color_token(self._mode, "surface_raised")))
        active = bool(option.state & (QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver))
        if active:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_qcolor(color_token(self._mode, "primary"), 38))
            painter.drawRoundedRect(rect.adjusted(3, 2, -3, -2), 6.0, 6.0)
        title_col = color_token(self._mode, "primary" if active else "text")
        self._draw_text(painter, rect, index, title_col)
        painter.restore()

    def _draw_text(self, painter: QPainter, rect: QRectF, index, title_col: str) -> None:
        title_font = QFont(painter.font())
        title_font.setPointSize(9)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(title_col))
        painter.drawText(QRectF(rect.left() + 12, rect.top() + 6, rect.width() - 24, 18), Qt.AlignmentFlag.AlignVCenter, index.data(Qt.ItemDataRole.DisplayRole) or "")
        desc_font = QFont(painter.font())
        desc_font.setPointSize(8)
        desc_font.setWeight(QFont.Weight.Normal)
        painter.setFont(desc_font)
        painter.setPen(QColor(color_token(self._mode, "text_muted")))
        painter.drawText(QRectF(rect.left() + 12, rect.top() + 24, rect.width() - 24, 16), Qt.AlignmentFlag.AlignVCenter, index.data(_DESC_ROLE) or "")


class RoleComboBox(CleanComboBox):
    """Role dropdown styled as teal badge when Target, neutral pill otherwise."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(mode=mode, parent=parent)
        self.setObjectName("SchemaRoleCombo")
        self._delegate = RolePopupDelegate(mode=mode, parent=self)
        self.setItemDelegate(self._delegate)
        self.view().setMinimumWidth(260)
        self.setMaxVisibleItems(8)
        self.currentIndexChanged.connect(lambda _i: self.refresh_target_style())

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._delegate.set_theme_mode(mode)
        super().set_theme_mode(mode)
        self.refresh_target_style()

    def refresh_target_style(self) -> None:
        is_target = self.currentData() == ColumnRole.TARGET.value
        self.setProperty("isTarget", "true" if is_target else "false")
        if self.style() is not None:
            self.style().unpolish(self)
            self.style().polish(self)
        self.update()

    def paintEvent(self, event) -> None:
        QComboBox.paintEvent(self, event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_target = self.currentData() == ColumnRole.TARGET.value
        key = "primary" if is_target else "text_muted"
        pen = QPen(QColor(color_token(self._mode, key)), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx, cy = self.width() - 16.0, self.height() / 2.0
        path = QPainterPath()
        path.moveTo(cx - 3.2, cy - 1.4)
        path.lineTo(cx, cy + 2.0)
        path.lineTo(cx + 3.2, cy - 1.4)
        painter.drawPath(path)


def _format_sample(col: ColumnSchema) -> str:
    if not col.sample_values:
        return "—"
    val = col.sample_values[0]
    if isinstance(val, float):
        return f"{round(val, 4)}"
    text = str(val)
    return text if len(text) <= 20 else text[:19] + "…"


def _make_kind_cell(kind_text: str) -> QWidget:
    holder = QWidget()
    holder.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    lay = QHBoxLayout(holder)
    lay.setContentsMargins(2, 0, 2, 0)
    pill = QLabel(kind_text)
    pill.setObjectName("SchemaKindPill")
    pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lay.addWidget(pill, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    lay.addStretch()
    return holder


class SchemaEditor(QWidget):
    """Dataset column schema table with inline KIND badges and ROLE pickers."""

    role_changed = pyqtSignal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mode = ThemeMode.DARK
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._table = self._build_table()
        lay.addWidget(self._table)

    def _build_table(self) -> QTableWidget:
        table = QTableWidget(0, 4)
        table.setObjectName("SchemaTable")
        table.setHorizontalHeaderLabels(["COLUMN", "KIND", "SAMPLE", "ROLE"])
        table.verticalHeader().setVisible(False)
        table.setShowGrid(False)
        table.setAlternatingRowColors(False)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        hdr = table.horizontalHeader()
        hdr.setFixedHeight(32)
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(1, 102)
        table.setColumnWidth(2, 82)
        table.setColumnWidth(3, 126)
        return table

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        for row in range(self._table.rowCount()):
            combo = self._table.cellWidget(row, 3)
            if isinstance(combo, RoleComboBox):
                combo.set_theme_mode(mode)

    def set_schema(self, columns: list[ColumnSchema], overrides: dict[str, str] | None = None) -> None:
        overrides = overrides or {}
        self._table.setRowCount(len(columns))
        for i, col in enumerate(columns):
            self._populate_row(i, col, overrides.get(col.name, col.role.value))
            self._table.setRowHeight(i, 42)

    def _populate_row(self, row: int, col: ColumnSchema, active_role: str) -> None:
        name_item = QTableWidgetItem(col.name)
        name_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        name_font = QFont()
        name_font.setWeight(QFont.Weight.DemiBold)
        name_item.setFont(name_font)
        self._table.setItem(row, 0, name_item)

        self._table.setItem(row, 1, self._border_item())
        self._table.setCellWidget(row, 1, _make_kind_cell(col.kind.value))

        sample_item = QTableWidgetItem(_format_sample(col))
        sample_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        sample_font = QFont("Consolas")
        sample_font.setPointSize(9)
        sample_item.setFont(sample_font)
        sample_item.setForeground(QColor(color_token(self._mode, "text_muted")))
        self._table.setItem(row, 2, sample_item)

        self._table.setItem(row, 3, self._border_item())
        self._table.setCellWidget(row, 3, self._make_role_combo(col.name, active_role))

    @staticmethod
    def _border_item() -> QTableWidgetItem:
        item = QTableWidgetItem("")
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        return item

    def _make_role_combo(self, col_name: str, active_role: str) -> RoleComboBox:
        combo = RoleComboBox(mode=self._mode)
        combo.blockSignals(True)
        for role in ColumnRole:
            combo.addItem(role.value.capitalize(), role.value)
            combo.setItemData(combo.count() - 1, _ROLE_DESCRIPTIONS.get(role.value, ""), _DESC_ROLE)
        idx = combo.findData(active_role)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.refresh_target_style()
        combo.blockSignals(False)
        combo.currentIndexChanged.connect(lambda _idx, c=col_name, cb=combo: self.role_changed.emit(c, cb.currentData()))
        return combo
