"""Searchable category-filtered modal dialog for adding a preprocessing step."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.dialogs.transform_picker_meta import (
    CATEGORY_ORDER,
    ROLE_CATEGORY,
    ROLE_NAME,
    ROLE_SHOW_HEADER,
    ROLE_SUMMARY,
    TransformItemDelegate,
    category_label,
    summarize_transform,
)
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.transforms.registry import list_all


def _search_icon(mode: ThemeMode) -> QIcon:
    pm = QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_token(mode, "text_muted")), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawEllipse(2, 2, 8, 8)
    painter.drawLine(9, 9, 13, 13)
    painter.end()
    return QIcon(pm)


class TransformPickerDialog(QDialog):
    """Modal picker displaying categorized transforms with live search and category pills."""

    def __init__(self, parent=None, mode: ThemeMode = ThemeMode.DARK) -> None:
        super().__init__(parent)
        self._mode = mode
        self.selected_transform: str | None = None
        self._active_category: str = "all"
        self._cat_pills: dict[str, QPushButton] = {}
        self._delegate = TransformItemDelegate(mode=mode, parent=self)
        self.setObjectName("PrepareModal")
        self.setWindowTitle("Add step")
        self.resize(540, 610)
        self._build_ui()
        self._populate_items()
        self._filter_list("")

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        lay.addLayout(self._build_header())
        self._search = QLineEdit()
        self._search.setObjectName("PickerSearchInput")
        self._search.setPlaceholderText("Search transforms...")
        self._search.addAction(_search_icon(self._mode), QLineEdit.ActionPosition.LeadingPosition)
        self._search.textChanged.connect(self._filter_list)
        lay.addWidget(self._search)
        self._build_category_pills(lay)
        self._list = self._build_list()
        lay.addWidget(self._list, stretch=1)
        lay.addLayout(self._build_footer())

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        title = QLabel("Add step")
        font = QFont()
        font.setPointSize(13)
        font.setWeight(QFont.Weight.Bold)
        title.setFont(font)
        close_btn = QPushButton("×")
        close_btn.setObjectName("PipelineStepIconBtn")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.reject)
        row.addWidget(title)
        row.addStretch()
        row.addWidget(close_btn)
        return row

    def _build_category_pills(self, parent_lay: QVBoxLayout) -> None:
        rows = [
            [("all", "All")] + [(c, category_label(c)) for c in CATEGORY_ORDER[:4]],
            [(c, category_label(c)) for c in CATEGORY_ORDER[4:]],
        ]
        for row_items in rows:
            hb = QHBoxLayout()
            hb.setSpacing(8)
            for key, label in row_items:
                pill = QPushButton(label)
                pill.setObjectName("PickerCategoryPill")
                pill.setProperty("active", "true" if key == "all" else "false")
                pill.setCursor(Qt.CursorShape.PointingHandCursor)
                pill.clicked.connect(lambda _checked=False, k=key: self._set_category(k))
                self._cat_pills[key] = pill
                hb.addWidget(pill)
            hb.addStretch()
            parent_lay.addLayout(hb)

    def _build_list(self) -> QListWidget:
        lw = QListWidget()
        lw.setObjectName("TransformPickerList")
        lw.setItemDelegate(self._delegate)
        lw.setMouseTracking(True)
        lw.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lw.setSpacing(2)
        lw.currentItemChanged.connect(lambda _c, _p: self._sync_add_button())
        lw.itemDoubleClicked.connect(lambda _it: self._on_accept())
        return lw

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("PrepareSecondaryBtn")
        cancel_btn.clicked.connect(self.reject)
        self._add_btn = QPushButton("Add step")
        self._add_btn.setObjectName("PrimaryButton")
        constrain_primary_button(self._add_btn)
        self._add_btn.clicked.connect(self._on_accept)
        row.addWidget(cancel_btn)
        row.addWidget(self._add_btn)
        return row

    def _populate_items(self) -> None:
        order_map = {cat: idx for idx, cat in enumerate(CATEGORY_ORDER)}
        items = sorted(list_all(), key=lambda t: order_map.get(str(t["category"]), 99))
        for t in items:
            name = str(t["name"])
            cat = str(t["category"])
            item = QListWidgetItem(name)
            item.setData(ROLE_NAME, name)
            item.setData(ROLE_CATEGORY, cat)
            item.setData(ROLE_SUMMARY, summarize_transform(name, t.get("doc")))
            item.setData(ROLE_SHOW_HEADER, False)
            self._list.addItem(item)

    def _set_category(self, category: str) -> None:
        self._active_category = category
        for key, pill in self._cat_pills.items():
            pill.setProperty("active", "true" if key == category else "false")
            if pill.style() is not None:
                pill.style().unpolish(pill)
                pill.style().polish(pill)
        self._filter_list(self._search.text())

    def _filter_list(self, text: str) -> None:
        query = text.strip().lower()
        seen_cats: set[str] = set()
        for i in range(self._list.count()):
            item = self._list.item(i)
            name = str(item.data(ROLE_NAME) or "")
            cat = str(item.data(ROLE_CATEGORY) or "")
            summary = str(item.data(ROLE_SUMMARY) or "")
            cat_match = self._active_category == "all" or cat == self._active_category
            text_match = not query or query in name.lower() or query in cat.lower() or query in summary.lower()
            visible = cat_match and text_match
            item.setHidden(not visible)
            first_of_cat = visible and cat not in seen_cats
            if visible:
                seen_cats.add(cat)
            item.setData(ROLE_SHOW_HEADER, first_of_cat)
        self._list.doItemsLayout()
        self._select_first_visible()
        self._list.scrollToTop()

    def _select_first_visible(self) -> None:
        cur = self._list.currentItem()
        if cur is not None and not cur.isHidden():
            self._sync_add_button()
            return
        for i in range(self._list.count()):
            if not self._list.item(i).isHidden():
                self._list.setCurrentRow(i)
                self._sync_add_button()
                return
        self._list.setCurrentItem(None)
        self._sync_add_button()

    def _sync_add_button(self) -> None:
        item = self._list.currentItem()
        valid = item is not None and not item.isHidden() and bool(item.data(ROLE_NAME))
        self._add_btn.setEnabled(valid)
        self._add_btn.setText(f"Add {item.data(ROLE_NAME)}" if valid else "Add step")

    def _on_accept(self) -> None:
        item = self._list.currentItem()
        if item and not item.isHidden():
            self.selected_transform = item.data(ROLE_NAME)
            self.accept()
