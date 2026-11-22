"""Collapsible sidebar matching the ML Studio expanded/collapsed rail design."""

from __future__ import annotations

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.shell.navigation import NAV_ITEMS
from ml_studio.gui.shell.sidebar_icons import draw_nav_icon
from ml_studio.gui.shell.sidebar_widgets import (
    SidebarHoverPopover,
    SidebarNavItemButton,
    SidebarRunPill,
)

_DEFAULT_HOVERS = {
    "home": "Lab overview",
    "data": "No dataset loaded",
    "prepare": "Column roles & steps",
    "train": "0 experiments",
    "evaluate": "Metrics & charts",
    "predict": "Score & explain",
    "models": "0 registered models",
    "settings": "Preferences & theme",
}


class Sidebar(QFrame):
    """Left navigation rail supporting expanded (256px) and collapsed (72px) modes."""

    navigate = pyqtSignal(str)
    theme_toggle_requested = pyqtSignal()
    EXPANDED_WIDTH = 256
    COLLAPSED_WIDTH = 72
    MAX_WIDTH = 320

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self._mode = ThemeMode.DARK
        self._collapsed = False
        self._buttons: dict[str, SidebarNavItemButton] = {}
        self._section_labels: list[QLabel] = []
        self._popover = SidebarHoverPopover(self)
        self.setMinimumWidth(self.COLLAPSED_WIDTH)
        self.setMaximumWidth(self.MAX_WIDTH)
        self.resize(self.EXPANDED_WIDTH, self.height())
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self._build_layout()

    def _build_layout(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 10, 0, 10)
        outer.setSpacing(8)
        outer.addWidget(self._wrap_padded(self._build_header(), 12))
        self._status_pill = SidebarRunPill(mode=self._mode)
        self._run_chip = self._status_pill._primary
        outer.addWidget(self._wrap_padded(self._status_pill, 12))
        self._project_card = self._build_project_card()
        outer.addWidget(self._wrap_padded(self._project_card, 12))
        outer.addWidget(self._build_nav_scroll(), 1)
        outer.addWidget(self._build_footer())

    def _wrap_padded(self, widget: QWidget, pad_x: int) -> QWidget:
        box = QWidget()
        row = QVBoxLayout(box)
        row.setContentsMargins(pad_x, 0, pad_x, 0)
        row.setSpacing(0)
        row.addWidget(widget)
        return box

    def _build_header(self) -> QWidget:
        hdr = QWidget()
        self._hdr_grid = QGridLayout(hdr)
        self._hdr_grid.setContentsMargins(0, 0, 0, 0)
        self._hdr_grid.setHorizontalSpacing(10)
        self._hdr_grid.setVerticalSpacing(8)
        self._logo = QLabel("ML")
        self._logo.setObjectName("SidebarLogoBadge")
        self._logo.setFixedSize(36, 36)
        self._logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._brand_box = self._build_brand_text()
        self._collapse_btn = QPushButton("«")
        self._collapse_btn.setObjectName("SidebarCollapseBtn")
        self._collapse_btn.setFixedSize(28, 28)
        self._collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._collapse_btn.setToolTip("Collapse sidebar")
        self._collapse_btn.clicked.connect(self.toggle_collapse)
        self._place_header_items()
        return hdr

    def _build_brand_text(self) -> QWidget:
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(1)
        title = QLabel("ML Studio")
        title.setObjectName("SidebarBrandTitle")
        sub = QLabel("Local lab")
        sub.setObjectName("SidebarBrandSub")
        col.addWidget(title)
        col.addWidget(sub)
        return box

    def _place_header_items(self) -> None:
        self._hdr_grid.removeWidget(self._logo)
        self._hdr_grid.removeWidget(self._brand_box)
        self._hdr_grid.removeWidget(self._collapse_btn)
        if self._collapsed:
            self._brand_box.hide()
            self._hdr_grid.setColumnStretch(1, 0)
            self._hdr_grid.addWidget(self._logo, 0, 0, alignment=Qt.AlignmentFlag.AlignCenter)
            self._hdr_grid.addWidget(self._collapse_btn, 1, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        else:
            self._brand_box.show()
            self._hdr_grid.addWidget(self._logo, 0, 0, alignment=Qt.AlignmentFlag.AlignVCenter)
            self._hdr_grid.addWidget(self._brand_box, 0, 1, alignment=Qt.AlignmentFlag.AlignVCenter)
            self._hdr_grid.addWidget(self._collapse_btn, 0, 2, alignment=Qt.AlignmentFlag.AlignVCenter)
            self._hdr_grid.setColumnStretch(1, 1)

    def _build_project_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("SidebarProjectCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(4)
        cap = QLabel("PROJECT")
        cap.setObjectName("SidebarProjectCap")
        self._project_name = QLabel("Untitled Project")
        self._project_name.setObjectName("SidebarProjectName")
        self._dataset_pill = QLabel("")
        self._dataset_pill.setObjectName("SidebarDatasetPill")
        self._dataset_pill.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._dataset_pill.hide()
        col.addWidget(cap)
        col.addWidget(self._project_name)
        col.addWidget(self._dataset_pill)
        return card

    def _build_nav_scroll(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setAutoFillBackground(False)
        body = QWidget()
        self._body_layout = QVBoxLayout(body)
        self._body_layout.setContentsMargins(0, 2, 0, 4)
        self._body_layout.setSpacing(2)
        self._populate_nav_items()
        self._body_layout.addStretch(1)
        scroll.setWidget(body)
        return scroll

    def _populate_nav_items(self) -> None:
        current_section = ""
        for item in NAV_ITEMS:
            if item.key == "settings":
                continue
            if item.section != current_section:
                current_section = item.section
                sec = QLabel(current_section.upper())
                sec.setObjectName("NavSection")
                sec.setContentsMargins(14, 4, 12, 2)
                self._section_labels.append(sec)
                self._body_layout.addWidget(sec)
            self._body_layout.addWidget(self._make_nav_button(item.key, item.label))

    def _make_nav_button(self, key: str, label: str) -> SidebarNavItemButton:
        btn = SidebarNavItemButton(key, label, mode=self._mode)
        btn.set_badge("", "", _DEFAULT_HOVERS.get(key, ""))
        btn.clicked.connect(lambda _c=False, k=key: self._on_nav(k))
        btn.hover_changed.connect(self._on_btn_hover)
        self._buttons[key] = btn
        return btn

    def _build_footer(self) -> QWidget:
        foot = QWidget()
        col = QVBoxLayout(foot)
        col.setContentsMargins(0, 4, 0, 0)
        col.setSpacing(8)
        div_wrap = QFrame()
        div_wrap.setObjectName("SidebarDivider")
        col.addWidget(self._wrap_padded(div_wrap, 12))
        col.addWidget(self._make_nav_button("settings", "Settings"))
        self._utility_bar = self._build_utility_row()
        col.addWidget(self._utility_bar)
        return foot

    def _build_utility_row(self) -> QWidget:
        row_w = QWidget()
        row = QHBoxLayout(row_w)
        row.setContentsMargins(16, 0, 14, 0)
        self._memory_lbl = QLabel("Memory 0.0 MB")
        self._memory_lbl.setObjectName("SidebarMemoryLabel")
        self._memory_lbl.hide()
        self._theme_btn = QPushButton()
        self._theme_btn.setObjectName("SidebarThemeBtn")
        self._theme_btn.setFixedSize(28, 28)
        self._theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._theme_btn.setToolTip("Toggle theme")
        self._theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        row.addWidget(self._memory_lbl)
        row.addStretch(1)
        row.addWidget(self._theme_btn)
        self._refresh_theme_icon()
        return row_w

    def _refresh_theme_icon(self) -> None:
        self._theme_btn.setIcon(draw_nav_icon("moon", color_token(self._mode, "text_muted"), 14))

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._status_pill.set_theme_mode(mode)
        for btn in self._buttons.values():
            btn.set_theme_mode(mode)
        self._refresh_theme_icon()

    def set_active(self, key: str) -> None:
        for nav_key, btn in self._buttons.items():
            btn.set_active(nav_key == key)

    def _on_nav(self, key: str) -> None:
        self._popover.hide()
        self.set_active(key)
        self.navigate.emit(key)

    def _on_btn_hover(self, key: str, entered: bool) -> None:
        if not entered or not self._collapsed:
            self._popover.hide()
            return
        btn = self._buttons.get(key)
        if btn is None:
            return
        self._popover.show_for(btn, btn._label_text, btn.hover_subtitle())

    def set_run_state(self, state: str) -> None:
        """Update sidebar status pill: idle | profiling | training | failed | ready."""
        self._status_pill.set_run_state(state)

    def update_context(
        self,
        *,
        project_name: str,
        dataset_name: str | None,
        row_count: int = 0,
        col_count: int = 0,
        memory_mb: float = 0.0,
        prepare_steps: int = 0,
        runs_count: int = 0,
        models_count: int = 0,
        eval_sub: str = "",
        latest_model: str = "",
    ) -> None:
        """Refresh project card, nav badges, hover captions, and memory footprint."""
        self._project_name.setText(project_name or "Untitled Project")
        has_data = bool(dataset_name)
        self._dataset_pill.setText(dataset_name or "")
        self._dataset_pill.setVisible(has_data)
        self._memory_lbl.setText(f"Memory {memory_mb:.1f} MB")
        self._memory_lbl.setVisible(has_data)
        self._buttons["data"].set_badge(
            "done" if has_data else "",
            hover_sub=f"{row_count:,} rows · {col_count} cols" if has_data else "No dataset loaded",
        )
        self._buttons["prepare"].set_badge(
            "count" if has_data else "",
            str(prepare_steps),
            hover_sub=f"{prepare_steps} pipeline step" + ("" if prepare_steps == 1 else "s"),
        )
        self._buttons["train"].set_badge(
            "count" if runs_count > 0 else "",
            str(runs_count),
            hover_sub=f"{runs_count} experiment" + ("" if runs_count == 1 else "s"),
        )
        self._buttons["evaluate"].set_badge(
            "done" if runs_count > 0 else "",
            hover_sub=eval_sub or ("Metrics & charts" if runs_count else "No experiments yet"),
        )
        self._buttons["predict"].set_badge("", hover_sub=latest_model or "Score & explain")
        self._buttons["models"].set_badge(
            "count" if models_count > 0 else "",
            str(models_count),
            hover_sub=f"{models_count} registered model" + ("" if models_count == 1 else "s"),
        )

    def sizeHint(self) -> QSize:
        w = self.COLLAPSED_WIDTH if self._collapsed else self.EXPANDED_WIDTH
        return QSize(w, super().sizeHint().height())

    def toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        self._popover.hide()
        target = self.COLLAPSED_WIDTH if self._collapsed else self.EXPANDED_WIDTH
        self._collapse_btn.setText("»" if self._collapsed else "«")
        self._collapse_btn.setToolTip("Expand sidebar" if self._collapsed else "Collapse sidebar")
        self._place_header_items()
        self._status_pill.set_collapsed(self._collapsed)
        self._project_card.parentWidget().setVisible(not self._collapsed)
        self._utility_bar.setVisible(not self._collapsed)
        for lbl in self._section_labels:
            lbl.setVisible(not self._collapsed)
        for btn in self._buttons.values():
            btn.set_collapsed(self._collapsed)
        self._animate_width(target)

    def _animate_width(self, target: int) -> None:
        self.setMaximumWidth(self.COLLAPSED_WIDTH if self._collapsed else self.MAX_WIDTH)
        anim = QPropertyAnimation(self, b"minimumWidth", self)
        anim.setDuration(180)
        anim.setStartValue(self.width())
        anim.setEndValue(target)
        anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        anim.finished.connect(lambda: self._finish_collapse_anim(target))
        anim.start()
        self._width_anim = anim

    def _finish_collapse_anim(self, target: int) -> None:
        self.setMinimumWidth(self.COLLAPSED_WIDTH)
        self.setMaximumWidth(self.COLLAPSED_WIDTH if self._collapsed else self.MAX_WIDTH)
        parent = self.parent()
        if parent is not None and hasattr(parent, "setSizes"):
            sizes = parent.sizes()
            if len(sizes) >= 2:
                total = sum(sizes)
                parent.setSizes([target, max(total - target, 100)])
