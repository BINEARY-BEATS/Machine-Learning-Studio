"""Home dashboard switching between Welcome and Pipeline workspace views."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QLabel, QScrollArea, QStackedWidget

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.home_pipeline import HomePipelineView
from ml_studio.gui.pages.home_state import build_home_snapshot
from ml_studio.gui.pages.home_welcome import HomeWelcomeView


class HomePage(BasePage):
    """Home page displaying first-launch onboarding or live workspace pipeline."""

    navigate_requested = pyqtSignal(str)
    data_tab_requested = pyqtSignal(int)
    predict_tab_requested = pyqtSignal(int)
    load_sample_requested = pyqtSignal()
    start_api_requested = pyqtSignal()

    def __init__(self, container, parent=None) -> None:
        self._mode = ThemeMode.DARK
        self._wired_empty = False
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(8, 8, 8, 8)
        self._layout.setSpacing(0)
        self._scroll = QScrollArea()
        self._scroll.setObjectName("HomeScrollArea")
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.viewport().setAutoFillBackground(False)
        self._stack = QStackedWidget()
        self._stack.setObjectName("HomeStack")
        self._welcome_view = HomeWelcomeView(mode=self._mode)
        self._pipeline_view = HomePipelineView(mode=self._mode)
        self._stack.addWidget(self._welcome_view)
        self._stack.addWidget(self._pipeline_view)
        self._scroll.setWidget(self._stack)
        self._layout.addWidget(self._scroll, 1)

        self._new_btn = self._pipeline_view.new_btn
        self._open_btn = self._pipeline_view.open_btn
        self._import_btn = self._pipeline_view.import_btn
        self._compat_project = QLabel("Untitled Project")
        self._row_project = (QLabel("Project"), QLabel(), self._compat_project)

        self._connect_view_signals()

    def _connect_view_signals(self) -> None:
        self._welcome_view.load_sample_requested.connect(self.load_sample_requested.emit)
        self._welcome_view.navigate_requested.connect(self.navigate_requested.emit)
        self._pipeline_view.navigate_requested.connect(self.navigate_requested.emit)
        self._pipeline_view.data_tab_requested.connect(self.data_tab_requested.emit)
        self._pipeline_view.predict_tab_requested.connect(self.predict_tab_requested.emit)
        self._pipeline_view.start_api_requested.connect(self.start_api_requested.emit)

    def wire_empty_actions(self, new_cb, open_cb, import_cb) -> None:
        """Connect welcome action cards cleanly to main window handlers."""
        if self._wired_empty:
            return
        self._wired_empty = True
        self._open_cb = open_cb
        self._import_cb = import_cb
        self._new_cb = new_cb
        if open_cb is not None:
            self._welcome_view.open_requested.connect(open_cb)
        if import_cb is not None:
            self._welcome_view.import_requested.connect(import_cb)

    def refresh_stats(self, controller, pages=None) -> None:
        """Refresh Home stage cards and switch between Welcome and Pipeline views."""
        if pages is None:
            win = self.window()
            pages = getattr(win, "_pages", None)
        snap = build_home_snapshot(controller, pages, container=self.container)
        self._compat_project.setText(snap.project_name)
        self._pipeline_view.apply_snapshot(snap)
        self._stack.setCurrentIndex(1 if snap.is_returning else 0)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._welcome_view.set_theme_mode(mode)
        self._pipeline_view.set_theme_mode(mode)

    def on_show(self) -> None:
        win = self.window()
        controller = getattr(win, "controller", None)
        pages = getattr(win, "_pages", None)
        if controller is not None:
            self.refresh_stats(controller, pages)
