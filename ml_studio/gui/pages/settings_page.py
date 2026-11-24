"""Application settings page with segmented theme switcher, toggles, and AI privacy panel."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.core.ai.explainer import (
    AnthropicProvider,
    OllamaProvider,
    Provider,
    get_stored_api_key,
    set_stored_api_key,
)
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.models_widgets import ToggleSwitchCheckBox
from ml_studio.gui.pages.settings_widgets import (
    ProviderChoiceCard,
    add_divider,
    build_privacy_card,
    make_setting_row,
)


class SettingsPage(BasePage):
    def __init__(self, container, parent=None):
        self._mode = ThemeMode.DARK
        self._custom_provider: Provider | None = None
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setObjectName("ModelsScrollArea")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 20, 28, 24)
        lay.setSpacing(14)

        lay.addLayout(self._build_header(body))
        lay.addWidget(self._build_appearance_card(body))
        lay.addWidget(self._build_ai_card(body))
        privacy_card, self._ai_privacy_note = build_privacy_card(body)
        lay.addWidget(privacy_card)
        lay.addStretch(1)
        scroll.setWidget(body)
        self._layout.addWidget(scroll)

    def _build_header(self, parent: QWidget) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("Settings", parent)
        title.setStyleSheet("font-size: 24px; font-weight: 800; background: transparent;")
        sub = QLabel("Appearance, saving and optional AI explanations", parent)
        sub.setObjectName("SettingsMutedText")
        col.addWidget(title)
        col.addWidget(sub)
        return col

    def _build_appearance_card(self, parent: QWidget) -> QFrame:
        card = QFrame(parent)
        card.setObjectName("SettingsPanelCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        hdr = QLabel("Appearance and behavior", card)
        hdr.setObjectName("SettingsSectionHeading")
        lay.addWidget(hdr)
        add_divider(lay, card)

        self._theme_cb = QComboBox(card)
        self._theme_cb.addItems(["Light", "Dark"])
        self._theme_cb.setCurrentText("Dark")
        self._theme_cb.hide()
        self._theme_cb.currentTextChanged.connect(self._on_theme_cb_changed)
        lay.addLayout(
            make_setting_row("Theme", "Choose how ML Studio looks.", self._build_theme_segment(card), parent=card)
        )
        add_divider(lay, card)

        self._autosave_cb = ToggleSwitchCheckBox(card, mode=self._mode)
        self._autosave_cb.setChecked(True)
        lay.addLayout(
            make_setting_row(
                "Autosave",
                "Save the project automatically whenever something changes.",
                self._autosave_cb,
                parent=card,
            )
        )
        return card

    def _build_theme_segment(self, parent: QWidget) -> QFrame:
        seg = QFrame(parent)
        seg.setObjectName("SettingsSegment")
        row = QHBoxLayout(seg)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self._btn_theme_dark = QPushButton("Dark", seg)
        self._btn_theme_light = QPushButton("Light", seg)
        grp = QButtonGroup(seg)
        grp.setExclusive(True)
        for btn, mode_lbl in ((self._btn_theme_dark, "Dark"), (self._btn_theme_light, "Light")):
            btn.setObjectName("SettingsSegmentBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            grp.addButton(btn)
            btn.clicked.connect(lambda _c=False, m=mode_lbl: self._theme_cb.setCurrentText(m))
            row.addWidget(btn)
        self._btn_theme_dark.setChecked(True)
        return seg

    def _build_ai_card(self, parent: QWidget) -> QFrame:
        card = QFrame(parent)
        card.setObjectName("SettingsPanelCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(14)
        lay.addLayout(self._build_ai_header(card))
        add_divider(lay, card)
        lay.addLayout(self._build_provider_row(card))
        lay.addLayout(self._build_ai_inputs(card))
        lay.addLayout(self._build_connection_row(card))
        return card

    def _build_ai_header(self, card: QFrame) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        title = QLabel("AI explanations", card)
        title.setObjectName("SettingsSectionHeading")
        badge = QLabel("optional", card)
        badge.setObjectName("SettingsOptionalBadge")
        lbl_en = QLabel("Enable AI explanations", card)
        lbl_en.setObjectName("SettingsMutedText")
        self._ai_enabled_cb = ToggleSwitchCheckBox(card, mode=self._mode)
        self._ai_enabled_cb.setChecked(False)
        row.addWidget(title)
        row.addWidget(badge)
        row.addStretch(1)
        row.addWidget(lbl_en)
        row.addWidget(self._ai_enabled_cb)
        return row

    def _build_provider_row(self, card: QFrame) -> QHBoxLayout:
        self._ai_provider_cb = QComboBox(card)
        self._ai_provider_cb.addItems(["Ollama (local)", "Anthropic"])
        self._ai_provider_cb.hide()
        self._ai_provider_cb.currentIndexChanged.connect(self._sync_provider_cards)

        right = QHBoxLayout()
        right.setSpacing(10)
        self._provider_ollama = ProviderChoiceCard(
            "Ollama (local)",
            "Runs on this computer. Nothing leaves your machine.",
            card,
        )
        self._provider_anthropic = ProviderChoiceCard(
            "Anthropic (cloud)",
            "Uses your own API key.",
            card,
        )
        self._provider_ollama.clicked.connect(lambda: self._ai_provider_cb.setCurrentIndex(0))
        self._provider_anthropic.clicked.connect(lambda: self._ai_provider_cb.setCurrentIndex(1))
        right.addWidget(self._provider_ollama, 1)
        right.addWidget(self._provider_anthropic, 1)
        self._sync_provider_cards(0)
        return make_setting_row(
            "Provider",
            "Where explanations are generated.",
            right,
            parent=card,
            left_stretch=4,
            right_stretch=6,
        )

    def _build_ai_inputs(self, card: QFrame) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(12)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(9)

        self._ai_model_edit = QLineEdit("llama3.2", card)
        self._ai_model_edit.setObjectName("SettingsInput")
        self._ai_model_edit.setFont(mono)
        self._ai_model_edit.setFixedWidth(300)
        model_row = make_setting_row(
            "Model",
            "The name of the model installed in Ollama.",
            self._ai_model_edit,
            parent=card,
        )
        self._model_desc_lbl = model_row.subtitle_label  # type: ignore[attr-defined]
        col.addLayout(model_row)

        self._ai_key_edit = QLineEdit(card)
        self._ai_key_edit.setObjectName("SettingsInput")
        self._ai_key_edit.setFont(mono)
        self._ai_key_edit.setFixedWidth(300)
        self._ai_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._ai_key_edit.setPlaceholderText("Not set")
        self._ai_key_edit.setToolTip("Stored in OS keyring (never in project files)")
        self._ai_key_edit.setText(get_stored_api_key())
        self._ai_key_edit.editingFinished.connect(
            lambda: set_stored_api_key(self._ai_key_edit.text().strip())
        )
        col.addLayout(
            make_setting_row(
                "Anthropic API key",
                "Only needed for the Anthropic provider. Stored in your OS keyring, never in project files.",
                self._ai_key_edit,
                parent=card,
            )
        )
        return col

    def _build_connection_row(self, card: QFrame) -> QHBoxLayout:
        right = QHBoxLayout()
        right.setSpacing(10)
        self._ai_test_btn = QPushButton("Test connection", card)
        self._ai_test_btn.setObjectName("SettingsTestBtn")
        self._ai_test_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ai_test_btn.clicked.connect(self.test_ai_connection)
        self._ai_status_label = QLabel("Not tested yet", card)
        self._ai_status_label.setObjectName("SettingsMutedText")
        right.addWidget(self._ai_test_btn)
        right.addWidget(self._ai_status_label)
        return make_setting_row("Connection", "Check that the provider is reachable.", right, parent=card)

    def _sync_provider_cards(self, index: int) -> None:
        is_ollama = index == 0
        self._provider_ollama.set_selected(is_ollama)
        self._provider_anthropic.set_selected(not is_ollama)
        if hasattr(self, "_model_desc_lbl"):
            self._model_desc_lbl.setText(
                "The name of the model installed in Ollama."
                if is_ollama
                else "The Anthropic model name to use (e.g. claude-3-5-haiku-latest)."
            )

    def _on_theme_cb_changed(self, text: str) -> None:
        is_dark = text == "Dark"
        for btn, state in ((self._btn_theme_dark, is_dark), (self._btn_theme_light, not is_dark)):
            btn.blockSignals(True)
            btn.setChecked(state)
            btn.blockSignals(False)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        for cb in (self._autosave_cb, self._ai_enabled_cb):
            cb.set_theme_mode(mode)
        self._theme_cb.blockSignals(True)
        self.set_theme_selection(mode)
        self._theme_cb.blockSignals(False)

    def selected_theme(self) -> ThemeMode:
        return ThemeMode.DARK if self._theme_cb.currentText() == "Dark" else ThemeMode.LIGHT

    def set_theme_selection(self, mode: ThemeMode) -> None:
        text = "Dark" if mode == ThemeMode.DARK else "Light"
        self._theme_cb.setCurrentText(text)
        self._on_theme_cb_changed(text)

    def autosave_enabled(self) -> bool:
        return self._autosave_cb.isChecked()

    def ai_enabled(self) -> bool:
        return bool(self._ai_enabled_cb.isChecked())

    def set_ai_enabled(self, enabled: bool) -> None:
        self._ai_enabled_cb.setChecked(bool(enabled))

    def set_ai_provider(self, provider: Provider) -> None:
        self._custom_provider = provider

    def build_ai_provider(self) -> Provider:
        if self._custom_provider is not None:
            return self._custom_provider
        model = self._ai_model_edit.text().strip()
        if "Anthropic" in self._ai_provider_cb.currentText():
            key = self._ai_key_edit.text().strip()
            if key:
                set_stored_api_key(key)
            return AnthropicProvider(model=model or "claude-3-5-haiku-latest")
        return OllamaProvider(model=model or "llama3.2")

    def test_ai_connection(self) -> tuple[bool, str]:
        provider = self.build_ai_provider()
        ok, msg = (
            provider.test_connection()
            if hasattr(provider, "test_connection")
            else (True, f"Provider '{provider.name}' ready.")
        )
        self._ai_status_label.setObjectName("SuccessText" if ok else "DangerText")
        self._ai_status_label.style().unpolish(self._ai_status_label)
        self._ai_status_label.style().polish(self._ai_status_label)
        self._ai_status_label.setText(msg)
        return ok, msg
