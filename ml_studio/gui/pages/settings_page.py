"""Application settings page (including optional private AI explainer settings)."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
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
from ml_studio.gui.widgets.card import Card

PRIVACY_NOTE = (
    "Privacy note: When AI explanations are enabled, ML Studio sends ONLY aggregate "
    "metadata: task type, scalar metrics vs baseline, verdict reasons, top feature names "
    "with importance scores, data-quality issue summaries, and drift summary. "
    "Raw dataset rows and cell values are NEVER sent (unless you explicitly tick "
    "'include values' on a single prediction)."
)


class SettingsPage(BasePage):
    def __init__(self, container, parent=None):
        self._theme_cb = None
        self._autosave_cb = None
        self._ai_enabled_cb = None
        self._ai_provider_cb = None
        self._ai_model_edit = None
        self._ai_key_edit = None
        self._ai_test_btn = None
        self._ai_status_label = None
        self._custom_provider: Provider | None = None
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        self._layout.addWidget(title)

        card = Card("Appearance & behavior")
        form = QFormLayout()
        self._theme_cb = QComboBox()
        self._theme_cb.addItems(["Light", "Dark"])
        self._autosave_cb = QCheckBox("Autosave project on changes")
        self._autosave_cb.setChecked(True)
        form.addRow("Theme:", self._theme_cb)
        form.addRow("", self._autosave_cb)
        card.add_layout(form)
        self._layout.addWidget(card)
        self._layout.addWidget(self._build_ai_card())
        self._layout.addStretch()

    def _build_ai_card(self) -> Card:
        ai_card = Card("AI explanations (optional)")
        self._ai_enabled_cb = QCheckBox("Enable AI explanations")
        self._ai_enabled_cb.setChecked(False)  # OFF by default
        ai_card.add_widget(self._ai_enabled_cb)

        form = QFormLayout()
        self._ai_provider_cb = QComboBox()
        self._ai_provider_cb.addItems(["Ollama (local)", "Anthropic"])
        self._ai_model_edit = QLineEdit("llama3.2")
        self._ai_key_edit = QLineEdit()
        self._ai_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._ai_key_edit.setPlaceholderText("Stored in OS keyring (never in project files)")
        self._ai_key_edit.setText(get_stored_api_key())
        self._ai_key_edit.editingFinished.connect(
            lambda: set_stored_api_key(self._ai_key_edit.text().strip())
        )
        form.addRow("Provider:", self._ai_provider_cb)
        form.addRow("Model:", self._ai_model_edit)
        form.addRow("Anthropic API key:", self._ai_key_edit)
        ai_card.add_layout(form)

        row = QHBoxLayout()
        self._ai_test_btn = QPushButton("Test connection")
        self._ai_test_btn.setObjectName("GhostButton")
        self._ai_test_btn.clicked.connect(self.test_ai_connection)
        self._ai_status_label = QLabel("")
        row.addWidget(self._ai_test_btn)
        row.addWidget(self._ai_status_label, 1)
        ai_card.add_layout(row)

        note = QLabel(PRIVACY_NOTE)
        note.setObjectName("TextMuted")
        note.setWordWrap(True)
        self._ai_privacy_note = note
        ai_card.add_widget(note)
        return ai_card

    def selected_theme(self) -> ThemeMode:
        return ThemeMode.DARK if self._theme_cb.currentText() == "Dark" else ThemeMode.LIGHT

    def set_theme_selection(self, mode: ThemeMode) -> None:
        self._theme_cb.setCurrentText("Dark" if mode == ThemeMode.DARK else "Light")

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
        if hasattr(provider, "test_connection"):
            ok, msg = provider.test_connection()
        else:
            ok, msg = True, f"Provider '{provider.name}' ready."
        self._ai_status_label.setText(msg)
        return ok, msg
