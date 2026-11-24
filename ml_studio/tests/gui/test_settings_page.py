"""Tests for the redesigned SettingsPage layout, toggles, theme segment, and privacy panel."""

from __future__ import annotations

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.app.theme import ThemeMode
from ml_studio.gui.pages.models_widgets import ToggleSwitchCheckBox
from ml_studio.gui.pages.settings_page import SettingsPage


def test_settings_defaults_and_controls(qtbot):
    page = SettingsPage(AppContainer(AppConfig()))
    qtbot.addWidget(page)

    assert isinstance(page._autosave_cb, ToggleSwitchCheckBox)
    assert isinstance(page._ai_enabled_cb, ToggleSwitchCheckBox)
    assert page.autosave_enabled() is True
    assert page.ai_enabled() is False
    assert page._ai_status_label.text() == "Not tested yet"
    assert page._ai_model_edit.text() == "llama3.2"
    assert page._ai_key_edit.placeholderText() == "Not set"
    assert "NEVER sent" in page._ai_privacy_note.text()


def test_settings_theme_segment_and_provider_cards(qtbot):
    from PyQt6.QtCore import Qt

    page = SettingsPage(AppContainer(AppConfig()))
    qtbot.addWidget(page)
    page.show()

    events = []
    page._theme_cb.currentTextChanged.connect(events.append)

    page._btn_theme_light.click()
    assert page.selected_theme() == ThemeMode.LIGHT
    assert page._btn_theme_light.isChecked()
    assert not page._btn_theme_dark.isChecked()
    assert "Light" in events

    page.set_theme_mode(ThemeMode.DARK)
    assert page.selected_theme() == ThemeMode.DARK
    assert page._btn_theme_dark.isChecked()

    assert page._provider_ollama.property("selected") == "true"
    qtbot.mouseClick(page._provider_anthropic, Qt.MouseButton.LeftButton)
    assert "Anthropic" in page._ai_provider_cb.currentText()
    assert page._provider_anthropic.property("selected") == "true"
    assert page._provider_ollama.property("selected") == "false"
