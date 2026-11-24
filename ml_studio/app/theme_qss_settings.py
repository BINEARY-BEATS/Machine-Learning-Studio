"""QSS rules for Settings page cards, segmented theme toggle, provider choice cards, and privacy panel."""

from __future__ import annotations

from ml_studio.app.theme_qss_evaluate import _rgba
from ml_studio.app.theme_tokens import ColorPalette


def build_settings_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Settings page QSS parameterized by palette tokens."""
    return "\n".join([
        _settings_cards_qss(p),
        _settings_controls_qss(p),
        _settings_inputs_qss(p),
        _settings_privacy_qss(p),
    ])


def _settings_cards_qss(p: ColorPalette) -> str:
    return f"""
    #SettingsPanelCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 12px;
    }}
    #SettingsDivider {{
        background-color: {p.border_subtle}; border: none; min-height: 1px; max-height: 1px;
    }}
    #SettingsSectionHeading {{
        color: {p.text}; font-size: 14px; font-weight: 700; background: transparent;
    }}
    #SettingsRowTitle {{
        color: {p.text}; font-size: 13px; font-weight: 600; background: transparent;
    }}
    #SettingsMutedText {{
        color: {p.text_muted}; font-size: 12px; background: transparent;
    }}
    #SettingsOptionalBadge {{
        color: {p.text_muted}; background-color: {p.surface_raised};
        border: 1px solid {p.border}; border-radius: 6px;
        padding: 2px 8px; font-size: 11px; font-weight: 500;
    }}
    """


def _settings_controls_qss(p: ColorPalette) -> str:
    return f"""
    #SettingsSegment {{
        background-color: {p.surface_raised}; border: 1px solid {p.border};
        border-radius: 8px;
    }}
    QPushButton#SettingsSegmentBtn {{
        background: transparent; color: {p.text_muted};
        border: 1px solid transparent; border-radius: 6px;
        padding: 5px 14px; font-size: 12px; font-weight: 600; min-width: 48px;
    }}
    QPushButton#SettingsSegmentBtn:hover {{ color: {p.text}; }}
    QPushButton#SettingsSegmentBtn:checked {{
        background-color: {_rgba(p.primary, 0.16)}; color: {p.primary};
        border: 1px solid {_rgba(p.primary, 0.55)};
    }}
    QFrame#SettingsChoiceCard {{
        background-color: {p.surface_raised}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    QFrame#SettingsChoiceCard:hover {{ border-color: {p.border}; }}
    QFrame#SettingsChoiceCard[selected="true"] {{
        background-color: {_rgba(p.primary, 0.08)};
        border: 1px solid {_rgba(p.primary, 0.62)};
    }}
    #SettingsChoiceTitle {{
        color: {p.text}; font-size: 13px; font-weight: 700; background: transparent;
    }}
    QFrame#SettingsChoiceCard[selected="true"] #SettingsChoiceTitle {{ color: {p.primary}; }}
    #SettingsChoiceDesc {{
        color: {p.text_muted}; font-size: 11px; background: transparent;
    }}
    """


def _settings_inputs_qss(p: ColorPalette) -> str:
    return f"""
    QLineEdit#SettingsInput {{
        background-color: {_rgba(p.background, 0.85)}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 8px;
        padding: 7px 11px; font-size: 12px;
    }}
    QLineEdit#SettingsInput:focus {{ border-color: {p.primary}; }}
    QPushButton#SettingsTestBtn {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 8px;
        padding: 6px 14px; font-size: 12px; font-weight: 600;
    }}
    QPushButton#SettingsTestBtn:hover {{ border-color: {p.primary}; }}
    """


def _settings_privacy_qss(p: ColorPalette) -> str:
    return f"""
    #SettingsPrivacySentCard {{
        background-color: {_rgba(p.primary, 0.06)};
        border: 1px solid {_rgba(p.primary, 0.42)}; border-radius: 10px;
    }}
    #SettingsPrivacyNeverCard {{
        background-color: {_rgba(p.danger, 0.05)};
        border: 1px solid {_rgba(p.danger, 0.36)}; border-radius: 10px;
    }}
    #SettingsSentHeader {{
        color: {p.primary}; font-size: 11px; font-weight: 700;
        letter-spacing: 0.7px; background: transparent;
    }}
    #SettingsNeverHeader {{
        color: {p.danger}; font-size: 11px; font-weight: 700;
        letter-spacing: 0.7px; background: transparent;
    }}
    #SettingsPrivacyIconOk {{
        color: {p.primary}; font-size: 12px; font-weight: 700; background: transparent;
    }}
    #SettingsPrivacyIconNo {{
        color: {p.danger}; font-size: 12px; font-weight: 700; background: transparent;
    }}
    #SettingsPrivacyText {{ color: {p.text}; font-size: 12px; background: transparent; }}
    #SettingsPrivacyNote {{ color: {p.text_muted}; font-size: 11px; background: transparent; }}
    """
