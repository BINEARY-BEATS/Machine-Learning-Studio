"""QSS rules for Model Registry table, detail panel, chip cards, empty state, and Local API panel."""

from __future__ import annotations

from ml_studio.app.theme_qss_evaluate import _rgba
from ml_studio.app.theme_tokens import ColorPalette


def build_models_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Models page QSS parameterized by palette tokens."""
    return "\n".join([
        _models_cards_qss(p),
        _models_table_qss(p),
        _models_buttons_qss(p),
        _models_serve_qss(p),
    ])


def _models_cards_qss(p: ColorPalette) -> str:
    return f"""
    #ModelsPanelCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 12px;
    }}
    #ModelsSubCard {{
        background-color: {_rgba(p.background, 0.65)}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #ModelsMetaChip {{
        background-color: {p.surface_raised}; border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    #ModelsEyebrow {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.8px; background: transparent;
    }}
    #ModelsMutedText {{
        color: {p.text_muted}; font-size: 11px; background: transparent;
    }}
    #ModelsDivider {{
        background-color: {p.border_subtle}; border: none; min-height: 1px; max-height: 1px;
    }}
    #SelectionBadge {{
        background-color: {_rgba(p.primary, 0.14)}; color: {p.primary};
        border: 1px solid {_rgba(p.primary, 0.45)}; border-radius: 6px;
        padding: 2px 9px; font-size: 11px; font-weight: 600;
    }}
    #ModelsEmptyIconBox {{
        background-color: {_rgba(p.primary, 0.14)};
        border: 1px solid {_rgba(p.primary, 0.35)}; border-radius: 12px;
    }}
    #ModelsEmptyHeader {{
        background-color: {p.surface_raised};
        border-bottom: 1px solid {p.border_subtle};
        border-top-left-radius: 11px; border-top-right-radius: 11px;
    }}
    """


def _models_table_qss(p: ColorPalette) -> str:
    return f"""
    QSplitter::handle {{ background: transparent; }}
    QTableWidget#ModelRegistryTable {{
        background-color: transparent; border: none;
        gridline-color: transparent; alternate-background-color: transparent;
        selection-background-color: transparent; selection-color: {p.text};
    }}
    QTableWidget#ModelRegistryTable::item, QTableWidget#ModelRegistryTable::item:selected {{
        border: none; padding: 0px; background: transparent;
    }}
    QTableWidget#ModelRegistryTable QHeaderView, QTableWidget#ModelRegistryTable QHeaderView::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 6px 4px; font-size: 10px; font-weight: 600;
        letter-spacing: 0.5px; text-align: left;
    }}
    """


def _models_buttons_qss(p: ColorPalette) -> str:
    return f"""
    QPushButton#ModelsCompactBtn {{
        background: transparent; color: {p.text};
        border: 1px solid {p.border}; border-radius: 8px;
        padding: 5px 10px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#ModelsCompactBtn:hover {{ background-color: {p.surface_raised}; border-color: {p.primary}; }}
    QPushButton#ModelsCompactBtn:disabled {{ color: {p.text_disabled}; border-color: {p.border_subtle}; opacity: 0.5; }}
    QPushButton#ModelsPrimaryBtn {{
        background-color: {p.primary}; color: {p.on_primary};
        border: none; border-radius: 8px;
        padding: 5px 10px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#ModelsPrimaryBtn:hover {{ background-color: {p.primary_hover}; }}
    QPushButton#ModelsPrimaryBtn:disabled {{ background-color: {p.border}; color: {p.text_disabled}; }}
    QPushButton#ModelsProdBtn {{
        background: transparent; color: {p.primary};
        border: 1px solid {_rgba(p.primary, 0.55)}; border-radius: 8px;
        padding: 5px 10px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#ModelsProdBtn:hover {{ background-color: {_rgba(p.primary, 0.12)}; }}
    QPushButton#ModelsProdBtn:disabled {{ color: {p.text_disabled}; border-color: {p.border_subtle}; }}
    QPushButton#ModelsDangerBtn {{
        background: transparent; color: {p.danger};
        border: 1px solid {_rgba(p.danger, 0.45)}; border-radius: 8px;
        padding: 5px 10px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#ModelsDangerBtn:hover {{ background-color: {_rgba(p.danger, 0.12)}; }}
    QPushButton#ModelsDangerBtn:disabled {{ color: {p.text_disabled}; border-color: {p.border_subtle}; }}
    """


def _models_serve_qss(p: ColorPalette) -> str:
    return f"""
    QLineEdit#ModelsServeInput {{
        background-color: {_rgba(p.background, 0.88)}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 8px;
        padding: 7px 10px; font-size: 12px;
    }}
    #ModelsQrFrame {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border_subtle}; border-radius: 8px;
        padding: 4px;
    }}
    QTextEdit#ModelsServeLog {{
        background-color: {_rgba(p.background, 0.90)}; color: {p.text_muted};
        border: 1px solid {p.border_subtle}; border-radius: 8px;
        padding: 8px 10px; font-size: 11px;
    }}
    #ModelsScrollArea QScrollBar:vertical {{
        background: transparent; width: 6px; margin: 2px 0px;
    }}
    #ModelsScrollArea QScrollBar::handle:vertical {{
        background: {p.border}; border-radius: 3px; min-height: 24px;
    }}
    #ModelsScrollArea QScrollBar::add-line:vertical, #ModelsScrollArea QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
