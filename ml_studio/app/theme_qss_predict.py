"""QSS rules for the redesigned Predict page, tabs, cards, alerts, dropzone, and tables."""

from __future__ import annotations

from ml_studio.app.theme_qss_evaluate import _rgba
from ml_studio.app.theme_tokens import ColorPalette


def build_predict_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Predict page QSS parameterized by palette tokens."""
    return "\n".join([
        _pred_header_tabs_qss(p),
        _pred_cards_badges_qss(p),
        _pred_banners_qss(p),
        _pred_dropzone_qss(p),
        _pred_table_scroll_qss(p),
    ])


def _pred_header_tabs_qss(p: ColorPalette) -> str:
    return f"""
    QComboBox#PredModelCombo {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        padding: 5px 28px 5px 12px; font-size: 12px; font-weight: 600;
        min-height: 22px;
    }}
    QComboBox#PredModelCombo:hover {{ border-color: {p.primary}; }}
    QComboBox#PredModelCombo::drop-down {{
        subcontrol-origin: padding; subcontrol-position: top right;
        width: 24px; border: none; background: transparent;
    }}
    QComboBox#PredModelCombo::down-arrow {{ image: none; width: 0px; }}
    #PredModelBadge {{
        border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;
        background-color: {p.surface_raised}; color: {p.text_muted}; border: 1px solid {p.border};
    }}
    #PredModelBadge[loaded="true"] {{
        background-color: {_rgba(p.primary, 0.12)}; color: {p.primary};
        border: 1px solid {_rgba(p.primary, 0.45)};
    }}
    QPushButton#PredTabBtn {{
        background: transparent; color: {p.text_muted}; border: none;
        border-bottom: 2px solid transparent; border-radius: 0px;
        padding: 7px 6px 9px 6px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#PredTabBtn:hover {{ color: {p.text}; }}
    QPushButton#PredTabBtn[active="true"] {{
        color: {p.primary}; border-bottom: 2px solid {p.primary};
    }}
    #PredTabBadge {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 4px;
        padding: 1px 6px; font-size: 10px; font-weight: 600;
    }}
    #PredTabsHeaderSep {{ border-bottom: 1px solid {p.border_subtle}; background: transparent; }}
    """


def _pred_cards_badges_qss(p: ColorPalette) -> str:
    return f"""
    #PredCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #PredSubCard {{
        background-color: {_rgba(p.background, 0.55)}; border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    #PredEyebrow {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.8px; background: transparent;
    }}
    #PredColumnChip {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border_subtle}; border-radius: 5px;
        padding: 3px 8px; font-size: 11px; font-weight: 500;
    }}
    QPushButton#PredLinkBtn {{
        background: transparent; border: none; color: {p.primary};
        font-size: 12px; font-weight: 600; padding: 2px 4px; min-width: 0px;
    }}
    QPushButton#PredLinkBtn:hover {{ color: {p.primary_hover}; text-decoration: underline; }}
    QPushButton#PredDetailsBtn {{
        background: transparent; border: none; color: {p.text_muted};
        font-size: 11px; font-weight: 500; padding: 1px 2px; min-width: 0px; text-align: left;
    }}
    QPushButton#PredDetailsBtn:hover {{ color: {p.text}; }}
    """


def _pred_banners_qss(p: ColorPalette) -> str:
    err_bg = _rgba(p.danger, 0.09)
    err_bd = _rgba(p.danger, 0.45)
    warn_bg = _rgba(p.warning, 0.09)
    warn_bd = _rgba(p.warning, 0.45)
    return f"""
    #PredErrorBanner {{
        background-color: {err_bg}; border: 1px solid {err_bd};
        border-radius: 8px;
    }}
    #PredWarnBanner {{
        background-color: {warn_bg}; border: 1px solid {warn_bd};
        border-radius: 8px;
    }}
    """


def _pred_dropzone_qss(p: ColorPalette) -> str:
    return f"""
    #PredDropZone {{
        background-color: {_rgba(p.background, 0.55)};
        border: 1px dashed {p.border}; border-radius: 10px;
    }}
    #PredDropZone[dragActive="true"] {{
        border-color: {p.primary}; background-color: {_rgba(p.primary, 0.08)};
    }}
    #PredUploadIconBox {{
        background-color: {_rgba(p.primary, 0.14)};
        border: 1px solid {_rgba(p.primary, 0.35)}; border-radius: 10px;
    }}
    #PredEmptyChartBox {{
        background-color: {_rgba(p.background, 0.55)};
        border: 1px dashed {p.border}; border-radius: 9px;
    }}
    """


def _pred_table_scroll_qss(p: ColorPalette) -> str:
    return f"""
    QTableWidget#PredTable {{
        background-color: transparent; border: none;
        gridline-color: transparent; alternate-background-color: transparent;
        selection-background-color: {_rgba(p.primary, 0.14)}; selection-color: {p.text};
    }}
    QTableWidget#PredTable::item {{
        border-bottom: 1px solid {p.border_subtle}; padding: 4px 8px;
    }}
    QTableWidget#PredTable QHeaderView, QTableWidget#PredTable QHeaderView::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 4px 8px; font-size: 10px; font-weight: 600;
        letter-spacing: 0.7px; text-align: left;
    }}
    #PredScrollArea QScrollBar:vertical {{
        background: transparent; width: 6px; margin: 2px 0px;
    }}
    #PredScrollArea QScrollBar::handle:vertical {{
        background: {p.border}; border-radius: 3px; min-height: 24px;
    }}
    #PredScrollArea QScrollBar::add-line:vertical, #PredScrollArea QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
