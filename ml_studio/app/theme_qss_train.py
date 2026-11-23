"""QSS styling rules for the redesigned Train wizard, AutoML modal, and Progress panel."""

from __future__ import annotations

from ml_studio.app.theme_tokens import ColorPalette


def _rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    r, g, b = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def build_train_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Train wizard and AutoML QSS parameterized by palette tokens."""
    return "\n".join([
        _train_shell_qss(p),
        _train_cards_qss(p),
        _train_chips_qss(p),
        _train_slider_qss(p),
        _train_table_qss(p),
        _train_progress_qss(p),
    ])


def _train_shell_qss(p: ColorPalette) -> str:
    return f"""
    #TrainMainCard, #TrainSetupSidebar {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #TrainEyebrow {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.8px; background: transparent;
    }}
    #TrainStatBox {{
        background-color: {_rgba(p.background, 0.72)}; border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    #TrainSetupRow {{ border-bottom: 1px solid {p.border_subtle}; background: transparent; }}
    #TrainSetupKey {{ color: {p.text_muted}; font-size: 12px; background: transparent; }}
    #TrainSetupVal {{ color: {p.text}; font-size: 12px; font-weight: 600; background: transparent; }}
    #TrainLinkBtn {{
        background: transparent; border: none; color: {p.primary};
        font-size: 11px; font-weight: 600; padding: 0px 2px; min-width: 0px;
    }}
    #TrainLinkBtn:hover {{ text-decoration: underline; }}
    """


def _train_cards_qss(p: ColorPalette) -> str:
    sel_bg = _rgba(p.primary, 0.08)
    teal_bg = _rgba(p.primary, 0.14)
    teal_bd = _rgba(p.primary, 0.48)
    return f"""
    #TrainOptionCard {{
        background-color: {_rgba(p.background, 0.72)}; border: 1px solid {p.border};
        border-radius: 9px;
    }}
    #TrainOptionCard:hover {{ border-color: {p.primary}; }}
    #TrainOptionCard[selected="true"] {{
        background-color: {sel_bg}; border: 1px solid {p.primary};
    }}
    #TrainOptionTitle {{ color: {p.text}; font-size: 13px; font-weight: 700; background: transparent; }}
    #TrainOptionTitle[selected="true"] {{ color: {p.primary}; }}
    #TrainTaskBadge {{
        background-color: {teal_bg}; color: {p.primary};
        border: 1px solid {teal_bd}; border-radius: 5px;
        padding: 2px 8px; font-size: 10px; font-weight: 600;
    }}
    #TrainInfoBanner {{
        background-color: {sel_bg}; border: 1px solid {teal_bd};
        border-radius: 8px; padding: 10px 14px; color: {p.text_muted}; font-size: 12px;
    }}
    #TrainNoticeDashed {{
        background-color: {_rgba(p.background, 0.50)}; border: 1px dashed {p.border};
        border-radius: 8px; padding: 10px 14px;
    }}
    """


def _train_chips_qss(p: ColorPalette) -> str:
    sel_bg = _rgba(p.primary, 0.12)
    return f"""
    #TrainFeatureChip {{
        background-color: {_rgba(p.background, 0.72)}; color: {p.text};
        border: 1px solid {p.border_subtle}; border-radius: 8px;
        padding: 8px 12px; font-size: 12px; font-weight: 500; text-align: left;
    }}
    #TrainFeatureChip:hover {{ border-color: {p.primary}; }}
    #TrainFeatureChip[locked="true"] {{ color: {p.text_disabled}; }}
    #TrainAlgoPill {{
        background-color: {_rgba(p.background, 0.72)}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 8px;
        padding: 7px 14px; font-size: 12px; font-weight: 600; min-width: 0px;
        min-height: 18px;
    }}
    #TrainAlgoPill:hover {{ border-color: {p.primary}; }}
    #TrainAlgoPill[selected="true"] {{
        background-color: {sel_bg}; color: {p.primary}; border: 1px solid {p.primary};
    }}
    #TrainScrollArea QScrollBar:vertical {{
        background: transparent; width: 6px; margin: 2px 0px;
    }}
    #TrainScrollArea QScrollBar::handle:vertical {{
        background: {p.border}; border-radius: 3px; min-height: 24px;
    }}
    #TrainScrollArea QScrollBar::add-line:vertical, #TrainScrollArea QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    #TrainFooterSep {{ border-top: 1px solid {p.border_subtle}; background: transparent; }}
    """


def _train_slider_qss(p: ColorPalette) -> str:
    return f"""
    QSlider#TrainTestSlider::groove:horizontal {{
        background: {p.surface_raised}; border-radius: 3px; height: 6px;
    }}
    QSlider#TrainTestSlider::sub-page:horizontal {{
        background: {p.primary}; border-radius: 3px; height: 6px;
    }}
    QSlider#TrainTestSlider::handle:horizontal {{
        background: {p.on_primary}; border: 3px solid {p.primary};
        width: 12px; height: 12px; margin: -6px 0px; border-radius: 9px;
    }}
    QCheckBox#TrainQuickCheck {{ color: {p.text}; font-size: 12px; font-weight: 500; spacing: 8px; }}
    QCheckBox#TrainQuickCheck::indicator {{
        width: 16px; height: 16px; border-radius: 4px;
        border: 1px solid {p.border}; background-color: {p.background};
    }}
    QCheckBox#TrainQuickCheck::indicator:checked {{
        background-color: {p.primary}; border-color: {p.primary};
    }}
    """


def _train_table_qss(p: ColorPalette) -> str:
    return f"""
    QTableWidget#AutoMLTable {{
        background-color: {_rgba(p.background, 0.72)};
        border: 1px solid {p.border_subtle}; border-radius: 8px;
        gridline-color: transparent; alternate-background-color: transparent;
        selection-background-color: {_rgba(p.primary, 0.14)}; selection-color: {p.text};
    }}
    QTableWidget#AutoMLTable::item {{
        border-bottom: 1px solid {p.border_subtle}; padding: 4px 8px;
    }}
    QTableWidget#AutoMLTable::item:selected {{
        background-color: {_rgba(p.primary, 0.14)}; color: {p.text};
    }}
    QTableWidget#AutoMLTable QHeaderView, QTableWidget#AutoMLTable QHeaderView::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 3px 8px; font-size: 10px; font-weight: 600;
        letter-spacing: 0.7px; text-align: left;
    }}
    """


def _train_progress_qss(p: ColorPalette) -> str:
    warn_bg = _rgba(p.warning, 0.12)
    warn_bd = _rgba(p.warning, 0.45)
    ok_bg = _rgba(p.primary, 0.14)
    ok_bd = _rgba(p.primary, 0.48)
    return f"""
    #ProgressModalCard {{
        background-color: {p.surface}; border: 1px solid {p.border}; border-radius: 12px;
    }}
    #AutoMLStatusPill[status="running"] {{
        background-color: {warn_bg}; color: {p.warning};
        border: 1px solid {warn_bd}; border-radius: 11px;
        padding: 3px 10px; font-size: 11px; font-weight: 600;
    }}
    #AutoMLStatusPill[status="complete"] {{
        background-color: {ok_bg}; color: {p.primary};
        border: 1px solid {ok_bd}; border-radius: 6px;
        padding: 3px 10px; font-size: 11px; font-weight: 600;
    }}
    QProgressBar#ProgressBarSlim {{
        background-color: {p.surface_raised}; border: none; border-radius: 3px;
        min-height: 6px; max-height: 6px;
    }}
    QProgressBar#ProgressBarSlim::chunk {{ background-color: {p.primary}; border-radius: 3px; }}
    #ProgressActiveRow {{
        background-color: {warn_bg}; border: 1px solid {warn_bd}; border-radius: 8px;
    }}
    QListWidget#ProgressLogBox {{
        background-color: {_rgba(p.background, 0.78)}; border: 1px solid {p.border_subtle};
        border-radius: 8px; padding: 6px 8px;
        font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11px;
    }}
    """
