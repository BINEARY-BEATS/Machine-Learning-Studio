"""QSS styles for the Data page tabs, headers, KPI cards, plots, and quality cards."""

from __future__ import annotations

from ml_studio.app.theme_tokens import ColorPalette


def _rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def build_data_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Data page QSS rules parameterized by theme tokens."""
    return "\n".join([
        _header_and_tabs_qss(p, s, r),
        _table_and_kpi_qss(p, s, r),
        _combo_and_pills_qss(p),
        _plots_qss(p),
        _quality_qss(p),
    ])


def _header_and_tabs_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    return f"""
    #DataPageTitle {{
        color: {p.text}; font-size: 28px; font-weight: 700; background: transparent;
    }}
    #DataDatasetPill {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 5px;
        padding: 2px 8px; font-size: 11px; font-weight: 600;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #DataMetaText {{ color: {p.text_muted}; font-size: 12px; background: transparent; }}
    #DataGhostBtn {{
        background-color: {p.surface}; color: {p.text};
        border: 1px solid {p.border}; border-radius: {r['lg']}px;
        padding: 7px 14px; font-size: 12px; font-weight: 600;
    }}
    #DataGhostBtn:hover {{
        border-color: {p.primary}; background-color: {p.surface_raised};
    }}
    #DataTabBar {{ border-bottom: 1px solid {p.border_subtle}; background: transparent; }}
    #DataTabBtn {{
        background: transparent; border: none;
        border-bottom: 2px solid transparent; border-radius: 0px;
        padding: 8px 2px 10px 2px; min-width: 0px;
        color: {p.text_muted}; font-size: 13px; font-weight: 500;
    }}
    #DataTabBtn:hover {{ color: {p.text}; }}
    #DataTabBtn[active="true"] {{
        color: {p.text}; font-weight: 600; border-bottom: 2px solid {p.primary};
    }}
    #DataTabCountBadge {{
        background-color: {_rgba(p.warning, 0.22)}; color: {p.warning};
        border: 1px solid {_rgba(p.warning, 0.45)}; border-radius: 8px;
        padding: 0px 6px; font-size: 10px; font-weight: 700;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    """


def _table_and_kpi_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    card_bg = _rgba(p.surface, 0.92)
    return f"""
    QLineEdit#SearchBar[rectSearch="true"] {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 8px; padding: 7px 12px; padding-left: 30px;
    }}
    QLineEdit#SearchBar[rectSearch="true"]:focus {{ border-color: {p.primary}; }}
    #DataTableCard {{
        background-color: {card_bg}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #DataTableFooter {{ border-top: 1px solid {p.border_subtle}; background: transparent; }}
    QTableView#DataGridView, QTableWidget#ProfileTable {{
        background-color: transparent; border: none; gridline-color: {p.border_subtle};
        alternate-background-color: {_rgba(p.surface_raised, 0.45)};
        selection-background-color: {_rgba(p.primary, 0.14)};
        selection-color: {p.text};
    }}
    QTableView#DataGridView QHeaderView, QTableView#DataGridView QHeaderView::section,
    QTableView#DataGridView QTableCornerButton::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 0 6px;
        font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11px;
    }}
    QTableWidget#ProfileTable QHeaderView {{ background-color: transparent; border: none; }}
    QTableWidget#ProfileTable QHeaderView::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 8px 10px; font-size: 11px; font-weight: 500;
    }}
    """ + _kpi_cards_qss(p)


def _kpi_cards_qss(p: ColorPalette) -> str:
    teal_chip_bg = _rgba(p.primary, 0.14)
    teal_chip_bd = _rgba(p.primary, 0.40)
    return f"""
    #DataKpiCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #DataKpiEyebrow {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.9px; background: transparent;
    }}
    #DataKpiNumber {{ color: {p.text}; font-size: 22px; font-weight: 700; background: transparent; }}
    #DataKpiPrimary {{ color: {p.primary}; font-size: 22px; font-weight: 700; background: transparent; }}
    #DataKpiHeadline {{ color: {p.text}; font-size: 14px; font-weight: 600; background: transparent; }}
    #DataTypeChip {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 5px;
        padding: 1px 7px; font-size: 11px;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #DataTargetBadge {{
        background-color: {teal_chip_bg}; color: {p.primary};
        border: 1px solid {teal_chip_bd}; border-radius: 5px;
        padding: 1px 7px; font-size: 10px; font-weight: 700;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    """


def _combo_and_pills_qss(p: ColorPalette) -> str:
    act_bg = _rgba(p.primary, 0.16)
    act_bd = _rgba(p.primary, 0.50)
    return f"""
    QComboBox {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        padding: 5px 26px 5px 10px; min-height: 18px;
    }}
    QComboBox:hover, QComboBox:focus {{ border-color: {p.primary}; }}
    QComboBox::drop-down {{
        subcontrol-origin: padding; subcontrol-position: top right;
        width: 24px; border: none; background: transparent;
    }}
    #PlotMiniPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border_subtle}; border-radius: 6px;
        padding: 2px 8px; font-size: 11px; font-weight: 600; min-width: 0px;
    }}
    #PlotMiniPill:hover {{ border-color: {p.primary}; color: {p.text}; }}
    #PlotMiniPill[active="true"] {{
        background-color: {act_bg}; color: {p.primary}; border-color: {act_bd};
    }}
    """


def _plots_qss(p: ColorPalette) -> str:
    return f"""
    #DataPanelCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #DataPanelTitle {{ color: {p.text}; font-size: 15px; font-weight: 700; background: transparent; }}
    #DataStatChip {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 6px;
        padding: 4px 10px; font-size: 11px;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #DataLinkBtn {{
        background: transparent; border: none; color: {p.primary};
        font-size: 12px; font-weight: 600; min-width: 0px; padding: 0px;
    }}
    #DataLinkBtn:hover {{ color: {p.primary_hover}; }}
    #DataColCheckChip {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border_subtle}; border-radius: 6px;
        padding: 0px; font-size: 11px;
    }}
    #DataColCheckChip:hover {{ border-color: {p.primary}; }}
    """


def _quality_qss(p: ColorPalette) -> str:
    warn_bg = _rgba(p.warning, 0.16)
    warn_bd = _rgba(p.warning, 0.42)
    err_bg = _rgba(p.danger, 0.16)
    err_bd = _rgba(p.danger, 0.42)
    active_bg = _rgba(p.primary, 0.14)
    active_bd = _rgba(p.primary, 0.50)
    return f"""
    #QualityFilterPill {{
        background-color: {p.surface}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 14px;
        padding: 4px 12px; font-size: 11px; font-weight: 600; min-width: 0px;
    }}
    #QualityFilterPill:hover {{ border-color: {p.primary}; color: {p.text}; }}
    #QualityFilterPill[active="true"] {{
        background-color: {active_bg}; color: {p.primary}; border-color: {active_bd};
    }}
    #QualityWarnPill {{
        background-color: {warn_bg}; color: {p.warning};
        border: 1px solid {warn_bd}; border-radius: 5px;
        padding: 2px 7px; font-size: 10px; font-weight: 700;
    }}
    #QualityErrPill {{
        background-color: {err_bg}; color: {p.danger};
        border: 1px solid {err_bd}; border-radius: 5px;
        padding: 2px 7px; font-size: 10px; font-weight: 700;
    }}
    #QualityIssueRow {{ border-top: 1px solid {p.border_subtle}; background: transparent; }}
    """
