"""QSS rules for the redesigned Evaluate page, KPI cards, verdict banner, and tables."""

from __future__ import annotations

from ml_studio.app.theme_tokens import ColorPalette


def _rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    r, g, b = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def build_evaluate_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Evaluate page QSS parameterized by palette tokens."""
    return "\n".join([
        _eval_header_qss(p),
        _eval_verdict_qss(p),
        _eval_kpi_tabs_qss(p),
        _eval_tables_qss(p),
        _eval_empty_qss(p),
    ])


def _eval_header_qss(p: ColorPalette) -> str:
    return f"""
    QComboBox#EvalRunCombo {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        padding: 5px 28px 5px 12px; font-size: 12px; font-weight: 600;
        min-height: 22px;
    }}
    QComboBox#EvalRunCombo:hover {{ border-color: {p.primary}; }}
    QComboBox#EvalRunCombo::drop-down {{
        subcontrol-origin: padding; subcontrol-position: top right;
        width: 24px; border: none; background: transparent;
    }}
    QComboBox#EvalRunCombo::down-arrow {{ image: none; width: 0px; }}
    #EvalTaskBadge {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 6px;
        padding: 4px 10px; font-size: 11px; font-weight: 600;
    }}
    #EvalPanelCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #EvalEyebrow {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.8px; background: transparent;
    }}
    """


def _eval_verdict_qss(p: ColorPalette) -> str:
    warn_bg = _rgba(p.warning, 0.12)
    warn_bd = _rgba(p.warning, 0.45)
    ok_bg = _rgba(p.primary, 0.12)
    ok_bd = _rgba(p.primary, 0.45)
    bad_bg = _rgba(p.danger, 0.12)
    bad_bd = _rgba(p.danger, 0.45)
    return f"""
    #VerdictBanner {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #EvalVerdictPill {{
        border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 700;
    }}
    #EvalVerdictPill[level="good"] {{ background-color: {ok_bg}; color: {p.primary}; border: 1px solid {ok_bd}; }}
    #EvalVerdictPill[level="fair"], #EvalVerdictPill[level="weak"] {{
        background-color: {warn_bg}; color: {p.warning}; border: 1px solid {warn_bd};
    }}
    #EvalVerdictPill[level="unreliable"] {{ background-color: {bad_bg}; color: {p.danger}; border: 1px solid {bad_bd}; }}
    #EvalAiWarnBanner {{
        background-color: {_rgba(p.warning, 0.08)}; border: 1px solid {warn_bd};
        border-radius: 9px;
    }}
    #EvalAiOkBanner, #EvalInsightBanner {{
        background-color: {_rgba(p.primary, 0.08)}; border: 1px solid {ok_bd};
        border-radius: 9px;
    }}
    QPushButton#EvalAiDetailsBtn, QPushButton#EvalAiCloseBtn {{
        background: transparent; color: {p.text_muted}; border: none;
        padding: 3px 6px; font-size: 12px; font-weight: 500; min-width: 0px;
    }}
    QPushButton#EvalAiDetailsBtn:hover, QPushButton#EvalAiCloseBtn:hover {{ color: {p.text}; }}
    QPushButton#EvalAiRetryBtn {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 6px;
        padding: 4px 12px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#EvalAiRetryBtn:hover {{ border-color: {p.primary}; color: {p.primary}; }}
    """


def _eval_kpi_tabs_qss(p: ColorPalette) -> str:
    return f"""
    #EvalKpiCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #EvalKpiPrimaryCard {{
        background-color: {p.surface}; border: 1px solid {_rgba(p.primary, 0.55)};
        border-radius: 10px;
    }}
    QPushButton#EvalTabBtn {{
        background: transparent; color: {p.text_muted}; border: none;
        border-bottom: 2px solid transparent; border-radius: 0px;
        padding: 7px 6px 9px 6px; font-size: 12px; font-weight: 600; min-width: 0px;
    }}
    QPushButton#EvalTabBtn:hover {{ color: {p.text}; }}
    QPushButton#EvalTabBtn[active="true"] {{
        color: {p.primary}; border-bottom: 2px solid {p.primary};
    }}
    #EvalTabsHeaderSep {{ border-bottom: 1px solid {p.border_subtle}; background: transparent; }}
    """


def _eval_tables_qss(p: ColorPalette) -> str:
    return f"""
    QTableWidget#EvalHistoryTable, QTableWidget#EvalMetricsTable, QTableWidget#EvalPerClassTable {{
        background-color: transparent; border: none;
        gridline-color: transparent; alternate-background-color: transparent;
        selection-background-color: transparent; selection-color: {p.text};
    }}
    QTableWidget#EvalHistoryTable::item, QTableWidget#EvalHistoryTable::item:selected {{
        border: none; padding: 0px; background: transparent;
    }}
    QTableWidget#EvalMetricsTable::item, QTableWidget#EvalPerClassTable::item {{
        border-bottom: 1px solid {p.border_subtle}; padding: 0px 8px;
    }}
    QTableWidget#EvalHistoryTable QHeaderView, QTableWidget#EvalHistoryTable QHeaderView::section,
    QTableWidget#EvalPerClassTable QHeaderView, QTableWidget#EvalPerClassTable QHeaderView::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 3px 8px; font-size: 10px; font-weight: 600;
        letter-spacing: 0.7px; text-align: left;
    }}
    """


def _eval_empty_qss(p: ColorPalette) -> str:
    return f"""
    #EvalBacktestIconBox {{
        background-color: {_rgba(p.background, 0.70)};
        border: 1px dashed {p.border}; border-radius: 12px;
    }}
    #EvalScrollArea QScrollBar:vertical {{
        background: transparent; width: 6px; margin: 2px 0px;
    }}
    #EvalScrollArea QScrollBar::handle:vertical {{
        background: {p.border}; border-radius: 3px; min-height: 24px;
    }}
    #EvalScrollArea QScrollBar::add-line:vertical, #EvalScrollArea QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
