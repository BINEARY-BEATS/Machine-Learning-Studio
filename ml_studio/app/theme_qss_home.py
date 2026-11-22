"""Home Welcome and Pipeline screen QSS builders using theme tokens."""

from __future__ import annotations

from ml_studio.app.theme_tokens import ColorPalette


def _rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def build_home_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Home screen QSS sections formatted with palette tokens."""
    return "\n".join([
        _welcome_hero_qss(p, s, r),
        _welcome_steps_qss(p, s, r),
        _pipeline_header_qss(p, s, r),
        _pipeline_cards_qss(p, s, r),
        _pipeline_badges_qss(p, s, r),
        _telemetry_cards_qss(p, s, r),
    ])


def _welcome_hero_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    teal_border = _rgba(p.primary, 0.45)
    teal_fill = _rgba(p.primary, 0.08)
    return f"""
    QScrollArea#HomeScrollArea, #HomeStack, #HomeWelcomeRoot, #HomePipelineRoot {{
        background: transparent; border: none;
    }}
    #HomeEyebrow {{
        color: {p.primary}; font-size: 11px; font-weight: 700;
        letter-spacing: 1px; background: transparent;
    }}
    #HomeHeroTitle {{
        color: {p.text}; font-size: 32px; font-weight: 700;
        background: transparent;
    }}
    #HomeHeroSubtitle {{ color: {p.text_muted}; font-size: 14px; background: transparent; }}
    #HomePrivacyText {{ color: {p.text_muted}; font-size: 11px; background: transparent; }}
    #HomeSectionEyebrow {{
        color: {p.text_muted}; font-size: 11px; font-weight: 600;
        letter-spacing: 1px; background: transparent;
    }}
    #HomeSampleCard {{
        background-color: {teal_fill}; border: 1px solid {teal_border};
        border-radius: 10px;
    }}
    #HomeActionCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #HomeActionTitle {{ color: {p.text}; font-size: 15px; font-weight: 600; background: transparent; }}
    #HomeActionDesc {{ color: {p.text_muted}; font-size: 12px; background: transparent; }}
    #HomeActionGhostBtn {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: {r['lg']}px;
        padding: 7px 14px; font-size: 12px; font-weight: 600; min-height: 18px;
    }}
    #HomeActionGhostBtn:hover {{
        border-color: {p.primary}; background-color: {_rgba(p.primary, 0.08)};
    }}
    """


def _welcome_steps_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    card_bg = _rgba(p.surface, 0.72)
    return f"""
    #WelcomeStepCard {{
        background-color: {card_bg}; border: 1px dashed {p.border};
        border-radius: 10px;
    }}
    #WelcomeStepCard:hover {{ border-color: {p.primary}; }}
    #WelcomeStepNum {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 11px;
        font-family: Consolas, 'Cascadia Mono', monospace;
        font-size: 11px; font-weight: 600;
    }}
    #WelcomeStepTitle {{ color: {p.text}; font-size: 14px; font-weight: 600; background: transparent; }}
    #WelcomeStepDesc {{ color: {p.text_muted}; font-size: 12px; background: transparent; }}
    #SupportedTasksBar {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #HomeTaskPill {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border_subtle}; border-radius: {r['md']}px;
        padding: 2px 7px; font-size: 11px; font-weight: 500;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    """


def _pipeline_header_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    return f"""
    #HomePipelineTitle {{
        color: {p.text}; font-size: 26px; font-weight: 700;
        background: transparent;
    }}
    #HomeMetaText {{ color: {p.text_muted}; font-size: 13px; background: transparent; }}
    #HomeTargetBadge {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: {r['md']}px;
        padding: 2px 8px; font-size: 12px; font-weight: 600;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #PipelineCanvas {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 12px;
    }}
    #SuggestedNextPill {{
        background-color: {p.primary}; color: {p.on_primary};
        border-radius: 9px; padding: 2px 10px;
        font-size: 11px; font-weight: 700;
    }}
    """


def _pipeline_cards_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    prepare_bg = _rgba(p.primary, 0.05)
    stage_bg = _rgba(p.background, 0.78)
    return f"""
    #PipelineStageCard {{
        background-color: {stage_bg}; border: 1px solid {p.border};
        border-radius: 10px;
    }}
    #PipelineStageCard:hover {{ border-color: {p.primary}; }}
    #PipelinePrepareCard {{
        background-color: {prepare_bg}; border: 1.5px dashed {p.primary};
        border-radius: 10px;
    }}
    #PipelinePrepareCard[configured="true"] {{
        background-color: {stage_bg}; border: 1px solid {p.border};
    }}
    #StageTitle {{ color: {p.text}; font-size: 14px; font-weight: 700; background: transparent; }}
    #StageStatLine {{ color: {p.text_muted}; font-size: 12px; background: transparent; }}
    #StageSubtleDesc {{ color: {p.text_muted}; font-size: 12px; background: transparent; }}
    """


def _pipeline_badges_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    ready_bg = _rgba(p.primary, 0.14)
    ready_border = _rgba(p.primary, 0.45)
    return f"""
    #StageOptionalPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 9px;
        padding: 1px 8px; font-size: 10px; font-weight: 500;
    }}
    #StageStatusPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 9px;
        padding: 1px 8px; font-size: 10px; font-weight: 600;
    }}
    #StageStatusPill[ready="true"] {{
        background-color: {ready_bg}; color: {p.primary};
        border-color: {ready_border};
    }}
    #MiniRunCard {{
        background-color: {p.surface_raised}; border: 1px solid {p.border_subtle};
        border-radius: 6px;
    }}
    #MiniRunTask {{ color: {p.text_muted}; font-size: 10px; background: transparent; }}
    #MiniRunModel {{ color: {p.text}; font-size: 12px; font-weight: 600; background: transparent; }}
    QLabel#StageFooterLink, QPushButton#StageFooterLink {{
        background: transparent; border: none; color: {p.text_muted};
        font-size: 11px; padding: 0 1px; font-weight: 500;
    }}
    QLabel#StageFooterLink:hover, QPushButton#StageFooterLink:hover {{ color: {p.primary}; }}
    #HomeModeChip, QPushButton#HomeModeChip {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: {r['md']}px;
        padding: 3px 8px; min-width: 0px; font-size: 11px; font-weight: 500;
    }}
    QPushButton#HomeModeChip:hover {{ border-color: {p.primary}; color: {p.primary}; }}
    """


def _telemetry_cards_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    box_bg = _rgba(p.background, 0.72)
    return f"""
    #HomeTelemetryCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #HomeTimelineTitle {{ color: {p.text}; font-size: 12px; font-weight: 600; background: transparent; }}
    #HomeTimelineMeta {{
        color: {p.text_muted}; font-size: 11px; background: transparent;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #HomeMetricBox {{
        background-color: {box_bg}; border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    #HomeMetricKey {{
        color: {p.text_muted}; font-size: 11px; background: transparent;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #HomeMetricValPrimary {{
        color: {p.primary}; font-size: 16px; font-weight: 700;
        font-family: Consolas, 'Cascadia Mono', monospace; background: transparent;
    }}
    #HomeMetricVal {{
        color: {p.text}; font-size: 16px; font-weight: 700;
        font-family: Consolas, 'Cascadia Mono', monospace; background: transparent;
    }}
    """
