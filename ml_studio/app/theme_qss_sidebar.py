"""Sidebar QSS rules generated from design tokens."""

from __future__ import annotations

from ml_studio.app.theme_tokens import ColorPalette


def _rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def build_sidebar_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Sidebar header, cards, divider, footer, and popover QSS."""
    return "\n".join([
        _shell_and_header_qss(p, s, r),
        _status_and_project_qss(p, s, r),
        _footer_and_popover_qss(p, s, r),
    ])


def _shell_and_header_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    return f"""
    #Sidebar {{
        background-color: {p.surface};
        border-right: 1px solid {p.border_subtle};
    }}
    #SidebarLogoBadge {{
        background-color: {p.primary}; color: {p.on_primary};
        border-radius: 9px; font-size: 13px; font-weight: 800;
    }}
    #SidebarBrandTitle {{
        color: {p.text}; font-size: 14px; font-weight: 700;
        background: transparent;
    }}
    #SidebarBrandSub {{
        color: {p.text_muted}; font-size: 11px; background: transparent;
    }}
    #SidebarCollapseBtn {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 7px;
        font-size: 13px; font-weight: 600;
        min-width: 28px; max-width: 28px; min-height: 28px; max-height: 28px; padding: 0px;
    }}
    #SidebarCollapseBtn:hover {{
        color: {p.text}; border-color: {p.primary};
    }}
    """


def _status_and_project_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    box_bg = _rgba(p.background, 0.72)
    return f"""
    #SidebarStatusBar {{
        background-color: {box_bg}; border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    #SidebarStatusBar[collapsed="true"] {{
        background: transparent; border: none;
    }}
    #SidebarStatusText {{ color: {p.text}; font-size: 12px; font-weight: 600; background: transparent; }}
    #SidebarStatusSub {{ color: {p.text_muted}; font-size: 11px; background: transparent; }}
    #SidebarProjectCard {{
        background-color: {p.surface_raised}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #SidebarProjectCap {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.9px; background: transparent;
    }}
    #SidebarProjectName {{
        color: {p.text}; font-size: 13px; font-weight: 700; background: transparent;
    }}
    #SidebarDatasetPill {{
        background-color: {box_bg}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 5px;
        padding: 2px 8px; font-size: 11px;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #NavSection {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.9px; padding: 8px 6px 4px 6px; background: transparent;
    }}
    """


def _footer_and_popover_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    return f"""
    #SidebarDivider {{
        background-color: {p.border_subtle}; border: none; max-height: 1px; min-height: 1px;
    }}
    #SidebarMemoryLabel {{
        color: {p.text_muted}; font-size: 11px; background: transparent;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #SidebarThemeBtn {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 7px;
        min-width: 28px; max-width: 28px; min-height: 28px; max-height: 28px; padding: 0px;
    }}
    #SidebarThemeBtn:hover {{
        border-color: {p.primary}; background-color: {_rgba(p.primary, 0.10)};
    }}
    #SidebarHoverPopover {{
        background-color: {p.surface_raised}; border: 1px solid {p.border};
        border-radius: 8px;
    }}
    #SidebarHoverTitle {{ color: {p.text}; font-size: 12px; font-weight: 700; background: transparent; }}
    #SidebarHoverSub {{ color: {p.text_muted}; font-size: 11px; background: transparent; }}
    """
