"""QSS rules for Prepare page, SchemaEditor, PipelineStep cards, and Prepare dialogs."""

from __future__ import annotations

from ml_studio.app.theme_tokens import ColorPalette


def _rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def build_prepare_qss(p: ColorPalette, s: dict[int, int], r: dict[str, int]) -> str:
    """Return Prepare page and transform modal QSS parameterized by theme tokens."""
    return "\n".join([
        _prepare_shell_qss(p),
        _prepare_flow_qss(p),
        _prepare_secondary_qss(p),
        _prepare_schema_qss(p),
        _prepare_role_combo_qss(p),
        _prepare_pipeline_qss(p),
        _prepare_step_chips_qss(p),
        _prepare_picker_qss(p),
        _prepare_config_qss(p),
    ])


def _prepare_shell_qss(p: ColorPalette) -> str:
    teal_bg = _rgba(p.primary, 0.14)
    teal_bd = _rgba(p.primary, 0.45)
    return f"""
    #PreparePanelCard {{
        background-color: {p.surface}; border: 1px solid {p.border_subtle};
        border-radius: 10px;
    }}
    #PrepareEyebrow {{
        color: {p.text_muted}; font-size: 10px; font-weight: 600;
        letter-spacing: 0.8px; background: transparent;
    }}
    #PrepareNeutralPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 6px;
        padding: 3px 9px; font-size: 11px; font-weight: 600;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #PrepareTealPill {{
        background-color: {teal_bg}; color: {p.primary};
        border: 1px solid {teal_bd}; border-radius: 6px;
        padding: 3px 9px; font-size: 11px; font-weight: 600;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #PrepareRecipeCard {{
        background-color: {_rgba(p.background, 0.72)}; border: 1px solid {p.border_subtle};
        border-radius: 8px;
    }}
    #PrepareRecipeCard:hover {{
        border-color: {p.primary}; background-color: {_rgba(p.primary, 0.08)};
    }}
    """


def _prepare_flow_qss(p: ColorPalette) -> str:
    teal_bg = _rgba(p.primary, 0.14)
    teal_bd = _rgba(p.primary, 0.45)
    return f"""
    #PrepareRecipeTitle {{
        color: {p.primary}; font-size: 12px; font-weight: 700;
        font-family: Consolas, 'Cascadia Mono', monospace; background: transparent;
    }}
    #PrepareFlowPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border_subtle}; border-radius: 6px;
        padding: 3px 9px; font-size: 11px; font-weight: 500;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #PrepareFlowPillActive {{
        background-color: {teal_bg}; color: {p.primary};
        border: 1px solid {teal_bd}; border-radius: 6px;
        padding: 3px 9px; font-size: 11px; font-weight: 600;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    QComboBox#PrepareRecipeCombo {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        padding: 5px 20px 5px 9px; font-size: 12px; font-weight: 600;
    }}
    QComboBox#PrepareRecipeCombo:hover {{ border-color: {p.primary}; }}
    QComboBox#PrepareRecipeCombo::drop-down {{
        subcontrol-origin: padding; subcontrol-position: top right;
        width: 20px; border: none; background: transparent;
    }}
    QComboBox#PrepareRecipeCombo::down-arrow {{ image: none; width: 0px; }}
    """


def _prepare_secondary_qss(p: ColorPalette) -> str:
    return f"""
    QPushButton#PrepareSecondaryBtn {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        padding: 5px 12px; font-size: 12px; font-weight: 600;
    }}
    QPushButton#PrepareSecondaryBtn:hover {{ border-color: {p.primary}; }}
    QPushButton#PrepareSecondaryBtn:disabled {{ color: {p.text_disabled}; }}
    QListWidget#TransformPickerList QScrollBar:vertical, QDialog#PrepareModal QScrollBar:vertical {{
        background: transparent; width: 6px; margin: 2px 0px;
    }}
    QListWidget#TransformPickerList QScrollBar::handle:vertical, QDialog#PrepareModal QScrollBar::handle:vertical {{
        background: {p.border}; border-radius: 3px; min-height: 24px;
    }}
    QListWidget#TransformPickerList QScrollBar::add-line:vertical,
    QListWidget#TransformPickerList QScrollBar::sub-line:vertical,
    QDialog#PrepareModal QScrollBar::add-line:vertical,
    QDialog#PrepareModal QScrollBar::sub-line:vertical {{ height: 0px; }}
    """


def _prepare_schema_qss(p: ColorPalette) -> str:
    return f"""
    QTableWidget#SchemaTable {{
        background-color: transparent; border: none;
        gridline-color: transparent;
    }}
    QTableWidget#SchemaTable::item {{
        border-bottom: 1px solid {p.border_subtle}; padding: 4px 8px;
    }}
    QTableWidget#SchemaTable QHeaderView, QTableWidget#SchemaTable QHeaderView::section {{
        background-color: transparent; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.border_subtle};
        padding: 2px 8px; font-size: 10px; font-weight: 600; letter-spacing: 0.7px;
        text-align: left;
    }}
    #SchemaKindPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 5px;
        padding: 2px 9px; font-size: 11px;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    """


def _prepare_role_combo_qss(p: ColorPalette) -> str:
    teal_bg = _rgba(p.primary, 0.14)
    teal_bd = _rgba(p.primary, 0.45)
    return f"""
    QComboBox#SchemaRoleCombo {{
        background-color: {p.surface_raised}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        margin: 5px 6px 5px 0px;
        padding: 3px 26px 3px 10px; font-size: 12px; font-weight: 500;
    }}
    QComboBox#SchemaRoleCombo:hover {{ border-color: {p.primary}; }}
    QComboBox#SchemaRoleCombo::drop-down {{
        subcontrol-origin: padding; subcontrol-position: top right;
        width: 24px; border: none; background: transparent;
    }}
    QComboBox#SchemaRoleCombo::down-arrow {{ image: none; width: 0px; }}
    QComboBox#SchemaRoleCombo[isTarget="true"] {{
        background-color: {teal_bg}; color: {p.primary};
        border: 1px solid {teal_bd}; font-weight: 600;
    }}
    QComboBox#SchemaRoleCombo QAbstractItemView {{
        background-color: {p.surface_raised}; border: 1px solid {p.border};
        border-radius: 10px; padding: 6px; outline: 0px;
    }}
    """


def _prepare_pipeline_qss(p: ColorPalette) -> str:
    warn_bg = _rgba(p.warning, 0.10)
    warn_bd = _rgba(p.warning, 0.40)
    return f"""
    QListWidget#PipelineStepsList {{
        background: transparent; border: none; outline: 0px;
    }}
    QListWidget#PipelineStepsList::item {{ background: transparent; border: none; padding: 0px; }}
    #PipelineStepCard {{
        background-color: {_rgba(p.background, 0.72)}; border: 1px solid {p.border};
        border-radius: 9px;
    }}
    #PipelineStepCard:hover {{ border-color: {p.primary}; }}
    #PipelineStepIconBtn {{
        background: transparent; border: none; color: {p.text_muted};
        font-size: 12px; font-weight: 600; min-width: 0px; padding: 3px 6px;
    }}
    #PipelineStepIconBtn:hover {{ color: {p.text}; }}
    #PipelineStepIconBtn:disabled {{ color: {p.text_disabled}; }}
    #PrepareWarnBanner {{
        background-color: {warn_bg}; color: {p.warning};
        border: 1px solid {warn_bd}; border-radius: 7px;
        padding: 8px 12px; font-size: 12px;
    }}
    #PrepareDashedAddBtn {{
        background: transparent; color: {p.primary};
        border: 1px dashed {p.border}; border-radius: 8px;
        padding: 10px 14px; font-size: 12px; font-weight: 600;
    }}
    #PrepareDashedAddBtn:hover {{
        border-color: {p.primary}; background-color: {_rgba(p.primary, 0.06)};
    }}
    """


def _prepare_step_chips_qss(p: ColorPalette) -> str:
    teal_bg = _rgba(p.primary, 0.14)
    teal_bd = _rgba(p.primary, 0.45)
    return f"""
    #StepCategoryChip {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 5px;
        padding: 1px 7px; font-size: 10px; font-weight: 600;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #StepParamChip {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border_subtle}; border-radius: 5px;
        padding: 2px 8px; font-size: 11px;
        font-family: Consolas, 'Cascadia Mono', monospace;
    }}
    #PrepareEmptyIcon {{
        background-color: {teal_bg}; border: 1px solid {teal_bd};
        border-radius: 12px;
    }}
    """


def _prepare_picker_qss(p: ColorPalette) -> str:
    teal_bg = _rgba(p.primary, 0.16)
    teal_bd = _rgba(p.primary, 0.55)
    return f"""
    QDialog#PrepareModal {{
        background-color: {p.surface}; border: 1px solid {p.border};
        border-radius: 12px;
    }}
    QLineEdit#PickerSearchInput {{
        background-color: {p.background}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 8px;
        padding: 8px 12px 8px 34px; font-size: 12px;
    }}
    QLineEdit#PickerSearchInput:focus {{ border-color: {p.primary}; }}
    #PickerCategoryPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 14px;
        padding: 5px 12px; font-size: 11px; font-weight: 600; min-width: 0px;
    }}
    #PickerCategoryPill:hover {{ border-color: {p.primary}; color: {p.text}; }}
    #PickerCategoryPill[active="true"] {{
        background-color: {teal_bg}; color: {p.primary}; border: 1px solid {teal_bd};
    }}
    QListWidget#TransformPickerList {{
        background: transparent; border: none; outline: 0px;
    }}
    """


def _prepare_config_qss(p: ColorPalette) -> str:
    teal_bg = _rgba(p.primary, 0.16)
    teal_bd = _rgba(p.primary, 0.55)
    return f"""
    #ColumnMultiPill {{
        background-color: {p.surface_raised}; color: {p.text_muted};
        border: 1px solid {p.border}; border-radius: 6px;
        padding: 4px 10px; font-size: 11px; font-weight: 500; min-width: 0px;
    }}
    #ColumnMultiPill:hover {{ border-color: {p.primary}; color: {p.text}; }}
    #ColumnMultiPill[selected="true"] {{
        background-color: {teal_bg}; color: {p.primary};
        border: 1px solid {teal_bd}; font-weight: 600;
    }}
    #ConfigRowFrame {{ border-bottom: 1px solid {p.border_subtle}; background: transparent; }}
    QSpinBox#StepParamSpin, QDoubleSpinBox#StepParamSpin {{
        background-color: {p.background}; color: {p.text};
        border: 1px solid {p.border}; border-radius: 7px;
        padding: 6px 28px 6px 10px; min-height: 20px;
        font-family: Consolas, 'Cascadia Mono', monospace; font-size: 12px;
    }}
    QSpinBox#StepParamSpin:focus, QDoubleSpinBox#StepParamSpin:focus {{ border-color: {p.primary}; }}
    QSpinBox#StepParamSpin::up-button, QDoubleSpinBox#StepParamSpin::up-button,
    QSpinBox#StepParamSpin::down-button, QDoubleSpinBox#StepParamSpin::down-button {{
        background: transparent; border: none; width: 22px;
    }}
    QSpinBox#StepParamSpin::up-arrow, QDoubleSpinBox#StepParamSpin::up-arrow,
    QSpinBox#StepParamSpin::down-arrow, QDoubleSpinBox#StepParamSpin::down-arrow {{
        image: none; width: 0px; height: 0px;
    }}
    """
