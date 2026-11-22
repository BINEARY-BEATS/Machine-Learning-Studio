"""Tests for expanded/collapsed Sidebar rail, badges, status pill, and hover popover."""

from __future__ import annotations

from PyQt6.QtCore import Qt

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.shell.sidebar import Sidebar


def test_sidebar_dimensions_and_collapse(qtbot):
    sidebar = Sidebar()
    qtbot.addWidget(sidebar)

    assert sidebar.EXPANDED_WIDTH == 256
    assert sidebar.COLLAPSED_WIDTH == 72
    assert not sidebar._collapsed

    sidebar.set_active("home")
    assert sidebar._buttons["home"]._active is True
    assert sidebar._buttons["data"]._active is False

    sidebar.toggle_collapse()
    assert sidebar._collapsed
    assert sidebar._collapse_btn.text() == "»"
    assert not sidebar._project_card.parentWidget().isVisibleTo(sidebar)

    sidebar.toggle_collapse()
    assert not sidebar._collapsed
    assert sidebar._collapse_btn.text() == "«"


def test_sidebar_context_badges_and_hover_popover(qtbot):
    sidebar = Sidebar()
    qtbot.addWidget(sidebar)
    sidebar.resize(256, 760)
    sidebar.show()

    sidebar.update_context(
        project_name="Untitled Project",
        dataset_name="california_housing",
        row_count=20640,
        col_count=9,
        memory_mb=0.7,
        prepare_steps=0,
        runs_count=2,
        models_count=2,
        eval_sub="R² 0.576 · Good",
        latest_model="Linear Regression v1",
    )
    assert sidebar._project_name.text() == "Untitled Project"
    assert sidebar._dataset_pill.text() == "california_housing"
    assert sidebar._memory_lbl.text() == "Memory 0.7 MB"
    assert sidebar._buttons["data"]._badge_kind == "done"
    assert sidebar._buttons["prepare"]._badge_text == "0"
    assert sidebar._buttons["train"]._badge_text == "2"
    assert sidebar._buttons["evaluate"]._badge_kind == "done"
    assert sidebar._buttons["models"]._badge_text == "2"

    sidebar.toggle_collapse()
    sidebar._on_btn_hover("train", True)
    assert sidebar._popover.isVisible()
    assert sidebar._popover._title.text() == "Train"
    assert sidebar._popover._sub.text() == "2 experiments"
    sidebar._on_btn_hover("train", False)
    assert not sidebar._popover.isVisible()


def test_sidebar_run_states_navigation_and_theme(qtbot):
    sidebar = Sidebar()
    qtbot.addWidget(sidebar)

    nav_hits = []
    theme_hits = []
    sidebar.navigate.connect(nav_hits.append)
    sidebar.theme_toggle_requested.connect(lambda: theme_hits.append(True))

    qtbot.mouseClick(sidebar._buttons["settings"], Qt.MouseButton.LeftButton)
    qtbot.mouseClick(sidebar._theme_btn, Qt.MouseButton.LeftButton)
    assert nav_hits == ["settings"]
    assert theme_hits == [True]

    sidebar.set_run_state("training")
    assert sidebar._status_pill._primary.text() == "Training"
    assert sidebar._status_pill._secondary.text() == "Busy"
    sidebar.set_run_state("ready")
    assert sidebar._status_pill._primary.text() == "Ready"
    sidebar.set_theme_mode(ThemeMode.LIGHT)
    assert sidebar._mode == ThemeMode.LIGHT
