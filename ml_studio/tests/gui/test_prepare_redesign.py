"""Tests for redesigned PreparePage widgets, role dropdowns, warnings, and modals."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import create_container
from ml_studio.app.theme import ThemeMode
from ml_studio.core.dataset import Dataset
from ml_studio.core.pipeline import Pipeline
from ml_studio.gui.dialogs.step_config import StepConfigDialog
from ml_studio.gui.dialogs.transform_picker import TransformPickerDialog
from ml_studio.gui.dialogs.transform_picker_meta import ROLE_CATEGORY, ROLE_NAME, ROLE_SHOW_HEADER
from ml_studio.gui.pages.prepare_page import PreparePage
from ml_studio.gui.widgets.schema_editor import _DESC_ROLE
from ml_studio.transforms.registry import get as get_transform


@pytest.fixture()
def prepare_page(qtbot):
    page = PreparePage(create_container(AppConfig()))
    qtbot.addWidget(page)
    return page


def _make_numeric_dataset() -> Dataset:
    df = pd.DataFrame({"feat_a": [1.0, 2.0, 3.0], "feat_b": [4.0, 5.0, 6.0], "target": [10.0, 20.0, 30.0]})
    return Dataset(name="num_ds", _dataframe=df, target_column="target")


def test_schema_role_pills_and_target_highlight(prepare_page):
    ds = _make_numeric_dataset()
    prepare_page.set_dataset(ds, {"feat_a": "feature", "feat_b": "feature", "target": "target"})
    assert prepare_page._feature_pill.text() == "2 features"
    assert prepare_page._target_pill.text() == "1 target"

    combo_feat = prepare_page.schema_editor._table.cellWidget(0, 3)
    combo_tgt = prepare_page.schema_editor._table.cellWidget(2, 3)
    assert combo_feat.property("isTarget") == "false"
    assert combo_tgt.property("isTarget") == "true"
    assert combo_feat.itemData(0, _DESC_ROLE) == "Used as a model input"


def test_prepare_warning_banner_for_encoding_on_numeric(prepare_page):
    ds = _make_numeric_dataset()
    prepare_page.set_dataset(ds, {"feat_a": "feature", "feat_b": "feature", "target": "target"})
    step = get_transform("LeaveOneOut")(columns=None, noise_level=0.0)
    step.enabled = True
    prepare_page.pipeline.add(step)
    prepare_page._refresh_ui()

    assert not prepare_page._warn_banner.isHidden()
    assert "categorical" in prepare_page._warn_banner.text().lower()
    assert prepare_page._status.text() == "1 step"

    prepare_page._toggle_step(0, False)
    assert prepare_page._warn_banner.isHidden()


def test_prepare_empty_recipe_card_triggers_apply_recipe(prepare_page):
    ds = _make_numeric_dataset()
    prepare_page.set_dataset(ds, {"feat_a": "feature", "feat_b": "feature", "target": "target"})
    mock_pipe = Pipeline()
    with patch("ml_studio.gui.pages.prepare_page.apply_recipe", return_value=mock_pipe) as mock_apply:
        prepare_page._empty.recipe_clicked.emit("numeric_only")
    mock_apply.assert_called_once()
    assert mock_apply.call_args[0][0] == "numeric_only"


def test_transform_picker_category_pills_and_dynamic_button(qtbot):
    dlg = TransformPickerDialog()
    qtbot.addWidget(dlg)
    dlg._set_category("encoding")

    visible = [dlg._list.item(i) for i in range(dlg._list.count()) if not dlg._list.item(i).isHidden()]
    assert visible
    assert all(it.data(ROLE_CATEGORY) == "encoding" for it in visible)
    assert visible[0].data(ROLE_SHOW_HEADER) is True
    assert dlg._add_btn.text() == f"Add {visible[0].data(ROLE_NAME)}"


def test_step_config_pill_multiselect_and_theme_roundtrip(qtbot, prepare_page):
    dlg = StepConfigDialog(
        "Target",
        {"columns": ["MedInc"], "cv": 5, "smoothing": 10.0, "min_samples_leaf": 1, "noise_level": 0.0},
        ["MedInc", "HouseAge", "AveRooms"],
    )
    qtbot.addWidget(dlg)
    assert dlg._fields["columns"].get_value() == ["MedInc"]
    assert dlg._fields["smoothing"].textFromValue(10.0) == "10.0"

    prepare_page.set_theme_mode(ThemeMode.LIGHT)
    prepare_page.set_theme_mode(ThemeMode.DARK)


def test_prepare_empty_subtitle_does_not_clip(qtbot, prepare_page):
    prepare_page.resize(980, 660)
    prepare_page.show()
    qtbot.wait(20)
    sub = prepare_page._empty._subtitle
    assert sub.width() >= 260
    assert sub.height() >= sub.heightForWidth(sub.width())
