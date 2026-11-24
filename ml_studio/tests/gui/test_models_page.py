import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.core.training.task import TaskType
from ml_studio.gui.pages.models_page import ModelsPage


@pytest.fixture
def container():
    return AppContainer(AppConfig())


def _make_model(name="MyModel"):
    model = MagicMock()
    model.name = name
    model.model_id = "test-model"
    model.version = 1
    model.task = TaskType.CLASSIFICATION
    model.metrics = {"f1": 0.9}
    model.dataset_id = "ds1"
    model.training_timestamp = datetime(2023, 1, 1, tzinfo=timezone.utc)
    model.tags = []
    model.hyperparameters = {}
    model.to_dict.return_value = {"name": name}
    model.artifact_dir = "/tmp/model"
    return model


def test_models_page_init(container, qtbot):
    page = ModelsPage(container)
    qtbot.addWidget(page)
    assert page._table is not None
    assert page._table.selectionBehavior() == page._table.SelectionBehavior.SelectRows


def test_models_page_refresh_list(container, qtbot):
    page = ModelsPage(container)
    qtbot.addWidget(page)
    registry = MagicMock()
    registry.list_models.return_value = [_make_model()]
    page.refresh(registry)
    assert page._table.rowCount() == 1
    # First row auto-selected
    assert page._selected_model is not None
    assert page._detail_title.text() == "MyModel"
    assert not page._selection_badge.isHidden()


def test_models_page_on_selection_changed(container, qtbot):
    page = ModelsPage(container)
    qtbot.addWidget(page)
    registry = MagicMock()
    registry.list_models.return_value = [_make_model("Alpha"), _make_model("Beta")]
    page.refresh(registry)

    page._table.selectRow(1)
    assert page._detail_title.text() == "Beta"
    assert "Selected" in page._selection_badge.text()
    assert page._btn_view.isEnabled()


def test_models_page_table_not_crushed_and_actions_grid(container, qtbot):
    from PyQt6.QtCore import QSize
    from PyQt6.QtWidgets import QGridLayout

    page = ModelsPage(container)
    qtbot.addWidget(page)
    page.resize(QSize(1020, 640))
    registry = MagicMock()
    registry.list_models.return_value = [_make_model("Linear Regression")]
    page.refresh(registry)
    page.show()
    qtbot.wait(20)

    assert isinstance(page._detail_actions, QGridLayout)
    assert page._table.width() >= 600
    assert page._serve_qr_label.height() >= 100
    assert page._btn_report.width() >= 120


def test_models_page_empty_state_and_go_train_cta(container, qtbot):
    from ml_studio.gui.pages.models_widgets import ModelsEmptyView

    page = ModelsPage(container)
    qtbot.addWidget(page)
    reg = MagicMock()
    reg.list_models.return_value = []
    page.refresh(reg)
    assert isinstance(page._empty, ModelsEmptyView)
    assert not page._empty.isHidden()
    assert page._content_splitter.isHidden()
    assert "No models registered yet" in page._subtitle.text()

    navigated = []
    page._navigate = lambda target: navigated.append(target)  # type: ignore[attr-defined]
    win = MagicMock()
    win._navigate = lambda target: navigated.append(target)
    page.window = lambda: win  # type: ignore[method-assign]
    page._goto_train()
    assert navigated == ["train"]


def test_models_page_metadata_chips_and_key_visibility_toggle(container, qtbot):
    from PyQt6.QtWidgets import QLineEdit
    from ml_studio.gui.pages.models_widgets import ToggleSwitchCheckBox

    page = ModelsPage(container)
    qtbot.addWidget(page)
    reg = MagicMock()
    m = _make_model("Linear Regression")
    m.hyperparameters = {"dataset_name": "california_housing"}
    reg.list_models.return_value = [m]
    page.refresh(reg)

    assert "1 registered model" in page._subtitle.text()
    assert page._meta_values["task"].text() == "CLASSIFICATION"
    assert page._meta_values["version"].text() == "v1"
    assert page._meta_values["dataset"].text() == "california_housing"
    assert not page._btn_compare.isEnabled()
    assert isinstance(page._serve_lan_check, ToggleSwitchCheckBox)
    assert page._serve_key_edit.echoMode() == QLineEdit.EchoMode.Password

    page._btn_toggle_key.click()
    assert page._serve_key_edit.echoMode() == QLineEdit.EchoMode.Normal
    assert page._btn_toggle_key.text() == "Hide"
    page._btn_toggle_key.click()
    assert page._serve_key_edit.echoMode() == QLineEdit.EchoMode.Password
    assert page._btn_toggle_key.text() == "Show"
