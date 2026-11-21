"""A2 — GUI tests for Export as API, QProcess local server lifecycle, QR payload, and button states."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.core.training.task import TaskType
from ml_studio.gui.pages.models_page import ModelsPage
from ml_studio.gui.pages.models_serve import (
    build_qr_payload,
    render_qr_pixmap,
    start_local_server,
    stop_local_server,
)


@pytest.fixture
def container():
    return AppContainer(AppConfig())


def _mock_model(name: str = "PriceModel"):
    m = MagicMock()
    m.name = name
    m.model_id = "m-1"
    m.version = 1
    m.task = TaskType.REGRESSION
    m.metrics = {"r2": 0.91}
    m.dataset_id = "ds"
    m.training_timestamp = datetime(2025, 1, 1, tzinfo=timezone.utc)
    m.tags = []
    m.hyperparameters = {}
    m.artifact_dir = "/tmp/m-1"
    return m


def test_qr_payload_and_pixmap_rendering(qtbot):
    payload = build_qr_payload("http://192.168.1.15:8123", "secret-key-123", "LeadScorer")
    parsed = json.loads(payload)
    assert parsed == {
        "url": "http://192.168.1.15:8123",
        "key": "secret-key-123",
        "name": "LeadScorer",
    }
    pm = render_qr_pixmap(payload, size=140)
    assert not pm.isNull()
    assert pm.width() == 140 and pm.height() == 140


def test_models_page_serve_button_states_and_lan_warning(qtbot, container):
    page = ModelsPage(container)
    qtbot.addWidget(page)
    page.show()

    # No model selected initially -> Export as API, Serve locally, and Stop all disabled
    assert not page._btn_export_api.isEnabled()
    assert not page._btn_serve_local.isEnabled()
    assert not page._btn_stop_server.isEnabled()
    assert page._serve_status_chip.text() == "Stopped"
    assert not page._serve_lan_check.isChecked()
    assert page._serve_lan_warning.isHidden()

    # Checking "Allow my phone on this network (0.0.0.0)" reveals the Wi-Fi security warning
    page._serve_lan_check.setChecked(True)
    assert not page._serve_lan_warning.isHidden()
    assert "Anyone on your Wi-Fi with the key can call this model." in page._serve_lan_warning.text()
    page._serve_lan_check.setChecked(False)
    assert page._serve_lan_warning.isHidden()

    # Selecting a model enables Export as API and Serve locally (Stop remains disabled)
    registry = MagicMock()
    registry.list_models.return_value = [_mock_model()]
    page.refresh(registry)
    assert page._btn_export_api.isEnabled()
    assert page._btn_serve_local.isEnabled()
    assert not page._btn_stop_server.isEnabled()


def test_qprocess_start_stop_lifecycle_with_dummy_script(qtbot, container, tmp_path: Path):
    page = ModelsPage(container)
    qtbot.addWidget(page)
    registry = MagicMock()
    registry.list_models.return_value = [_mock_model("DummyServed")]
    page.refresh(registry)

    dummy_script = tmp_path / "dummy_server.py"
    dummy_script.write_text(
        "import sys, time\nprint('DUMMY_READY', flush=True)\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    page._serve_key_edit.setText("dummy-key-abc")
    started = start_local_server(
        page,
        custom_cmd=[str(dummy_script)],
        export_dir=tmp_path,
    )
    assert started
    assert page._serve_status_chip.text() == "Running"
    assert page._btn_stop_server.isEnabled()
    assert not page._btn_serve_local.isEnabled()
    assert page._serve_url_edit.text().startswith("http://127.0.0.1:")
    qr_data = json.loads(page._last_qr_payload)
    assert qr_data["key"] == "dummy-key-abc"
    assert qr_data["name"] == "DummyServed"

    stop_local_server(page)
    assert page._serve_status_chip.text() == "Stopped"
    assert not page._btn_stop_server.isEnabled()
    assert page._btn_serve_local.isEnabled()
