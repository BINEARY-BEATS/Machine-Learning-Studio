"""Local API server panel, QProcess lifecycle, and QR code generator for ModelsPage (A2)."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ml_studio.core.serving.export_api import export_service
from ml_studio.gui.widgets.card import Card
from ml_studio.gui.widgets.tag_chip import TagChip


def fastapi_available() -> bool:
    return (
        importlib.util.find_spec("fastapi") is not None
        and importlib.util.find_spec("uvicorn") is not None
    )


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = str(s.getsockname()[0])
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return "127.0.0.1"


def build_qr_payload(url: str, key: str, name: str) -> str:
    """Return compact JSON string {"url","key","name"} for mobile companion app QR scanning."""
    return json.dumps({"url": str(url), "key": str(key), "name": str(name)}, separators=(",", ":"))


def render_qr_pixmap(payload: str, size: int = 160) -> QPixmap:
    """Render a QR code string into a QPixmap using ``qrcode`` matrix (no Pillow dependency)."""
    try:
        import qrcode
    except ImportError:
        pm = QPixmap(size, size)
        pm.fill(QColor(240, 240, 240))
        return pm
    qr = qrcode.QRCode(border=2, box_size=1)
    qr.add_data(payload)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    n = max(len(matrix), 1)
    img = QImage(n, n, QImage.Format.Format_RGB32)
    black = QColor(15, 23, 42).rgb()
    white = QColor(255, 255, 255).rgb()
    for y, row in enumerate(matrix):
        for x, cell in enumerate(row):
            img.setPixel(x, y, black if cell else white)
    return QPixmap.fromImage(img).scaled(
        size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
    )


def build_serve_card(page) -> Card:
    card = Card("Local API & mobile QR")
    card.setObjectName("ModelsSubCard")
    card.add_layout(_build_top_row(page))
    page._serve_lan_check = QCheckBox("Allow my phone on this network (0.0.0.0)")
    page._serve_lan_check.toggled.connect(lambda checked: _on_lan_toggled(page, checked))
    card.add_widget(page._serve_lan_check)
    page._serve_lan_warning = QLabel("Anyone on your Wi-Fi with the key can call this model.")
    page._serve_lan_warning.setObjectName("WarningText")
    page._serve_lan_warning.setWordWrap(True)
    page._serve_lan_warning.hide()
    card.add_widget(page._serve_lan_warning)
    page._serve_fw_hint = QLabel(
        "Windows Firewall hint: allow inbound TCP on the shown port for Private networks "
        "if your phone cannot connect."
    )
    page._serve_fw_hint.setObjectName("TextMuted")
    page._serve_fw_hint.setWordWrap(True)
    page._serve_fw_hint.setMinimumHeight(32)
    card.add_widget(page._serve_fw_hint)
    card.add_layout(_build_url_key_rows(page))
    card.add_layout(_build_qr_and_logs(page))
    return card


def _build_top_row(page) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)
    page._serve_status_chip = TagChip("Stopped", "default")
    row.addWidget(page._serve_status_chip)
    row.addStretch()
    page._btn_export_api = QPushButton("Export as API…")
    page._btn_export_api.setObjectName("ModelsCompactBtn")
    page._btn_export_api.setEnabled(False)
    page._btn_export_api.clicked.connect(lambda: export_as_api_dialog(page))
    page._btn_serve_local = QPushButton("Serve locally")
    page._btn_serve_local.setObjectName("ModelsPrimaryBtn")
    page._btn_serve_local.setEnabled(False)
    page._btn_serve_local.clicked.connect(lambda: start_local_server(page))
    page._btn_stop_server = QPushButton("Stop")
    page._btn_stop_server.setObjectName("ModelsCompactBtn")
    page._btn_stop_server.setEnabled(False)
    page._btn_stop_server.clicked.connect(lambda: stop_local_server(page))
    row.addWidget(page._btn_export_api)
    row.addWidget(page._btn_serve_local)
    row.addWidget(page._btn_stop_server)
    return row


def _build_url_key_rows(page) -> QVBoxLayout:
    col = QVBoxLayout()
    col.setSpacing(6)
    url_row = QHBoxLayout()
    url_row.setSpacing(6)
    page._serve_url_edit = QLineEdit()
    page._serve_url_edit.setReadOnly(True)
    page._serve_url_edit.setPlaceholderText("URL (http://<LAN-IP>:<port>)")
    btn_copy_url = QPushButton("Copy URL")
    btn_copy_url.setObjectName("ModelsCompactBtn")
    btn_copy_url.clicked.connect(lambda: _copy_text(page._serve_url_edit.text()))
    url_row.addWidget(page._serve_url_edit, 1)
    url_row.addWidget(btn_copy_url)
    col.addLayout(url_row)

    key_row = QHBoxLayout()
    key_row.setSpacing(6)
    page._serve_key_edit = QLineEdit()
    page._serve_key_edit.setReadOnly(True)
    page._serve_key_edit.setPlaceholderText("API Key (X-API-Key)")
    btn_copy_key = QPushButton("Copy Key")
    btn_copy_key.setObjectName("ModelsCompactBtn")
    btn_copy_key.clicked.connect(lambda: _copy_text(page._serve_key_edit.text()))
    key_row.addWidget(page._serve_key_edit, 1)
    key_row.addWidget(btn_copy_key)
    col.addLayout(key_row)
    return col


def _build_qr_and_logs(page) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(10)
    page._serve_qr_label = QLabel("QR")
    page._serve_qr_label.setObjectName("ModelsQrFrame")
    page._serve_qr_label.setFixedSize(108, 108)
    page._serve_qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._serve_log = QTextEdit()
    page._serve_log.setObjectName("ModelsServeLog")
    page._serve_log.setReadOnly(True)
    page._serve_log.setMinimumHeight(108)
    page._serve_log.setMaximumHeight(130)
    page._serve_log.setPlaceholderText("Server logs…")
    row.addWidget(page._serve_qr_label)
    row.addWidget(page._serve_log, 1)
    return row


def _on_lan_toggled(page, checked: bool) -> None:
    page._serve_lan_warning.setVisible(bool(checked))


def _copy_text(text: str) -> None:
    cb = QGuiApplication.clipboard()
    if cb is not None and text:
        cb.setText(text)


def update_serve_buttons(page, has_model: bool) -> None:
    running = is_server_running(page)
    page._btn_export_api.setEnabled(bool(has_model))
    page._btn_serve_local.setEnabled(bool(has_model) and not running and fastapi_available())
    page._btn_stop_server.setEnabled(running)


def is_server_running(page) -> bool:
    proc: QProcess | None = getattr(page, "_serve_process", None)
    return proc is not None and proc.state() != QProcess.ProcessState.NotRunning


def export_as_api_dialog(page, out_dir: str | Path | None = None) -> dict[str, Any] | None:
    model = getattr(page, "_selected_model", None)
    reg = getattr(page, "_registry", None)
    if model is None or reg is None:
        return None
    if out_dir is None:
        chosen = QFileDialog.getExistingDirectory(page, "Choose export folder", str(Path.home()))
        if not chosen:
            return None
        out_dir = Path(chosen) / f"{model.name or model.model_id}_api"
    info = export_service(model.model_id, reg, out_dir)
    page._last_exported_api = info
    page._serve_key_edit.setText(info["api_key"])
    page._serve_log.append(f"Exported service to {info['out_dir']}")
    return info


def start_local_server(
    page, *, custom_cmd: list[str] | None = None, export_dir: Path | None = None
) -> bool:
    stop_local_server(page)
    resolved = _resolve_service_bundle(page, export_dir)
    if resolved is None:
        return False
    srv_dir, api_key, model_name = resolved
    bind_host = "0.0.0.0" if page._serve_lan_check.isChecked() else "127.0.0.1"
    port = find_free_port("127.0.0.1")
    display_ip = detect_lan_ip() if bind_host == "0.0.0.0" else "127.0.0.1"
    url = f"http://{display_ip}:{port}"
    page._serve_url_edit.setText(url)
    page._serve_key_edit.setText(api_key)
    payload = build_qr_payload(url, api_key, model_name)
    page._last_qr_payload = payload
    page._serve_qr_label.setPixmap(render_qr_pixmap(payload, size=104))
    args = custom_cmd if custom_cmd is not None else [
        "-m", "uvicorn", "app:app", "--host", bind_host, "--port", str(port)
    ]
    return _spawn_server_process(page, srv_dir, args)


def _resolve_service_bundle(page, export_dir: Path | None) -> tuple[Path, str, str] | None:
    model = getattr(page, "_selected_model", None)
    reg = getattr(page, "_registry", None)
    if export_dir is not None:
        key = getattr(page, "_serve_key_edit", None).text() or "local-dev-key"
        return Path(export_dir), key, getattr(model, "name", None) or "Model"
    info = getattr(page, "_last_exported_api", None)
    if info is None and model is not None and reg is not None:
        info = export_service(model.model_id, reg, Path(tempfile.mkdtemp(prefix="mlstudio_api_")))
        page._last_exported_api = info
    if info is None:
        return None
    return Path(info["out_dir"]), info["api_key"], info["model_name"]


def _spawn_server_process(page, srv_dir: Path, args: list[str]) -> bool:
    proc = QProcess(page)
    proc.setWorkingDirectory(str(srv_dir))
    proc.readyReadStandardOutput.connect(lambda: _append_proc_output(page, proc))
    proc.readyReadStandardError.connect(lambda: _append_proc_output(page, proc))
    proc.finished.connect(lambda *_a: _on_proc_finished(page))
    page._serve_process = proc
    proc.start(sys.executable, args)
    started = proc.waitForStarted(3000)
    if started:
        page._serve_status_chip.setText("Running")
        page._serve_status_chip.set_variant("success")
    update_serve_buttons(page, getattr(page, "_selected_model", None) is not None)
    return bool(started)


def _append_proc_output(page, proc: QProcess) -> None:
    out = bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace").strip()
    err = bytes(proc.readAllStandardError()).decode("utf-8", errors="replace").strip()
    for chunk in (out, err):
        if chunk:
            page._serve_log.append(chunk)


def _on_proc_finished(page) -> None:
    page._serve_status_chip.setText("Stopped")
    page._serve_status_chip.set_variant("default")
    update_serve_buttons(page, getattr(page, "_selected_model", None) is not None)


def stop_local_server(page) -> None:
    proc: QProcess | None = getattr(page, "_serve_process", None)
    if proc is None:
        return
    if proc.state() != QProcess.ProcessState.NotRunning:
        proc.terminate()
        if not proc.waitForFinished(1500):
            proc.kill()
            proc.waitForFinished(1500)
    page._serve_process = None
    _on_proc_finished(page)
