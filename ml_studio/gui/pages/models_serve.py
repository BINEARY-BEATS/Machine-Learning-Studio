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
from PyQt6.QtGui import QFontDatabase, QGuiApplication
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.core.serving.export_api import export_service
from ml_studio.gui.pages.models_widgets import (
    ToggleSwitchCheckBox,
    build_qr_payload,
    render_paused_qr_pixmap,
    render_qr_pixmap,
)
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


def _muted_label(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("ModelsMutedText")
    lbl.setWordWrap(True)
    return lbl


def _eyebrow(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("ModelsEyebrow")
    return lbl


def build_serve_card(page) -> QFrame:
    card = QFrame()
    card.setObjectName("ModelsPanelCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(6)
    lay.addLayout(_build_top_row(page))
    lay.addLayout(_build_action_row(page))
    div = QFrame(card)
    div.setObjectName("ModelsDivider")
    lay.addWidget(div)
    lay.addLayout(_build_lan_section(page))
    lay.addLayout(_build_url_section(page))
    lay.addLayout(_build_key_section(page))
    lay.addLayout(_build_qr_and_logs(page), 1)
    _refresh_qr_state(page)
    return card


def _build_top_row(page) -> QHBoxLayout:
    row = QHBoxLayout()
    title = QLabel("Local API and mobile")
    title.setStyleSheet("font-size: 15px; font-weight: 700; background: transparent;")
    page._serve_status_chip = TagChip("Stopped", "default")
    row.addWidget(title)
    row.addStretch()
    row.addWidget(page._serve_status_chip)
    return row


def _build_action_row(page) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)
    page._btn_serve_local = QPushButton("Serve locally")
    page._btn_serve_local.setObjectName("ModelsPrimaryBtn")
    page._btn_serve_local.clicked.connect(lambda: start_local_server(page))
    page._btn_stop_server = QPushButton("Stop")
    page._btn_stop_server.setObjectName("ModelsDangerBtn")
    page._btn_stop_server.clicked.connect(lambda: stop_local_server(page))
    page._btn_export_api = QPushButton("Export as API\u2026")
    page._btn_export_api.setObjectName("ModelsCompactBtn")
    page._btn_export_api.clicked.connect(lambda: export_as_api_dialog(page))
    for btn, st in ((page._btn_serve_local, 4), (page._btn_stop_server, 2), (page._btn_export_api, 4)):
        btn.setEnabled(False)
        btn.setMinimumHeight(30)
        btn.setMinimumWidth(0)
        row.addWidget(btn, st)
    return row


def _build_lan_section(page) -> QVBoxLayout:
    sec = QVBoxLayout()
    sec.setSpacing(6)
    row = QHBoxLayout()
    row.setSpacing(12)
    text_col = QVBoxLayout()
    text_col.setSpacing(2)
    lbl = QLabel("Allow my phone on this network")
    lbl.setStyleSheet("font-size: 13px; font-weight: 600; background: transparent;")
    text_col.addWidget(lbl)
    text_col.addWidget(_muted_label(
        "Off: only this computer can reach the API (127.0.0.1). "
        "Turn on to get an address your phone can open (0.0.0.0)."
    ))
    page._serve_lan_check = ToggleSwitchCheckBox(mode=getattr(page, "_mode", ThemeMode.DARK))
    page._serve_lan_check.setToolTip("Allow my phone on this network (0.0.0.0)")
    page._serve_lan_check.toggled.connect(lambda checked: _on_lan_toggled(page, checked))
    row.addLayout(text_col, 1)
    row.addWidget(page._serve_lan_check, 0, Qt.AlignmentFlag.AlignVCenter)
    sec.addLayout(row)

    page._serve_lan_warning = QLabel("Anyone on your Wi-Fi with the key can call this model.")
    page._serve_lan_warning.setObjectName("WarningText")
    page._serve_lan_warning.setWordWrap(True)
    page._serve_lan_warning.hide()
    sec.addWidget(page._serve_lan_warning)
    page._serve_fw_hint = _muted_label(
        "Windows Firewall hint: allow inbound TCP on the shown port for Private networks if your phone cannot connect."
    )
    sec.addWidget(page._serve_fw_hint)
    return sec


def _serve_input(placeholder: str) -> QLineEdit:
    mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    mono.setPointSize(9)
    edit = QLineEdit()
    edit.setObjectName("ModelsServeInput")
    edit.setFont(mono)
    edit.setMinimumWidth(60)
    edit.setReadOnly(True)
    edit.setPlaceholderText(placeholder)
    return edit


def _build_url_section(page) -> QVBoxLayout:
    col = QVBoxLayout()
    col.setSpacing(5)
    col.addWidget(_eyebrow("API URL"))
    row = QHBoxLayout()
    row.setSpacing(6)
    page._serve_url_edit = _serve_input("http://127.0.0.1:8000")
    btn = QPushButton("Copy URL")
    btn.setObjectName("ModelsCompactBtn")
    btn.clicked.connect(lambda: _copy_text(page._serve_url_edit.text()))
    row.addWidget(page._serve_url_edit, 1)
    row.addWidget(btn)
    col.addLayout(row)
    return col


def _build_key_section(page) -> QVBoxLayout:
    col = QVBoxLayout()
    col.setSpacing(5)
    col.addWidget(_eyebrow("API KEY"))
    row = QHBoxLayout()
    row.setSpacing(6)
    page._serve_key_edit = _serve_input("X-API-Key")
    page._serve_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
    page._btn_toggle_key = QPushButton("Show")
    page._btn_toggle_key.setObjectName("ModelsCompactBtn")
    page._btn_toggle_key.clicked.connect(lambda: _toggle_key_visibility(page))
    btn_copy = QPushButton("Copy key")
    btn_copy.setObjectName("ModelsCompactBtn")
    btn_copy.clicked.connect(lambda: _copy_text(page._serve_key_edit.text()))
    row.addWidget(page._serve_key_edit, 1)
    row.addWidget(page._btn_toggle_key)
    row.addWidget(btn_copy)
    col.addLayout(row)
    return col


def _toggle_key_visibility(page) -> None:
    hidden = page._serve_key_edit.echoMode() == QLineEdit.EchoMode.Password
    page._serve_key_edit.setEchoMode(
        QLineEdit.EchoMode.Normal if hidden else QLineEdit.EchoMode.Password
    )
    page._btn_toggle_key.setText("Hide" if hidden else "Show")


def _build_qr_and_logs(page) -> QVBoxLayout:
    col = QVBoxLayout()
    col.setSpacing(6)
    qr_box = QFrame()
    qr_box.setObjectName("ModelsSubCard")
    qr_row = QHBoxLayout(qr_box)
    qr_row.setContentsMargins(8, 8, 10, 8)
    qr_row.setSpacing(10)
    page._serve_qr_label = QLabel()
    page._serve_qr_label.setObjectName("ModelsQrFrame")
    page._serve_qr_label.setFixedSize(102, 102)
    page._serve_qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    page._serve_qr_note = _muted_label()
    qr_row.addWidget(page._serve_qr_label)
    qr_row.addWidget(page._serve_qr_note, 1)
    col.addWidget(qr_box)
    col.addWidget(_eyebrow("SERVER LOGS"))
    mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    mono.setPointSize(8)
    page._serve_log = QTextEdit()
    page._serve_log.setObjectName("ModelsServeLog")
    page._serve_log.setFont(mono)
    page._serve_log.setReadOnly(True)
    page._serve_log.setMinimumHeight(88)
    page._serve_log.setMaximumHeight(130)
    page._serve_log.setPlaceholderText("Server logs\u2026")
    col.addWidget(page._serve_log, 1)
    return col


def _refresh_qr_state(page, payload: str | None = None) -> None:
    lan = bool(getattr(page, "_serve_lan_check", None) and page._serve_lan_check.isChecked())
    if is_server_running(page) and lan and (payload or getattr(page, "_last_qr_payload", None)):
        page._serve_qr_label.setPixmap(render_qr_pixmap(payload or page._last_qr_payload, size=92))
        page._serve_qr_note.setText(
            "<b>Scan with your phone.</b> Open this address from a phone on the same Wi-Fi network."
        )
        return
    page._serve_qr_label.setPixmap(render_paused_qr_pixmap(92))
    if not lan:
        page._serve_qr_note.setText(
            "<b>QR code is paused.</b> A phone cannot open 127.0.0.1. "
            "Turn on \u201cAllow my phone on this network\u201d to get a scannable address."
        )
    else:
        page._serve_qr_note.setText(
            "<b>LAN QR ready.</b> Click Serve locally to start on 0.0.0.0 and generate a phone QR code."
        )


def sync_serve_theme(page, mode: ThemeMode) -> None:
    lan = getattr(page, "_serve_lan_check", None)
    if lan is not None and hasattr(lan, "set_theme_mode"):
        lan.set_theme_mode(mode)


def _on_lan_toggled(page, checked: bool) -> None:
    page._serve_lan_warning.setVisible(bool(checked))
    _refresh_qr_state(page)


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
    if custom_cmd is not None:
        args = custom_cmd
    elif getattr(sys, "frozen", False):
        args = ["--serve-api", "--dir", str(srv_dir), "--host", bind_host, "--port", str(port)]
    else:
        args = ["-m", "uvicorn", "app:app", "--host", bind_host, "--port", str(port)]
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
    _refresh_qr_state(page, getattr(page, "_last_qr_payload", None))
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
    _refresh_qr_state(page)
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
