"""Dialogs and actions for ModelsPage (kept out of the page module for size)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
)


def rename_model(parent, registry, model) -> bool:
    text, ok = QInputDialog.getText(parent, "Rename model", "Name:", text=model.name)
    if not ok or not text.strip():
        return False
    registry.update_meta(model.model_id, name=text.strip())
    return True


def edit_notes_tags(parent, registry, model) -> bool:
    d = QDialog(parent)
    d.setWindowTitle(f"Notes & tags — {model.name}")
    d.resize(420, 280)
    layout = QVBoxLayout(d)
    form = QFormLayout()
    tags_edit = QLineEdit(", ".join(model.tags or []))
    notes_edit = QTextEdit()
    notes_edit.setPlainText(model.notes or "")
    form.addRow("Tags (comma-separated)", tags_edit)
    form.addRow("Notes", notes_edit)
    layout.addLayout(form)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    layout.addWidget(buttons)
    if d.exec() != QDialog.DialogCode.Accepted:
        return False
    tags = [t.strip() for t in tags_edit.text().split(",") if t.strip()]
    registry.update_meta(model.model_id, notes=notes_edit.toPlainText(), tags=tags)
    return True


def delete_model(parent, registry, model) -> bool:
    reply = QMessageBox.question(
        parent,
        "Delete model",
        f"Delete '{model.name}' and its artifacts? This cannot be undone.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    if reply != QMessageBox.StandardButton.Yes:
        return False
    return bool(registry.delete(model.model_id))


def mark_production(parent, registry, model) -> bool:
    tags = list(model.tags or [])
    for other in registry.list_models():
        if other.model_id == model.model_id:
            continue
        if "production" in (other.tags or []):
            registry.update_meta(
                other.model_id, tags=[t for t in other.tags if t != "production"]
            )
    if "production" not in tags:
        tags.append("production")
    registry.update_meta(model.model_id, tags=tags)
    QMessageBox.information(parent, "Production", f"'{model.name}' marked as production.")
    return True


def dataset_label(model) -> str:
    name = (model.hyperparameters or {}).get("dataset_name")
    return str(name) if name else (model.dataset_id or "—")


def view_model_json(parent, model) -> None:
    d = QDialog(parent)
    d.setWindowTitle(f"Model Details - {model.name}")
    d.resize(500, 400)
    layout = QVBoxLayout(d)
    txt = QTextEdit()
    txt.setReadOnly(True)
    txt.setText(json.dumps(model.to_dict(), indent=2))
    layout.addWidget(txt)
    btn = QPushButton("Close")
    btn.clicked.connect(d.accept)
    layout.addWidget(btn)
    d.exec()


def compare_models(parent, models) -> None:
    if len(models) < 2:
        QMessageBox.warning(
            parent, "Compare Models", "Select at least two models (Ctrl+Click)."
        )
        return
    d = QDialog(parent)
    d.setWindowTitle("Compare Models")
    d.resize(800, 600)
    layout = QVBoxLayout(d)
    table = QTableWidget()
    table.setColumnCount(len(models) + 1)
    table.setHorizontalHeaderLabels(["Metric/Hyperparameter"] + [m.name for m in models])
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    _fill_compare_table(table, models)
    layout.addWidget(table)
    btn = QPushButton("Close")
    btn.clicked.connect(d.accept)
    layout.addWidget(btn)
    d.exec()


def _fill_compare_table(table: QTableWidget, models) -> None:
    metrics_keys = sorted({k for m in models for k in m.metrics})
    hp_keys = sorted({k for m in models for k in m.hyperparameters})
    table.setRowCount(len(metrics_keys) + len(hp_keys) + 2)
    row = 0
    table.setItem(row, 0, QTableWidgetItem("--- METRICS ---"))
    row += 1
    for key in metrics_keys:
        table.setItem(row, 0, QTableWidgetItem(key))
        for col, m in enumerate(models):
            val = m.metrics.get(key, "N/A")
            if isinstance(val, float):
                val = f"{val:.4f}"
            table.setItem(row, col + 1, QTableWidgetItem(str(val)))
        row += 1
    table.setItem(row, 0, QTableWidgetItem("--- HYPERPARAMETERS ---"))
    row += 1
    for key in hp_keys:
        table.setItem(row, 0, QTableWidgetItem(key))
        for col, m in enumerate(models):
            table.setItem(row, col + 1, QTableWidgetItem(str(m.hyperparameters.get(key, "N/A"))))
        row += 1


def export_model(parent, registry, model) -> None:
    from ml_studio.core.persistence.exporters import export_joblib

    save_path, selected_filter = QFileDialog.getSaveFileName(
        parent,
        "Export model",
        f"{model.name}",
        "ZIP archive (*.zip);;Joblib InferencePipeline (*.joblib)",
    )
    if not save_path:
        return
    try:
        if selected_filter.startswith("Joblib") or save_path.endswith(".joblib"):
            if not save_path.endswith(".joblib"):
                save_path += ".joblib"
            export_joblib(registry.load_pipeline(model.model_id), Path(save_path))
            QMessageBox.information(parent, "Export Successful", f"Exported to:\n{save_path}")
        else:
            if save_path.endswith(".zip"):
                save_path = save_path[:-4]
            shutil.make_archive(save_path, "zip", Path(model.artifact_dir))
            QMessageBox.information(parent, "Export Successful", f"Exported to:\n{save_path}.zip")
    except Exception as exc:
        QMessageBox.critical(parent, "Export Failed", f"Failed to export model:\n{exc}")
