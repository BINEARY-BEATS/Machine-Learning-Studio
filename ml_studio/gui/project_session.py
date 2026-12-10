"""Project open/save/hydrate helpers for AppController (size-split)."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import QFileDialog

from ml_studio.app.logger import get_logger
from ml_studio.core.pipeline import Pipeline

logger = get_logger("project_session")


def open_project_dialog(
    controller, parent, pages=None, project_path: Path | None = None
) -> bool:
    from PyQt6.QtWidgets import QMessageBox
    from ml_studio.core.security import PICKLE_TRUST_WARNING

    if project_path is None:
        chosen, _ = QFileDialog.getOpenFileName(
            parent, "Open Project", str(Path.home()), "ML Studio Project (*.mlstudio)"
        )
        if not chosen:
            return False
        path = Path(chosen)
    else:
        path = Path(project_path)
        if not path.exists():
            raise FileNotFoundError(f"Project file not found: {path}")
    reply = QMessageBox.question(
        parent,
        "Trust project archive",
        f"{PICKLE_TRUST_WARNING}\n\nOpen '{path.name}'?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.Yes,
    )
    if reply == QMessageBox.StandardButton.No:
        return False
    project = controller.container.project_manager.open_project(path)
    controller.bind_registry_to_project()
    if pages is not None:
        hydrate_from_project(controller, project, pages)
    return True


def save_project_dialog(controller, parent, pages=None) -> bool:
    pm = controller.container.project_manager
    if not pm.current:
        return False
    if pages is not None:
        sync_session_to_project(controller, pages)
    runs = list(pm.current.experiment_runs or [])
    reg_dir = controller.registry.base_dir
    if pm.current.path:
        pm.save_project(registry_dir=reg_dir, experiment_runs=runs)
        controller.bind_registry_to_project()
        return True
    path, _ = QFileDialog.getSaveFileName(
        parent, "Save Project", str(Path.home()), "ML Studio Project (*.mlstudio)"
    )
    if not path:
        return False
    pm.save_project(Path(path), registry_dir=reg_dir, experiment_runs=runs)
    controller.bind_registry_to_project()
    return True


def sync_session_to_project(controller, pages) -> None:
    pm = controller.container.project_manager
    if not pm.current:
        return
    project = pm.current
    project.dataset = controller.current_dataset
    prepare = pages.get("prepare")
    if prepare is not None:
        project.pipeline = prepare.pipeline
        project.schema_overrides = dict(prepare.schema_overrides)
    evaluate = pages.get("evaluate")
    if evaluate is not None and hasattr(evaluate, "get_runs"):
        project.experiment_runs = evaluate.get_runs()
    project.models_dir = controller.registry.base_dir
    project.mark_dirty()


def hydrate_from_project(controller, project, pages) -> None:
    controller.current_dataset = project.dataset
    controller.current_result = None
    controller.bind_registry_to_project()

    if project.dataset is not None:
        controller.on_dataset_loaded(project.dataset, pages)
        prepare = pages.get("prepare")
        if prepare is not None:
            prepare.pipeline = project.pipeline or Pipeline()
            overrides = dict(project.schema_overrides or {})
            if overrides:
                prepare.schema_overrides = overrides
                prepare.set_dataset(project.dataset, overrides)
                if hasattr(controller, "on_roles_changed"):
                    controller.on_roles_changed(overrides, pages)
            prepare._refresh_ui()
    else:
        controller.clear_pages(pages)
        prepare = pages.get("prepare")
        if prepare is not None and project.pipeline is not None:
            prepare.pipeline = project.pipeline
            prepare.schema_overrides = dict(project.schema_overrides or {})
            prepare._refresh_ui()

    if "evaluate" in pages and hasattr(pages["evaluate"], "set_runs"):
        pages["evaluate"].set_runs(list(project.experiment_runs or []))
    if "models" in pages:
        pages["models"].refresh(controller.registry)
    if "home" in pages:
        pages["home"].refresh_stats(controller, pages)
    _restore_predictor(controller, pages)
    project.mark_clean()


def _restore_predictor(controller, pages) -> None:
    models = controller.registry.list_models()
    if not models or "predict" not in pages:
        return
    try:
        from ml_studio.core.inference.predictor import Predictor

        mv = models[0]
        pipe = controller.registry.load_pipeline(mv.model_id)
        controller.predictor = Predictor(pipe)
        cols = list(getattr(pipe, "input_feature_columns", None) or []) or list(
            (mv.feature_schema or {}).keys()
        ) or list(
            (mv.hyperparameters or {})
            .get("training_config", {})
            .get("feature_columns", [])
        )
        pages["predict"].bind_predictor(controller.predictor, cols, mv.task)
    except Exception as exc:
        logger.warning("Could not restore predictor: %s", exc)
