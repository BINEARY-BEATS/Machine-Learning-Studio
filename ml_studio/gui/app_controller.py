"""Background task and project actions for the main window."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from ml_studio.app.container import AppContainer
from ml_studio.app.logger import get_logger
from ml_studio.core.persistence.model_registry import ModelRegistry
from ml_studio.core.persistence.registry_paths import resolve_registry_dir
from ml_studio.core.pipeline import Pipeline
from ml_studio.core.training.data_prep import suggest_training_columns
from ml_studio.core.training.task import TaskType
from ml_studio.gui.workers.batch_predict_worker import BatchPredictWorker
from ml_studio.gui.workers.dataset_worker import DatasetLoadWorker
from ml_studio.gui.workers.optimize_worker import OptimizeWorker
from ml_studio.gui.workers.preview_worker import PreviewWorker
from ml_studio.gui.workers.profiling_worker import ProfilingWorker
from ml_studio.gui.workers.training_worker import TrainingWorker

logger = get_logger("app_controller")


class AppController:
    """Coordinates project, dataset, and training workflows."""

    def __init__(self, container: AppContainer, registry_dir: Path | None = None) -> None:
        self.container = container
        pm = container.project_manager
        default = registry_dir or resolve_registry_dir(pm.current if pm else None)
        self.registry = ModelRegistry(default)
        self.current_dataset = None
        self.current_result = None
        self.predictor = None
        self._active_worker = None
        self._active_thread = None

    def bind_registry_to_project(self) -> None:
        """Point the live registry at the current project's models directory."""
        pm = self.container.project_manager
        project = pm.current if pm else None
        target = (
            project.models_dir
            if project and project.models_dir is not None
            else resolve_registry_dir(project)
        )
        if project is not None:
            project.models_dir = Path(target)
        self.registry.rebind(Path(target))

    def cleanup_worker(self) -> None:
        self._active_worker = None
        if self._active_thread is not None:
            if self._active_thread.isRunning():
                self._active_thread.quit()
                # Brief wait only — never block the UI for seconds on Cancel.
                self._active_thread.wait(200)
            self._active_thread = None

    def start_worker(self, worker, on_result, progress_cb, error_cb, finished_cb) -> None:
        self.cleanup_worker()
        self._active_worker = worker
        worker.progress.connect(progress_cb)
        worker.result.connect(on_result)
        worker.error.connect(error_cb)
        worker.finished.connect(finished_cb)
        self._active_thread = worker.run_in_thread()

    def cancel_active_worker(self) -> None:
        if self._active_worker is not None:
            self._active_worker.cancel()
        if self._active_thread is not None and self._active_thread.isRunning():
            self._active_thread.requestInterruption()
        # Do not wait here — Cancel must return to the UI immediately.

    def new_project(self) -> None:
        self.container.project_manager.new_project()
        self.current_dataset = None
        self.current_result = None
        self.predictor = None
        self.bind_registry_to_project()

    def clear_pages(self, pages) -> None:
        if "data" in pages:
            pages["data"].set_dataset(None)
        if "prepare" in pages:
            pages["prepare"].set_dataset(None)
            pages["prepare"].pipeline = Pipeline()
            pages["prepare"].schema_overrides = {}
            pages["prepare"]._refresh_ui()
        if "evaluate" in pages and hasattr(pages["evaluate"], "set_runs"):
            pages["evaluate"].set_runs([])
        if "models" in pages:
            pages["models"].refresh(self.registry)
        if "home" in pages:
            pages["home"].refresh_stats(self, pages)

    def open_project(self, parent, pages=None) -> bool:
        from ml_studio.gui.project_session import open_project_dialog

        return open_project_dialog(self, parent, pages)

    def save_project(self, parent, pages=None) -> bool:
        from ml_studio.gui.project_session import save_project_dialog

        return save_project_dialog(self, parent, pages)

    def sync_session_to_project(self, pages) -> None:
        from ml_studio.gui.project_session import sync_session_to_project

        sync_session_to_project(self, pages)

    def hydrate_from_project(self, project, pages) -> None:
        from ml_studio.gui.project_session import hydrate_from_project

        hydrate_from_project(self, project, pages)

    def mark_project_dirty(self) -> None:
        pm = self.container.project_manager
        if pm.current:
            pm.current.mark_dirty()

    def pick_dataset_path(self, parent) -> Path | None:
        path, _ = QFileDialog.getOpenFileName(
            parent,
            "Import Dataset",
            str(Path.home()),
            "Data Files (*.csv *.tsv *.xlsx *.xls *.json *.jsonl *.parquet *.feather *.arrow *.orc *.db *.sqlite)",
        )
        return Path(path) if path else None

    def load_dataset(
        self, path: Path, on_loaded, progress_cb, error_cb, finished_cb, options=None
    ) -> None:
        worker = DatasetLoadWorker(path, options=options)
        self.start_worker(worker, on_loaded, progress_cb, error_cb, finished_cb)

    def on_dataset_loaded(self, dataset, pages) -> None:
        self.current_dataset = dataset
        self.mark_project_dirty()
        pages["data"].set_dataset(dataset)
        if "prepare" in pages:
            pages["prepare"].set_dataset(dataset)
        try:
            target, _features, task = suggest_training_columns(dataset.dataframe)
            pages["train"].set_dataset(
                dataset.name,
                list(dataset.dataframe.columns),
                target,
                task,
            )
        except ValueError:
            pages["train"].set_dataset(
                dataset.name,
                list(dataset.dataframe.columns),
                str(dataset.dataframe.columns[-1]),
                TaskType.REGRESSION,
            )
        pages["home"].refresh_stats(self, pages)

    def build_profiling_worker(self) -> ProfilingWorker | None:
        if not self.current_dataset:
            return None
        return ProfilingWorker(self.current_dataset)

    def build_optimize_worker(self) -> OptimizeWorker | None:
        if not self.current_dataset:
            return None
        return OptimizeWorker(self.current_dataset.dataframe)

    def apply_optimize_result(self, result: dict, pages) -> str:
        optimized = result["dataframe"]
        report = result["report"]
        self.current_dataset.set_dataframe(optimized, reason="optimize_dtypes")
        self.mark_project_dirty()
        pages["data"].set_dataset(self.current_dataset)
        if "prepare" in pages:
            pages["prepare"].set_dataset(self.current_dataset)
        return f"Memory reduced by {report['reduction_pct']:.1f}%"

    def build_training_worker(self, pages) -> TrainingWorker | None:
        if not self.current_dataset:
            return None
        train_page = pages["train"]
        config = train_page.build_config()
        if config is None:
            return None
        prepare = pages.get("prepare")
        preprocessing = None
        if prepare is not None and prepare.pipeline.steps:
            active = [s for s in prepare.pipeline.steps if getattr(s, "enabled", True)]
            if active:
                # Clone so training never mutates the Prepare-page pipeline.
                preprocessing = Pipeline(steps=list(active)).clone_unfitted()
        # Raw dataframe — preparation runs inside TrainingWorker
        return TrainingWorker(
            self.current_dataset.dataframe,
            config,
            preprocessing,
            prepare_data=True,
        )

    def build_batch_predict_worker(
        self, path: Path, output_path: Path | None = None
    ) -> BatchPredictWorker | None:
        if not self.predictor:
            return None
        return BatchPredictWorker(self.predictor, path, output_path=output_path)

    def build_preview_worker(self, pipeline, dataset) -> PreviewWorker:
        return PreviewWorker(pipeline, dataset)

    def on_training_complete(self, result, pages, parent=None) -> tuple[bool, str]:
        from ml_studio.core.evaluation.verdict import Verdict, below_baseline_gate, build_verdict

        verdict = getattr(result, "verdict", None) or {}
        if not verdict:
            verdict = build_verdict(result).to_dict()
            result.verdict = verdict
            if isinstance(result.metrics, dict):
                result.metrics["verdict"] = verdict
        if below_baseline_gate(result) and not self._confirm_save_anyway(result, parent):
            return (
                False,
                "Model not saved — score below baseline. "
                "Choose Save anyway next time to keep a weak run.",
            )
        name = self._publish_training_result(result, pages, verdict)
        level = Verdict.from_dict(verdict).level
        primary = (
            result.metrics.get("r2")
            or result.metrics.get("f1")
            or result.metrics.get("accuracy")
            or result.metrics.get("silhouette")
        )
        score_txt = f"{primary:.3f}" if isinstance(primary, float) else "done"
        return True, f"Training complete — {name} ({level}, score {score_txt})"

    def _publish_training_result(self, result, pages, verdict) -> str:
        from ml_studio.core.training.registry import MODEL_REGISTRY

        self.current_result = result
        meta = MODEL_REGISTRY.get(result.model_id)
        model_display = meta.name if meta else result.model_id
        ds = self.current_dataset
        dataset_name = ds.name if ds else "Unknown"
        mv = self.registry.register(
            result,
            name=model_display,
            dataset_id=getattr(ds, "id", "") if ds else "",
            dataset_version=int(getattr(ds, "version", 1) or 1) if ds else 1,
            tags=self._verdict_tags(verdict),
            hyperparameters=self._training_hyperparams(result, pages, dataset_name),
        )
        pages["evaluate"].add_run(
            result,
            model_display_name=model_display,
            dataset_name=dataset_name,
            registry_id=mv.model_id,
        )
        pages["models"].refresh(self.registry)
        pages["home"].refresh_stats(self, pages)
        try:
            from ml_studio.core.inference.predictor import Predictor

            self.predictor = Predictor(self.registry.load_pipeline(mv.model_id))
            cols = getattr(result, "input_feature_columns", None) or result.feature_columns
            pages["predict"].bind_predictor(self.predictor, cols, result.task)
        except Exception as exc:
            logger.warning("Could not load predictor: %s", exc)
        return model_display

    @staticmethod
    def _verdict_tags(verdict: dict) -> list[str]:
        level = str((verdict or {}).get("level") or "")
        if level in ("weak", "unreliable"):
            return [level]
        return []

    @staticmethod
    def _training_hyperparams(result, pages, dataset_name: str) -> dict:
        hp: dict = {
            "model_id": result.model_id,
            "dataset_name": dataset_name,
        }
        train = (pages or {}).get("train")
        config = None
        if train is not None and hasattr(train, "build_config"):
            try:
                config = train.build_config()
            except Exception:
                config = None
        if config is not None:
            hp["training_config"] = {
                "task": config.task.value,
                "model_id": config.model_id,
                "target_column": config.target_column,
                "feature_columns": list(config.feature_columns),
                "test_size": config.test_size,
                "random_state": config.random_state,
                "cv_splits": config.cv_splits,
                "tune_method": config.tune_method,
                "tune_trials": config.tune_trials,
                "hyperparameters": dict(config.hyperparameters or {}),
                "is_time_series": bool(config.is_time_series),
            }
        return hp

    def _confirm_save_anyway(self, result, parent) -> bool:
        metrics = result.metrics or {}
        if result.task == TaskType.CLASSIFICATION:
            detail = (
                f"Accuracy {metrics.get('accuracy', 0):.3f} is below baseline "
                f"{metrics.get('baseline_score', metrics.get('baseline_accuracy', 0)):.3f}."
            )
        else:
            detail = (
                f"R²={metrics.get('r2', 0):.3f} is below 0 "
                "(worse than predicting the mean)."
            )
        reply = QMessageBox.question(
            parent,
            "Save anyway?",
            f"{detail}\n\nSave this model anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def validate_training(self, pages, parent) -> bool:
        if not self.current_dataset:
            QMessageBox.warning(parent, "Warning", "Import a dataset first.")
            return False
        train = pages["train"]
        err = train.validate_step(len(train.STEPS) - 1) if hasattr(train, "validate_step") else None
        if err:
            QMessageBox.warning(parent, "Complete the wizard", err)
            return False
        config = train.build_config()
        if config is None:
            QMessageBox.warning(parent, "Warning", "Complete the training wizard steps.")
            return False
        return True
