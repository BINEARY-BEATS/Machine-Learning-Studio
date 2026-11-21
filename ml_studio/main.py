"""Application entry point (including --selftest CI smoke test)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def run_selftest() -> int:
    """Build MainWindow offscreen, load examples/sales_demo.csv, train a quick model, exit 0."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from ml_studio.app.config import enable_pandas_copy_on_write, validate_startup_dependencies
    from ml_studio.app.container import create_container
    from ml_studio.app.paths import ensure_runtime_dirs
    from ml_studio.core.ingestion import load_dataset_from_path
    from ml_studio.core.training.task import TaskType
    from ml_studio.core.training.trainer import Trainer, TrainingConfig
    from ml_studio.gui.main_window import MainWindow

    ensure_runtime_dirs()
    config = validate_startup_dependencies()
    enable_pandas_copy_on_write()
    app = QApplication.instance() or QApplication(["ml-studio", "--selftest"])
    container = create_container(config)
    window = MainWindow(container)

    demo_csv = Path(__file__).resolve().parents[1] / "examples" / "sales_demo.csv"
    if not demo_csv.exists():
        from scripts.make_demo_data import generate_sales_demo

        generate_sales_demo(demo_csv)
    dataset = load_dataset_from_path(demo_csv, name="sales_demo")
    window._on_dataset_loaded(dataset)
    cfg = TrainingConfig(
        task=TaskType.REGRESSION,
        model_id="ridge",
        target_column="sales",
        feature_columns=["promotion", "is_holiday"],
        test_size=0.2,
        cv_splits=3,
    )
    res = Trainer().train(dataset.dataframe, cfg)
    window._pages["evaluate"].add_run(res, "Ridge", dataset.name)
    window.close()
    del app
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in args:
        return run_selftest()

    from PyQt6.QtWidgets import QApplication, QMessageBox

    from ml_studio.app.config import enable_pandas_copy_on_write, validate_startup_dependencies
    from ml_studio.app.container import create_container
    from ml_studio.app.logger import setup_logging
    from ml_studio.app.paths import LOGS_DIR, ensure_runtime_dirs
    from ml_studio.app.runtime_quiet import silence_ml_console_noise
    from ml_studio.gui.main_window import MainWindow

    silence_ml_console_noise()
    ensure_runtime_dirs()
    config = validate_startup_dependencies()
    enable_pandas_copy_on_write()
    setup_logging(LOGS_DIR, config.log_level)

    app = QApplication(sys.argv)
    app.setApplicationName(config.app_name)
    app.setApplicationVersion(config.app_version)
    app.setOrganizationName(config.organization)

    container = create_container(config)
    try:
        window = MainWindow(container)
        window.show()
    except Exception as exc:
        QMessageBox.critical(None, "Startup Error", str(exc))
        return 1
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
