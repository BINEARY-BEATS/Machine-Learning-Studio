"""Application entry point (GUI, --selftest smoke test, and frozen --serve-api runner)."""

from __future__ import annotations

import os
import sys


def _set_windows_app_id() -> None:
    """Bind Windows taskbar grouping and custom icon before constructing QApplication."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MLStudio.Desktop.2")
    except Exception:
        pass


def _parse_flag(args: list[str], flag: str, default: str) -> str:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default


def _run_serve_api(args: list[str]) -> int:
    """Run exported FastAPI app inside frozen builds without spawning a second GUI window."""
    import uvicorn

    srv_dir = _parse_flag(args, "--dir", os.getcwd())
    host = _parse_flag(args, "--host", "127.0.0.1")
    port = int(_parse_flag(args, "--port", "8000"))
    os.chdir(srv_dir)
    if srv_dir not in sys.path:
        sys.path.insert(0, srv_dir)
    uvicorn.run("app:app", host=host, port=port, log_level="info")
    return 0


def run_selftest() -> int:
    """Build MainWindow offscreen, load sales_demo.csv, train a quick model, exit 0."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from ml_studio.app.config import enable_pandas_copy_on_write, validate_startup_dependencies
    from ml_studio.app.container import create_container
    from ml_studio.app.icon_provider import load_app_icon
    from ml_studio.app.paths import EXAMPLES_DIR, ensure_runtime_dirs
    from ml_studio.core.ingestion import load_dataset_from_path
    from ml_studio.core.training.task import TaskType
    from ml_studio.core.training.trainer import Trainer, TrainingConfig
    from ml_studio.gui.main_window import MainWindow

    ensure_runtime_dirs()
    config = validate_startup_dependencies()
    enable_pandas_copy_on_write()
    app = QApplication.instance() or QApplication(["ml-studio", "--selftest"])
    app.setWindowIcon(load_app_icon())
    window = MainWindow(create_container(config))
    demo_csv = EXAMPLES_DIR / "sales_demo.csv"
    if not demo_csv.exists():
        from scripts.make_demo_data import generate_sales_demo

        generate_sales_demo(demo_csv)
    dataset = load_dataset_from_path(demo_csv, name="sales_demo")
    window._on_dataset_loaded(dataset)
    cfg = TrainingConfig(
        task=TaskType.REGRESSION, model_id="ridge", target_column="sales",
        feature_columns=["promotion", "is_holiday"], test_size=0.2, cv_splits=3,
    )
    window._pages["evaluate"].add_run(Trainer().train(dataset.dataframe, cfg), "Ridge", dataset.name)
    window.close()
    del app
    return 0


def _startup_project_path(args: list[str]):
    """Return an existing .mlstudio file path passed cleanly as a positional CLI argument."""
    from pathlib import Path

    for arg in args:
        if arg.startswith("-"):
            continue
        candidate = Path(arg)
        if candidate.suffix.lower() == ".mlstudio" and candidate.is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--serve-api" in args:
        return _run_serve_api(args)
    if "--selftest" in args:
        return run_selftest()

    from PyQt6.QtWidgets import QApplication, QMessageBox

    from ml_studio.app.config import enable_pandas_copy_on_write, validate_startup_dependencies
    from ml_studio.app.container import create_container
    from ml_studio.app.icon_provider import load_app_icon
    from ml_studio.app.logger import setup_logging
    from ml_studio.app.paths import LOGS_DIR, ensure_runtime_dirs
    from ml_studio.app.runtime_quiet import silence_ml_console_noise
    from ml_studio.gui.main_window import MainWindow

    _set_windows_app_id()
    silence_ml_console_noise()
    ensure_runtime_dirs()
    config = validate_startup_dependencies()
    enable_pandas_copy_on_write()
    setup_logging(LOGS_DIR, config.log_level)

    app = QApplication(sys.argv)
    app.setApplicationName(config.app_name)
    app.setApplicationVersion(config.app_version)
    app.setOrganizationName(config.organization)
    app.setWindowIcon(load_app_icon())

    initial_project = _startup_project_path(args)
    container = create_container(config)
    try:
        window = MainWindow(container, initial_project=initial_project)
        window.show()
    except Exception as exc:
        QMessageBox.critical(None, "Startup Error", str(exc))
        return 1
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
