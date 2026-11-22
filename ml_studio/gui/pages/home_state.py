"""State extraction and formatting helpers for the redesigned Home page."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ml_studio.app.paths import DATA_DIR


def sample_dataset_path() -> Path:
    """Resolve the bundled California housing CSV from repo or frozen bundle."""
    candidates = [DATA_DIR / "california_housing.csv"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "data" / "california_housing.csv")
    candidates.append(Path(__file__).resolve().parents[3] / "data" / "california_housing.csv")
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


@dataclass
class HomeRunSummary:
    model_name: str
    task_label: str
    primary_key: str
    primary_label: str
    primary_value: float | None
    score_fraction: float
    cv_mean: float | None
    verdict_level: str
    verdict_token: str
    timestamp_str: str
    duration_sec: float
    top_metrics: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class HomeSnapshot:
    is_returning: bool
    project_name: str
    pipeline_title: str
    dataset_name: str
    row_count: int
    col_count: int
    target_col: str
    has_target: bool
    n_features: int
    column_roles: list[str]
    prepare_steps: int
    runs: list[HomeRunSummary]
    models_count: int
    latest_model_label: str
    predictor_ready: bool
    api_running: bool
    models_api_summary: str


def build_home_snapshot(controller, pages: dict | None = None, container=None) -> HomeSnapshot:
    """Extract safe UI snapshot from AppController and peer pages."""
    pages = pages or {}
    project_name = _read_project_name(controller, container)
    ds = getattr(controller, "current_dataset", None)
    runs = _extract_runs(pages)
    models = _safe_list_models(controller)
    api_running = _read_api_running(pages)
    predictor_ready = getattr(controller, "predictor", None) is not None or bool(models)
    ds_name, rows, cols, target, has_target, n_feat, roles = _extract_dataset_info(controller, ds)
    steps = _read_prepare_steps(pages)
    latest_model = _format_latest_model(models, runs)
    title = _format_pipeline_title(project_name, ds_name)
    api_summary = _format_models_summary(models, api_running)
    returning = ds is not None or bool(runs) or bool(models)
    return HomeSnapshot(
        is_returning=returning,
        project_name=project_name,
        pipeline_title=title,
        dataset_name=ds_name,
        row_count=rows,
        col_count=cols,
        target_col=target,
        has_target=has_target,
        n_features=n_feat,
        column_roles=roles,
        prepare_steps=steps,
        runs=runs,
        models_count=len(models),
        latest_model_label=latest_model,
        predictor_ready=predictor_ready,
        api_running=api_running,
        models_api_summary=api_summary,
    )


def _read_project_name(controller, container=None) -> str:
    for src in (container, getattr(controller, "container", None)):
        try:
            pm = getattr(src, "project_manager", None)
            current = getattr(pm, "current", None)
            name = getattr(current, "name", None)
            if isinstance(name, str) and name:
                return name
        except Exception:
            pass
    return "Untitled Project"


def _format_pipeline_title(project_name: str, ds_name: str) -> str:
    if project_name and project_name not in ("Untitled Project", "Default Project"):
        return project_name
    if ds_name == "california_housing":
        return "California housing price model"
    if ds_name and ds_name != "No dataset":
        pretty = ds_name.replace("_", " ").replace("-", " ").strip().capitalize()
        return f"{pretty} pipeline"
    return project_name or "ML Pipeline"


def _extract_dataset_info(controller, ds) -> tuple[str, int, int, str, bool, int, list[str]]:
    if ds is None:
        return "No dataset", 0, 0, "unset", False, 0, []
    ds_name = str(getattr(ds, "name", None) or "Dataset")
    rows = int(getattr(ds, "row_count", 0) or 0)
    cols = int(getattr(ds, "column_count", 0) or 0)
    schema = getattr(controller, "session_schema", None)
    df = getattr(ds, "dataframe", None)
    schema_roles = dict(getattr(schema, "roles", None) or {})
    target = (schema.target() if schema and hasattr(schema, "target") else None) or getattr(ds, "target_column", None)
    col_names = [str(c) for c in df.columns] if df is not None and hasattr(df, "columns") else []
    roles = [_resolve_col_role(name, schema_roles, target) for name in col_names]
    has_target = bool(target)
    n_feat = sum(1 for r in roles if r == "feature") if roles else max(0, cols - (1 if has_target else 0))
    return ds_name, rows, cols, str(target or "unset"), has_target, n_feat, roles


def _resolve_col_role(name: str, schema_roles: dict[str, str], target: str | None) -> str:
    if target and name == target:
        return "target"
    return schema_roles.get(name, "feature")


def _read_prepare_steps(pages: dict) -> int:
    prepare = pages.get("prepare")
    pipeline = getattr(prepare, "pipeline", None)
    steps = getattr(pipeline, "steps", None)
    return len(steps) if isinstance(steps, list) else 0


def _read_api_running(pages: dict) -> bool:
    models_page = pages.get("models")
    if models_page is None or getattr(models_page, "_serve_process", None) is None:
        return False
    try:
        from PyQt6.QtCore import QProcess
        from ml_studio.gui.pages.models_serve import is_server_running

        proc = getattr(models_page, "_serve_process", None)
        return isinstance(proc, QProcess) and bool(is_server_running(models_page))
    except Exception:
        return False


def _safe_list_models(controller) -> list[Any]:
    try:
        res = controller.registry.list_models()
        return list(res) if isinstance(res, (list, tuple)) else []
    except Exception:
        return []


def _extract_runs(pages: dict) -> list[HomeRunSummary]:
    eval_page = pages.get("evaluate")
    raw_runs = eval_page.get_runs() if eval_page and hasattr(eval_page, "get_runs") else []
    if not isinstance(raw_runs, list):
        return []
    return [_summarize_run(run) for run in raw_runs]


def _summarize_run(run) -> HomeRunSummary:
    task = str(getattr(run, "task", "") or "")
    metrics = dict(getattr(run, "metrics", None) or {})
    key, label, val = _primary_metric(task, metrics)
    verdict = getattr(run, "verdict", None) or metrics.get("verdict") or {}
    v_level = str(verdict.get("level") or "").strip().lower()
    v_display = v_level.capitalize() if v_level else ""
    v_token = _verdict_token(v_level, val)
    ts = getattr(run, "timestamp", None)
    ts_str = ts.strftime("%H:%M:%S") if hasattr(ts, "strftime") else "—"
    cv = getattr(run, "cv_mean", None)
    cv_val = float(cv) if isinstance(cv, (int, float)) and not math.isnan(cv) else None
    return HomeRunSummary(
        model_name=str(getattr(run, "model_name", "Model") or "Model"),
        task_label=task.replace("_", " ").capitalize() or "Model",
        primary_key=key,
        primary_label=label,
        primary_value=val,
        score_fraction=_score_fraction(key, val),
        cv_mean=cv_val,
        verdict_level=v_display,
        verdict_token=v_token,
        timestamp_str=ts_str,
        duration_sec=float(getattr(run, "duration_sec", 0.0) or 0.0),
        top_metrics=_pick_top_metrics(task, metrics),
    )


def _primary_metric(task: str, metrics: dict[str, Any]) -> tuple[str, str, float | None]:
    prefs = {
        "REGRESSION": [("r2", "R²")],
        "TIME_SERIES": [("r2", "R²")],
        "CLASSIFICATION": [("f1", "F1"), ("accuracy", "Accuracy")],
        "CLUSTERING": [("silhouette", "Silhouette")],
        "ANOMALY_DETECTION": [("anomaly_rate", "Anomaly")],
    }.get(task, [("r2", "R²"), ("f1", "F1"), ("accuracy", "Accuracy")])
    for key, label in prefs:
        raw = metrics.get(key)
        if isinstance(raw, (int, float)) and not math.isnan(raw):
            return key, label, float(raw)
    return "", "Score", None


def _score_fraction(key: str, val: float | None) -> float:
    if val is None:
        return 0.0
    if key == "silhouette":
        return max(0.0, min(1.0, (val + 1.0) / 2.0))
    return max(0.0, min(1.0, val))


def _verdict_token(level: str, val: float | None) -> str:
    if level == "good":
        return "primary"
    if level == "fair":
        return "warning"
    if level in ("weak", "unreliable"):
        return "danger"
    if val is not None and val < 0:
        return "danger"
    return "text_muted"


def _pick_top_metrics(task: str, metrics: dict[str, Any]) -> list[tuple[str, str]]:
    order = {
        "REGRESSION": ["r2", "mae", "rmse", "median_ae"],
        "TIME_SERIES": ["r2", "mae", "rmse", "smape"],
        "CLASSIFICATION": ["accuracy", "f1", "precision", "recall"],
        "CLUSTERING": ["silhouette", "davies_bouldin", "n_clusters"],
        "ANOMALY_DETECTION": ["anomaly_rate", "n_anomalies"],
    }.get(task, ["r2", "mae", "rmse", "accuracy", "f1"])
    picked: list[tuple[str, str]] = []
    seen = set()
    for key in order + list(metrics.keys()):
        if key in seen or key in ("confusion_matrix", "cluster_profile", "per_class", "verdict"):
            continue
        val = metrics.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or math.isnan(val):
            continue
        seen.add(key)
        picked.append((key, f"{int(val)}" if isinstance(val, int) and key.startswith("n_") else f"{val:.4f}"))
        if len(picked) == 4:
            break
    return picked


def _format_latest_model(models: list[Any], runs: list[HomeRunSummary]) -> str:
    if models:
        latest = models[0]
        name = getattr(latest, "name", "Model")
        ver = getattr(latest, "version", 1) or 1
        return f"{name} v{ver}"
    if runs:
        return f"{runs[0].model_name} v1"
    return "No model registered"


def _format_models_summary(models: list[Any], api_running: bool) -> str:
    n = len(models)
    state = "running" if api_running else "stopped"
    if n == 0:
        return f"No registered models yet. Local API is {state}."
    active = sum(1 for m in models if "archived" not in (getattr(m, "tags", None) or []))
    if n == 2 and active == 2:
        prefix = "2 registered models, both active."
    elif n == active:
        prefix = f"{n} registered model{'s' if n != 1 else ''}, active."
    else:
        prefix = f"{n} registered model{'s' if n != 1 else ''}, {active} active."
    return f"{prefix} Local API is {state}."
