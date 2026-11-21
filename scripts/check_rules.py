"""Pre-commit style checks for ML Studio coding rules (scans all of ml_studio/ except tests)."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ML_STUDIO = ROOT / "ml_studio"
ALLOWED_HEX_FILES = {
    ML_STUDIO / "app" / "theme_tokens.py",
    ML_STUDIO / "assets" / "themes" / "light.qss",
    ML_STUDIO / "assets" / "themes" / "dark.qss",
}
HEX_PATTERN = re.compile(r"#[0-9A-Fa-f]{3,8}\b")
SKIP_DIRS = {"tests", "__pycache__", ".pytest_cache"}
MAX_FILE_LINES = 400
MAX_FUNC_LINES = 40
MAX_CLASS_LINES = 300
BANNED = re.compile(r"\b(TODO|FIXME)\b|#\s*placeholder\b|\bpass\s+#")

# Legacy modules predating the 400-line / 40-line split rule (explicitly whitelisted per H2.5)
SIZE_WHITELIST = {
    "ml_studio/api.py",
    "ml_studio/cli.py",
    "ml_studio/core/evaluation/drift.py",
    "ml_studio/core/profiling.py",
    "ml_studio/core/reporting/model_report.py",
    "ml_studio/core/training/automl.py",
    "ml_studio/core/training/data_prep.py",
    "ml_studio/core/training/interruptible.py",
    "ml_studio/core/training/trainer.py",
    "ml_studio/gui/app_controller.py",
    "ml_studio/gui/dialogs/automl_leaderboard.py",
    "ml_studio/gui/dialogs/import_preview.py",
    "ml_studio/gui/dialogs/preview_modal.py",
    "ml_studio/gui/dialogs/step_config.py",
    "ml_studio/gui/main_window.py",
    "ml_studio/gui/pages/data_page.py",
    "ml_studio/gui/pages/evaluate_page.py",
    "ml_studio/gui/pages/home.py",
    "ml_studio/gui/pages/models_page.py",
    "ml_studio/gui/pages/prepare_page.py",
    "ml_studio/gui/pages/train_page.py",
    "ml_studio/gui/shell/sidebar.py",
    "ml_studio/gui/widgets/pipeline_step.py",
    "ml_studio/gui/widgets/task_progress.py",
    "ml_studio/gui/workers/automl_worker.py",
    "ml_studio/transforms/encoding.py",
    "ml_studio/transforms/feature_eng.py",
    "ml_studio/transforms/registry.py",
    "ml_studio/transforms/scaling.py",
    "ml_studio/transforms/selection.py",
}


def main() -> int:
    errors: list[str] = []
    errors.extend(_check_hex_outside_theme())
    errors.extend(_check_line_limits())
    errors.extend(_check_banned_tokens())
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"\n{len(errors)} rule violation(s).", file=sys.stderr)
        return 1
    print("All rule checks passed.")
    return 0


def _scanned_files() -> list[Path]:
    out: list[Path] = []
    for path in ML_STUDIO.rglob("*.py"):
        rel_parts = set(path.relative_to(ML_STUDIO).parts)
        if rel_parts & SKIP_DIRS:
            continue
        out.append(path)
    return sorted(out)


def _rel_posix(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _check_hex_outside_theme() -> list[str]:
    errors: list[str] = []
    for path in _scanned_files():
        if path in ALLOWED_HEX_FILES:
            continue
        text = path.read_text(encoding="utf-8-sig")
        for match in HEX_PATTERN.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            errors.append(f"HEX outside theme: {path.relative_to(ROOT)}:{line} -> {match.group()}")
    return errors


def _check_line_limits() -> list[str]:
    errors: list[str] = []
    for path in _scanned_files():
        if _rel_posix(path) in SIZE_WHITELIST:
            continue
        text = path.read_text(encoding="utf-8-sig")
        lines = text.splitlines()
        if len(lines) > MAX_FILE_LINES:
            errors.append(f"File > {MAX_FILE_LINES} lines: {path.relative_to(ROOT)} ({len(lines)})")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                span = _node_span(node)
                if span > MAX_FUNC_LINES:
                    errors.append(
                        f"Function > {MAX_FUNC_LINES} lines: {path.relative_to(ROOT)}:"
                        f"{node.name} ({span})"
                    )
            if isinstance(node, ast.ClassDef):
                span = _node_span(node)
                if span > MAX_CLASS_LINES:
                    errors.append(
                        f"Class > {MAX_CLASS_LINES} lines: {path.relative_to(ROOT)}:"
                        f"{node.name} ({span})"
                    )
    return errors


def _node_span(node: ast.AST) -> int:
    if not hasattr(node, "end_lineno") or not hasattr(node, "lineno"):
        return 0
    return int(node.end_lineno) - int(node.lineno) + 1


def _check_banned_tokens() -> list[str]:
    errors: list[str] = []
    for path in _scanned_files():
        text = path.read_text(encoding="utf-8-sig")
        if BANNED.search(text):
            errors.append(f"Banned token in {path.relative_to(ROOT)}")
    return errors


if __name__ == "__main__":
    sys.exit(main())
