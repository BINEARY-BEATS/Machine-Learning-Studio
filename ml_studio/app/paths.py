"""Centralized path resolution for source and frozen PyInstaller distributions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

IS_FROZEN = bool(getattr(sys, "frozen", False))
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))

ASSETS_DIR = PACKAGE_ROOT / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
FONTS_DIR = ASSETS_DIR / "fonts"
THEMES_DIR = ASSETS_DIR / "themes"
QSS_DIR = ASSETS_DIR / "qss"
APP_ICON_ICO = ICONS_DIR / "app_icon.ico"
APP_ICON_PNG = ICONS_DIR / "app_icon.png"

RECIPES_DIR = BUNDLE_ROOT / "recipes"
EXAMPLES_DIR = BUNDLE_ROOT / "examples"
DATA_DIR = BUNDLE_ROOT / "data"

RUNTIME_ROOT = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "MLStudio"
    if IS_FROZEN
    else PROJECT_ROOT
)
LOGS_DIR = RUNTIME_ROOT / "logs"
DEFAULT_PROJECTS_DIR = Path.home() / "MLStudioProjects"


def ensure_runtime_dirs() -> None:
    """Create runtime directories if they do not exist."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
