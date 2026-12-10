"""Tests for frozen bundle path resolution, multi-resolution ICO icons, and packaging specs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from ml_studio.app.icon_provider import load_app_icon
from ml_studio.app.paths import APP_ICON_ICO, APP_ICON_PNG, EXAMPLES_DIR, PROJECT_ROOT, RECIPES_DIR
from ml_studio.core.serving.export_api import _VENDORED_FILES


def test_app_icon_assets_and_multi_resolution_ico(qapp):
    assert APP_ICON_PNG.exists()
    assert APP_ICON_ICO.exists()
    with Image.open(APP_ICON_ICO) as ico:
        sizes = ico.info.get("sizes") or set()
        assert (16, 16) in sizes
        assert (32, 32) in sizes
        assert (48, 48) in sizes
        assert (256, 256) in sizes
    qicon = load_app_icon()
    assert not qicon.isNull()
    assert not qicon.pixmap(32, 32).isNull()


def test_bundled_data_recipes_and_vendored_api_files_exist():
    assert RECIPES_DIR.exists() and any(RECIPES_DIR.glob("*.yaml"))
    assert EXAMPLES_DIR.exists()
    for rel_py in _VENDORED_FILES:
        assert (PROJECT_ROOT / "ml_studio" / rel_py).exists(), f"Missing {rel_py}"
    assert (PROJECT_ROOT / "packaging" / "ml_studio.spec").exists()
    assert (PROJECT_ROOT / "packaging" / "ml_studio.iss").exists()
    assert (PROJECT_ROOT / "packaging" / "wizard_banner.bmp").exists()
    assert (PROJECT_ROOT / "packaging" / "wizard_small.bmp").exists()
    assert (PROJECT_ROOT / "scripts" / "build_release.ps1").exists()


def test_startup_project_path_resolution(tmp_path):
    from ml_studio.main import _startup_project_path

    proj = tmp_path / "demo.mlstudio"
    proj.write_bytes(b"zip")
    other = tmp_path / "notes.txt"
    other.write_text("hi", encoding="utf-8")

    assert _startup_project_path(["--selftest"]) is None
    assert _startup_project_path([str(other)]) is None
    assert _startup_project_path([str(proj)]) == proj
    assert _startup_project_path([str(tmp_path / "missing.mlstudio")]) is None
