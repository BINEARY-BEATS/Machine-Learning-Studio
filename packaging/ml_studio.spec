# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build specification for Machine Learning Studio."""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ml_studio
from ml_studio.core.serving.export_api import _VENDORED_FILES

VERSION = ml_studio.__version__
ICON_PATH = ROOT / "ml_studio" / "assets" / "icons" / "app_icon.ico"
VERSION_FILE = ROOT / "packaging" / "file_version_info.txt"

if not ICON_PATH.exists():
    raise FileNotFoundError(f"Missing application icon: {ICON_PATH}")

datas = [
    (str(ROOT / "ml_studio" / "assets"), "ml_studio/assets"),
    (str(ROOT / "ml_studio" / "core" / "serving" / "templates"), "ml_studio/core/serving/templates"),
    (str(ROOT / "ml_studio" / "transforms"), "ml_studio/transforms"),
    (str(ROOT / "recipes"), "recipes"),
    (str(ROOT / "examples"), "examples"),
    (str(ROOT / "data"), "data"),
]

# Keep source .py files needed by export_api._vendor_minimal_runtime available inside _MEIPASS
for rel_py in _VENDORED_FILES:
    src_py = ROOT / "ml_studio" / rel_py
    if src_py.exists():
        dst_dir = str((Path("ml_studio") / rel_py).parent).replace("\\", "/")
        datas.append((str(src_py), dst_dir))

binaries = []
hiddenimports = [
    "ml_studio.main",
    "pandas",
    "pyarrow",
    "pyarrow.parquet",
    "sqlalchemy",
    "yaml",
    "pyqtgraph",
    "PIL",
    "keyring",
    "keyring.backends.Windows",
    "win32ctypes",
    "httpx",
    "chardet",
    "openpyxl",
    "fsspec",
]

for _sub_pkg in (
    "sklearn",
    "scipy",
    "statsmodels",
    "fastapi",
    "uvicorn",
    "starlette",
    "pydantic",
    "anyio",
    "optuna",
    "imblearn",
    "matplotlib",
):
    try:
        hiddenimports += collect_submodules(_sub_pkg)
    except Exception:
        pass

for _pkg in ("xgboost", "lightgbm", "shap", "reportlab", "qrcode", "holidays", "pydantic_core"):
    try:
        _d, _b, _h = collect_all(_pkg)
        datas += _d
        binaries += _b
        hiddenimports += _h
    except Exception:
        pass

try:
    import xgboost as _xgb
    _xgb_lib = Path(_xgb.__file__).resolve().parent / "lib"
    if _xgb_lib.exists():
        for _dll in _xgb_lib.glob("*.dll"):
            binaries.append((str(_dll), "xgboost/lib"))
except Exception:
    pass

a = Analysis(
    [str(ROOT / "ml_studio" / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "_tkinter", "pytest", "pytest_qt", "IPython", "notebook", "jupyter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MLStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ICON_PATH),
    version=str(VERSION_FILE) if VERSION_FILE.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=f"MLStudio-{VERSION}",
)
