# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build specification for Machine Learning Studio."""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ml_studio

VERSION = ml_studio.__version__
ICON_PATH = ROOT / "assets" / "icons" / "ai.ico"

datas = [
    (str(ROOT / "ml_studio" / "assets"), "ml_studio/assets"),
    (str(ROOT / "ml_studio" / "core" / "serving" / "templates"), "ml_studio/core/serving/templates"),
    (str(ROOT / "recipes"), "recipes"),
    (str(ROOT / "examples"), "examples"),
    (str(ROOT / "data" / "california_housing.csv"), "data"),
]
binaries = []

hiddenimports = [
    "sklearn",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "sklearn.tree",
    "sklearn.neighbors",
    "sklearn.svm",
    "sklearn.cluster",
    "sklearn.mixture",
    "sklearn.naive_bayes",
    "sklearn.neural_network",
    "scipy",
    "scipy.stats",
    "scipy.special",
    "pandas",
    "pyarrow",
    "pyarrow.parquet",
    "statsmodels",
    "sqlalchemy",
    "yaml",
    "pyqtgraph",
]

for _pkg in ("xgboost", "lightgbm"):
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
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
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
    upx=True,
    console=False,
    icon=str(ICON_PATH) if ICON_PATH.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=f"MLStudio-{VERSION}",
)
