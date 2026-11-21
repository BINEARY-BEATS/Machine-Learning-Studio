# Machine Learning Studio

![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)
![Framework](https://img.shields.io/badge/Framework-PyQt6-green.svg)

**Trustworthy, local machine learning and time-series forecasting for spreadsheet users and data scientists** — with zero data leakage, honest baseline verdicts, recursive multi-step forecasting, drift monitoring, and one-click FastAPI + mobile QR export.

![Machine Learning Studio Desktop](app_running.png)

---

## Problem Statement

Most AutoML desktop tools and notebook scripts quietly leak test/validation rows into preprocessing (imputers, scalers, encoders), lose categorical label mappings at inference time, or shuffle time-series data so the future leaks into training. **Machine Learning Studio** enforces a strict scientific contract:

1. **Split raw data first**: Every preprocessing transform, `AutoEncode` step, and target encoder is fitted on the training split (or per-fold CV training split) only.
2. **Frozen `InferencePipeline` artifact**: Bundles the fitted preprocessing pipeline, feature schema, target classes, training reference distributions (`reference_stats`), forecast history tail, and SHA-256 integrity manifest into a single portable artifact.
3. **Honest Model Verdict**: Automatically compares every model against a `Dummy` baseline and flags overfitting gaps, suspicious perfection / target leakage, class imbalance, small-data risks, and CV instability.

---

## Product Tour & Screenshots

| Page | Capabilities | Preview |
|------|--------------|---------|
| **Data** | Delimiter-sniffed CSV/TSV, Excel sheets, SQLite tables, Parquet/Feather/ORC/JSONL preview; vectorized 1M-row filter/sort; async profiling & top values | ![Data & Shell](app_running.png) |
| **Prepare** | Visual preprocessing pipeline, column roles (`feature`, `target`, `id`, `group`, `weight`, `time_index`, `drop`), YAML recipes (`standard_tabular`, `numeric_only`, `timeseries_ready`) | ![Prepare](ml_studio/assets/icons/Screenshot.png) |
| **Train** | 5-step wizard (`Task` → `Data` → `Model` → `Tune` → `Run`), leak-free AutoML leaderboard (cheapest-first), Optuna & Grid Search, chronological & group-aware splits | ![Train](app_running.png) |
| **Evaluate** | Honest `VerdictBanner`, PyQtGraph ROC / PR / Confusion Matrix / Parity / Residual / Feature Importance charts, walk-forward **Backtest** tab, ReportLab A4 **PDF Model Report**, optional aggregate-only AI explanation | ![Evaluate](app_running.png) |
| **Predict & Forecast** | Schema-validated single inputs, preflighted batch prediction, recursive multi-step **Forecast** tab with 80% empirical prediction intervals, **Drift** tab (PSI, KS / Chi² p-values, histogram overlay, CSV+PDF export) | ![Predict](app_running.png) |
| **Models & API** | Per-project model registry, **Export as API** (standalone PyQt6-free FastAPI microservice + Dockerfile), **Serve locally** (`QProcess` + live logs), and mobile **QR code** (`{"url","key","name"}`) | ![Models](app_running.png) |

> To record a 60-second demo GIF: run `python main.py`, import `examples/sales_demo.csv`, set `date` → `time_index` and `sales` → `target`, apply the `timeseries_ready` recipe, train `Ridge`, inspect the **Backtest** chart + **Export report (PDF)**, then click **Serve locally** on the **Models** page to display the mobile QR code.

---

## Installation

Requires **Python 3.10+**.

```bash
git clone https://github.com/BINEARY-BEATS/Machine-Learning-Studio.git
cd Machine-Learning-Studio
python -m venv venv
venv\Scripts\activate          # Windows (or: source venv/bin/activate on Linux/macOS)
pip install -e ".[all,dev]"
```

Optional dependency groups in `pyproject.toml`:
- `ml`: `xgboost`, `lightgbm`, `optuna`, `shap`, `imbalanced-learn`, `holidays`
- `io`: `openpyxl`, `fsspec`, `s3fs`, `gcsfs`, `chardet`
- `serve`: `fastapi`, `uvicorn`, `httpx`, `qrcode`
- `report`: `reportlab`, `matplotlib`
- `dev`: `pytest`, `pytest-cov`, `pytest-qt`, `ruff`, `pre-commit`

---

## Quickstart with `examples/sales_demo.csv`

```bash
# 1. Regenerate the 730-day retail sales demo dataset (optional)
python scripts/make_demo_data.py

# 2. Run the headless offscreen self-test (imports sales_demo.csv and trains a model)
python -m ml_studio.main --selftest

# 3. Launch the desktop studio
python main.py
```

---

## Architecture

```mermaid
flowchart LR
  GUI["ml_studio/gui (PyQt6 Pages, Widgets, Workers)"] --> CORE["ml_studio/core (Trainer, Forecast, Drift, Serving, Security)"]
  CORE --> TRANSFORMS["ml_studio/transforms (Leak-Free BaseTransform Registry)"]
  CORE --> ARTIFACT["InferencePipeline (pipeline.joblib + metadata.json + schema.json)"]
  ARTIFACT --> FASTAPI["Exported FastAPI Service (/health, /schema, /predict, /forecast)"]
```

- **Strict layer boundary**: `gui/` and `app/` import `core/`; `core/` never imports `PyQt6`.
- **Background workers**: Heavy tasks (`DatasetLoadWorker`, `ProfilingWorker`, `TrainingWorker`, `AutoMLWorker`, `BatchPredictWorker`, `ForecastWorker`, `DriftWorker`, `ReportWorker`, `ExplainerWorker`) run off the UI thread.

---

## Honest Limitations

- **Tabular & time-series focus**: Designed for structured tabular datasets (up to ~1M rows in-memory) and univariate/exogenous time-series forecasting. Deep learning, raw image/audio/video training, and distributed multi-node clusters are out of scope.
- **Pickle trust boundary**: Trained estimators use `joblib` (`pickle`) protected by a SHA-256 manifest in `metadata.json`. Only open `.mlstudio` archives and model artifacts from sources you trust.
- **Custom Python transform**: Hidden from the GUI picker by default for safety.

See [ROADMAP.md](ROADMAP.md) and [docs/PROGRESS.md](docs/PROGRESS.md) for the complete engineering status and roadmap.
