# Machine Learning Studio — Roadmap & Completed Milestones

This roadmap tracks the transformation of Machine Learning Studio into a **trustworthy local tabular ML and time-series forecasting workstation** with standalone API export. Detailed per-branch engineering logs live in [docs/PROGRESS.md](docs/PROGRESS.md) and task specifications in [docs/CURSOR_PLAN.md](docs/CURSOR_PLAN.md).

---

## Milestone Status Summary

| Phase | ID | Milestone | Status |
|-------|----|-----------|--------|
| **Phase 1 — Bug Fixes** | `B1` | Prevent preprocessing leakage into test/CV folds + row alignment | **Done** |
| **Phase 1 — Bug Fixes** | `B2` | `AutoEncode`, target label decoding, and `feature_schema` | **Done** |
| **Phase 1 — Bug Fixes** | `B3` | Schema-driven typed Predict page inputs & batch preflight | **Done** |
| **Phase 1 — Bug Fixes** | `B4` | DBSCAN / unsupervised helpers & noise-aware clustering metrics | **Done** |
| **Phase 1 — Bug Fixes** | `B5` | Positional Data table sort/filter + vectorized 1M-row filter | **Done** |
| **Phase 1 — Bug Fixes** | `B6` | Delimiter sniffing (CSV/TSV/semicolon), Excel sheets, SQLite tables, universal preview | **Done** |
| **Phase 1 — Bug Fixes** | `B7` | Safe JSON pipeline serialization & parametrized transform round-trip tests | **Done** |
| **Phase 1 — Bug Fixes** | `B8` | Verified bug-fix bundle (profile zeros, top values, theme QSS tokens, stat cards) | **Done** |
| **Phase 2 — Trust Features** | `F1` | ROC-AUC, evaluation curves (`curves.py`), and PyQtGraph charts | **Done** |
| **Phase 2 — Trust Features** | `F2` | Honest model verdict (`verdict.py`) & Save-anyway quality gate | **Done** |
| **Phase 2 — Trust Features** | `F3` | Durable experiment store & per-project model registry | **Done** |
| **Phase 2 — Trust Features** | `F4` | Real column roles (`id`, `group`, `weight`, `time_index`, `drop`) | **Done** |
| **Phase 2 — Trust Features** | `F5` | Multi-page A4 ReportLab PDF model report | **Done** |
| **Phase 2 — Trust Features** | `F6` | Leak-free AutoML leaderboard in the GUI | **Done** |
| **Phase 3 — Forecasting** | `TS1` | `LagFeatures`, shifted `RollingStats`, `CalendarFeatures`, `HolidayFlags`, chronological CV | **Done** |
| **Phase 3 — Forecasting** | `TS2` | Walk-forward `backtest`, recursive `Forecaster`, and $\sqrt{\text{step}}$ prediction intervals | **Done** |
| **Phase 3 — Forecasting** | `TS3` | Forecast GUI (`TrainPage`, `EvaluatePage` Backtest tab, `PredictPage` Forecast tab) + `examples/sales_demo.csv` | **Done** |
| **Phase 4 — Drift Monitoring** | `D1` | Train-time `reference_stats` + `compute_drift` (PSI, KS, Chi², schema issues) | **Done** |
| **Phase 4 — Drift Monitoring** | `D2` | `PredictPage` Drift tab with status chips, PSI & histogram overlay charts, retrain card, CSV+PDF export | **Done** |
| **Phase 5 — Export as API** | `A1` | Standalone FastAPI microservice exporter (`export_service`) + PyQt6-free vendored runtime + `top_factors` | **Done** |
| **Phase 5 — Export as API** | `A2` | `ModelsPage` local server (`QProcess` uvicorn), LAN toggle, and mobile QR code | **Done** |
| **Phase 6 — Mobile App** | `M1–M7` | Flutter companion app (`ml_studio_mobile`) consuming `/health`, `/schema`, `/predict`, `/forecast` | Planned (separate mobile repo/directory) |
| **Phase 7 — AI Explainer** | `E1` | Opt-in aggregate-only plain-language explainer (`OllamaProvider` / `AnthropicProvider`) | **Done** |
| **Phase 8 — Hardening** | `H1` | Security: URL password masking, SHA-256 pickle manifest, zip-slip guard, SQLite table whitelist | **Done** |
| **Phase 8 — Hardening** | `H2` | Unified `pyproject.toml`, full-repo `scripts/check_rules.py`, pre-commit, GitHub Actions CI | **Done** |
| **Phase 8 — Hardening** | `H3` | PyInstaller spec (`packaging/ml_studio.spec`), release workflow, `--selftest`, README & ROADMAP | **Done** |
| **Phase 8 — Hardening** | `H4` | Codebase cleanup (BOM removal, legacy QSS/theme dedup, `ProfileCache` wiring, normal imports) | **In Progress / Done** |
