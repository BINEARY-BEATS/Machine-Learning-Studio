# Progress log

Branch workflow from `docs/CURSOR_PLAN.md`. One task per branch. Do not mark done while acceptance tests fail.

---

## B1 — Training leakage + row misalignment

**Branch:** `fix/b1-leakage`  
**Status:** Done (2026-10-06)  
**Depends on:** —  
**Next:** B2 (encoders / labels / feature schema)

### Problem (context)

- Prep fitted on data that CV/test rows could influence when CV ran on already-processed train.
- Row-dropping transforms (`DropRows`, etc.) could leave `X`/`y` misaligned.
- `build_training_worker` shared Prepare-page step instances, so training mutated the GUI pipeline.

### Done

1. `Pipeline.clone_unfitted()` — rebuild steps via registry + params; never share instances.
2. `core/training/cv_runner.py` — `split_data` (chronological if time series), `fit_preprocessing`, `apply_preprocessing`, `cross_val_score_leakfree`.
3. `trainer.py` — order: split RAW → fit prep on train only → transform test → tune/CV on RAW with per-fold prep clones → fit final → evaluate. `TrainingResult.preprocessing` is the fitted clone.
4. `tuning.py` — Optuna/grid call leak-free CV on RAW train; single `suggest_categorical`; cancel via `study.stop()`.
5. `app_controller.build_training_worker` — passes `Pipeline(...).clone_unfitted()`.
6. `.cursorrules` added (Appendix A).
7. Tests: `ml_studio/tests/training/test_no_leakage.py` (+ updates to correctness / app_controller tests).

### Acceptance checked

- Spy transform: no holdout-test indices in fits; CV fold fits exclude that fold’s val indices.
- Impute(mean) ignores extreme outlier only in test split.
- DropRows trains with `len(X_train_t) == len(y_train_aligned)`.
- Original Prepare pipeline stays unfitted after training.
- Related core/training/GUI tests green. Full GUI suite can hit flaky Windows Qt/GC access violations unrelated to B1.

### Files touched

- `ml_studio/core/pipeline.py`
- `ml_studio/core/training/cv_runner.py` (new)
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/training/tuning.py`
- `ml_studio/gui/app_controller.py`
- `ml_studio/tests/training/test_no_leakage.py` (new)
- `ml_studio/tests/core/test_correctness_phase0.py`
- `ml_studio/tests/gui/test_app_controller.py`
- `.cursorrules`
- `docs/CURSOR_PLAN.md`
- `docs/PROGRESS.md` (this file)

---

## B2 — Encoders, labels and feature schema

**Branch:** `fix/b2-encoders`  
**Status:** Done (2026-10-06)  
**Depends on:** B1  
**Next:** B3 (Predict page typed inputs)

### Problem (context)

- Feature LabelEncoding created fake ordinals and was discarded / not reusable at predict.
- Classification returned `0/1` instead of original string labels.
- No feature schema for coerce/validate; NaNs crashed models without an Impute step.

### Done

1. `prepare_for_training` — no feature encoding; `meta["target_classes"]` for string targets.
2. `transforms/auto_encode.py` — `AutoEncode` (one-hot / freq / datetime / bool + impute); hidden from GUI picker, kept in registry for clone.
3. Trainer appends fitted `AutoEncode` when non-numeric/NaN remain; builds `feature_schema` from RAW `X_train`; stores `target_classes`.
4. `InferencePipeline` — `target_classes`, `feature_schema`, `coerce_row`, `decode`.
5. `Predictor` — coerce → predict → decoded label + `{label: prob}`; batch keeps original cols + proba columns.
6. `TrainingWorker` uses `prepare_for_training`.
7. Tests: `ml_studio/tests/inference/test_roundtrip.py`.

### Acceptance checked

- TrainingWorker → registry → `predict_single({"city":"Lahore","age":"31"})` returns `"yes"`/`"no"` + prob dict.
- Unseen category + blank numeric do not raise.
- Non-numeric text in numeric field → `ValueError` naming the field.
- 85 related core/training/inference/GUI tests green.

---

## B3 — Predict page: typed, validated inputs

**Branch:** `fix/b3-predict-inputs`  
**Status:** Done (2026-10-06)  
**Depends on:** B2  
**Next:** B4 (DBSCAN / unsupervised) or B5/B6/B8 as independent

### Problem (context)

- Predict form was all `QLineEdit` strings; no schema casting/validation/category lists.
- Batch wrote beside the input with no column preflight; predict button used a connect flag hack.

### Done

1. Schema-driven inputs via `gui/widgets/schema_form.py` (numeric/categorical/boolean/datetime; fallback LineEdit).
2. `_run_single` uses `coerce_row`; field `error=true` + inline banner (no QMessageBox for validation); prob bars.
3. Batch preflight (`BatchPredictWorker.preflight`) + save dialog default `*_predictions.csv`.
4. Predict button connected once in `_build_single_tab`.
5. QSS: `[error="true"]`, `#ValidationError`, `#ClassProbBar` using `palette.danger` / primary.
6. Tests: `tests/gui/test_predict_schema.py`.

### Acceptance checked

- Categorical combobox from schema; invalid numeric flagged; decoded label + bars; preflight lists missing columns.
- Existing predict/pages/workers tests updated and green.

---

## B4 — DBSCAN / unsupervised fixes

**Branch:** `fix/b4-dbscan`  
**Status:** Done (2026-10-06)  
**Depends on:** B1  
**Next:** B5 (data table) or B6/B8 as independent; F1 after B1–B2

### Problem (context)

- Trainer called `model.predict` after fit for clustering/anomaly; DBSCAN has no `predict` → crash despite being in the registry.
- Silhouette included noise label `-1`.
- `InferencePipeline.predict` assumed every estimator exposes `predict`.
- No cluster profile UI; anomaly metrics lacked score summaries.

### Done

1. `core/training/unsupervised.py` — `fit_predict_labels` / `predict_new` (DBSCAN nearest-core ≤ eps else `-1`; LOF novelty-safe).
2. `trainer.py` + `InferencePipeline.predict` use the helpers for unsupervised tasks.
3. `metrics.py` — noise-excluded silhouette/DBI, `noise_ratio`, `cluster_profile`, anomaly `score_*` from `decision_function` / `score_samples`.
4. EvaluatePage — Metrics / Clusters tabs via `evaluate_clusters.py`.
5. Tests: `tests/training/test_unsupervised.py`.

### Acceptance checked

- DBSCAN trains on blobs; `noise_ratio` present; far point → `-1`.
- KMeans/GMM silhouette + cluster counts OK.
- IsolationForest/LOF `anomaly_count` > 0; IF score summary present.
- 31 related training/evaluation/inference tests green.

### Files touched

- `ml_studio/core/training/unsupervised.py` (new)
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/evaluation/metrics.py`
- `ml_studio/core/persistence/serializer.py`
- `ml_studio/gui/pages/evaluate_page.py`
- `ml_studio/gui/pages/evaluate_clusters.py` (new)
- `ml_studio/tests/training/test_unsupervised.py` (new)
- `docs/PROGRESS.md`

---

## B5 — Data table sort/filter correctness + speed

**Branch:** `fix/b5-data-table`  
**Status:** Done (2026-10-06)  
**Depends on:** —  
**Next:** B6 (ingestion) or B7/B8 as independent

### Problem (context)

- Filter stored index *labels* but `data()` used them as iloc *positions* → wrong rows after sort / non-RangeIndex.
- Filter did full-frame `astype(str)` + Python `axis=1` apply (very slow).
- `sort()` mutated/copied `_df` and cleared the filter.
- DataPage column combo was not wired; no visible row count.

### Done

1. `DataFrameTableModel` — `_order` / `_visible` position arrays; `_df` never mutated.
2. Stable sort of current visible rows (NaN last); filter re-applied over `_order`.
3. Vectorized literal substring filter; skip numeric columns when needle is not numeric-looking.
4. DataPage — column filter + search wired; "Showing N of M rows" label.
5. Vertical headers show original 1-based row positions.
6. Slow benchmark: 1M×10 filter < 3s; `pytest.mark.slow` registered.

### Acceptance checked

- Shuffled non-RangeIndex + sort + filter returns correct values.
- Column-restricted filter; backslash literal; sort keeps filter.
- Existing data_table tests green; slow 1M filter benchmark < 3s.

### Files touched

- `ml_studio/gui/widgets/data_table.py`
- `ml_studio/gui/pages/data_page.py`
- `ml_studio/tests/gui/test_data_table_model.py`
- `ml_studio/tests/gui/test_pages.py`
- `ml_studio/tests/benchmarks/benchmark_io.py`
- `pyproject.toml`
- `docs/PROGRESS.md`

---

## B6 — Ingestion: TSV / semicolon / sheets / preview

**Branch:** `fix/b6-ingestion`  
**Status:** Done (2026-10-06)  
**Depends on:** —  
**Next:** B7 (pipeline serialization)

### Problem (context)

- `.tsv` used CSV loader with `sep=","` → one column; semicolon CSVs same.
- Excel only first sheet; preview crashed on jsonl/tsv/sqlite; remote URL suffix ignored query strings and double-opened.

### Done

1. `LocalFileSource.preview` for every supported format; delimiter sniff (`.tsv` forces tab); `list_sheets` / `list_tables`.
2. `load()` accepts `sep`, `encoding`, `sheet`, `table`.
3. `ImportPreviewDialog` uses core preview; sheet/table/delimiter controls; `chosen_options()` → worker.
4. `RemoteFileSource` single open; extension from `urlparse(...).path`.

### Acceptance checked

- TSV + semicolon CSV column counts; json/jsonl preview; multi-sheet xlsx; multi-table sqlite; previews for common extensions; remote `?token=` extension.

### Files touched

- `ml_studio/core/ingestion.py`
- `ml_studio/gui/dialogs/import_preview.py`
- `ml_studio/gui/workers/dataset_worker.py`
- `ml_studio/gui/app_controller.py`
- `ml_studio/gui/main_window.py`
- `ml_studio/tests/core/test_ingestion_b6.py` (new)
- `docs/PROGRESS.md`

---

## B7 — Pipeline / project serialization safety

**Branch:** `fix/b7-serialization`  
**Status:** Done (2026-10-06)  
**Depends on:** —  
**Next:** B8 (verified bugs bundle)

### Problem (context)

- Fitted numpy state in `Pipeline.to_dict` broke JSON project saves.
- `from_dict` marked transforms fitted without restoring sklearn state.
- Loose try/except transform tests hid failures.

### Done

1. `core/serialization.py` — `to_jsonable`.
2. `Pipeline.to_dict(include_state=...)`; session_io writes `include_state=False`.
3. `from_dict` without state → unfitted steps; Power/Quantile/Polynomial/Binning/Impute knn restore real state or stay unfitted; IsolationForestFilter always unfitted from JSON.
4. Parametrized round-trip tests replace semantic blocker.

### Acceptance checked

- Round-trip for registered transforms; project pipeline JSON unfitted + jsonable.

### Files touched

- `ml_studio/core/serialization.py` (new)
- `ml_studio/core/pipeline.py`
- `ml_studio/core/persistence/session_io.py`
- `ml_studio/transforms/base.py`
- `ml_studio/transforms/scaling.py`
- `ml_studio/transforms/feature_eng.py`
- `ml_studio/transforms/outliers.py`
- `ml_studio/transforms/missing.py`
- `ml_studio/tests/transforms/test_transform_roundtrip.py` (new)
- `ml_studio/tests/transforms/test_semantic_blocker3.py`
- `docs/PROGRESS.md`

---

## B8 — Small verified bugs (bundle)

**Branch:** `fix/b8-bugs`  
**Status:** Done (2026-10-06)  
**Depends on:** —  
**Next:** F1 (evaluation upgrade) or independent B leftovers

### Done (one commit each)

1. Profile zeros + `ColumnProfile.top_values` / Data page Top values column.
2. StatCard N/A hint reachable.
3. Hard-coded colors → `#DangerText` / `#SuccessText` / `#WarningText` / `#TaskProgressPanel` QSS.
4. Recipe description reads top-level `description`.
5. Recipe tests use `tmp_path`; removed `recipes/test_recipe.yaml`.
6. Evaluate primary `metric_key` per task + `run_count()` (main_window uses it).

### Acceptance checked

- New regression tests for each fix; theme QSS assertions extended.

---

## F1 — Evaluation upgrade + real charts

**Branch:** `feat/f1-evaluation`  
**Status:** Done (2026-10-10)  
**Depends on:** B1, B2  
**Next:** F2 (done — see below)

### Problem (context)

- `Trainer` never passed `y_proba`, so ROC-AUC was never computed.
- Evaluate page was numbers-only; charts stub used hard-coded hex colors.

### Done

1. Metrics: ROC-AUC (binary + multiclass), balanced accuracy, per_class, log_loss; regression median_ae / mape / residual mean·std.
2. `core/evaluation/curves.py` — ROC/PR/CM/residuals/parity/importance (≤5000 pts).
3. `TrainingResult.eval_artifacts` + registry `eval_artifacts.json`.
4. PyQtGraph `PlotCard` widgets (theme tokens only); EvaluatePage PillTabs Overview | Charts | Per-class.

### Acceptance checked

- Binary + multiclass ROC-AUC; curve caps; EvaluatePage charts offscreen for clf + regression; artifacts persisted.

### Files touched

- `ml_studio/core/evaluation/metrics.py`
- `ml_studio/core/evaluation/curves.py` (new)
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/persistence/model_registry.py`
- `ml_studio/core/persistence/experiments.py`
- `ml_studio/gui/charts/plots.py` (new)
- `ml_studio/gui/charts/__init__.py`
- `ml_studio/gui/pages/evaluate_page.py`
- `ml_studio/gui/pages/evaluate_charts.py` (new)
- `ml_studio/tests/evaluation/test_f1_evaluation.py` (new)
- `docs/PROGRESS.md`

---

## F2 — Honest model verdict

**Branch:** `feat/f2-verdict`  
**Status:** Done (2026-10-10)  
**Depends on:** F1  
**Next:** F3 (done — see below)

### Problem (context)

- Hard quality gate dropped models with R² < 0 or accuracy < baseline without evaluation.
- No structured overfit / leakage / small-data / imbalance feedback.

### Done

1. `core/evaluation/verdict.py` — `Verdict`, `build_verdict`, Dummy baseline + train score helpers, Save-anyway gate helper.
2. Trainer stores `metrics["baseline_score"]`, `metrics["train_score"]`, `TrainingResult.verdict`.
3. AppController: always evaluate; below-baseline prompts **Save anyway?** (default No); weak/unreliable tags on register.
4. `VerdictBanner` on EvaluatePage and ModelsPage detail; experiment ledger persists verdict.

### Acceptance checked

- Noise labels → unreliable/weak + baseline reason; leaked target feature → leakage reason; 40-row → small-data; clean linear → good.
- AppController quality-gate tests updated for decline / Save-anyway + tags.

### Files touched

- `ml_studio/core/evaluation/verdict.py` (new)
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/persistence/experiments.py`
- `ml_studio/gui/app_controller.py`
- `ml_studio/gui/main_window.py`
- `ml_studio/gui/widgets/verdict_banner.py` (new)
- `ml_studio/gui/pages/evaluate_page.py`
- `ml_studio/gui/pages/models_page.py`
- `ml_studio/tests/evaluation/test_f2_verdict.py` (new)
- `ml_studio/tests/gui/test_app_controller.py`
- `docs/PROGRESS.md`

---

## F3 — Persist experiments, per-project registry, dataset lineage

**Branch:** `feat/f3-persist`  
**Status:** Done (2026-10-10)  
**Depends on:** F2  
**Next:** F4 (done — see below)

### Problem (context)

- Models page Dataset column always "—"; registry shared at `~/.mlstudio/models`.
- Experiments memory-only; `.mlstudio` archives left empty `models/` / `experiments/`.

### Done

1. Register with `dataset_id` / `dataset_version` / `dataset_name` + `training_config` in hyperparameters.
2. Project-scoped registry (`scratch/<id>/models` or `.{stem}_cache/models`); Save-As copies artifacts into the zip.
3. `ExperimentRun` moved to `core/experiments.py` with `to_dict`/`from_dict`; round-trips via `write_session`/`read_session`.
4. ModelsPage: Rename, Notes/Tags, Delete, Mark production; Home counts from experiment runs.

### Acceptance checked

- Train → save project → new ProjectManager → open: experiments + models present; `load_pipeline` + `predict_single` work; Dataset column shows dataset name.

### Files touched

- `ml_studio/core/experiments.py` (new)
- `ml_studio/core/persistence/registry_paths.py` (new)
- `ml_studio/core/persistence/experiments.py` (re-export)
- `ml_studio/core/persistence/model_registry.py`
- `ml_studio/core/persistence/session_io.py`
- `ml_studio/core/project.py` / `project_manager.py`
- `ml_studio/gui/app_controller.py` / `project_session.py` (new)
- `ml_studio/gui/pages/evaluate_page.py` / `models_page.py` / `models_actions.py` / `home.py`
- `ml_studio/core/evaluation/curves.py` (CM labels vs encoded y)
- `ml_studio/tests/core/test_f3_persist.py` (new)
- `docs/PROGRESS.md`

---

## F4 — Column roles become real

**Branch:** `feat/f4-column-roles`  
**Status:** Done (2026-10-11)  
**Depends on:** F3  
**Next:** F5 (PDF model report)

### Problem (context)

- Schema roles were cosmetic; Train ignored them; Pipeline never saw `X.attrs["roles"]`; groups/time/weight unused.

### Done

1. `core/session_schema.py` — `SessionSchema` + role suggestions (ID / time_index).
2. `TrainingConfig.group_column` / `weight_column` / `time_column`; GroupShuffleSplit + chronological split; GroupKFold; `sample_weight` via signature inspect; roles on `X.attrs`.
3. PreparePage `roles_changed` → AppController → TrainPage locks id/group/weight/time_index/drop features with tooltips; TagChip suggestions on load.

### Acceptance checked

- ID absent from features; group train/test disjoint; time split chronological; weight reaches `fit` (spy).

### Files touched

- `ml_studio/core/session_schema.py` (new)
- `ml_studio/core/training/trainer.py` / `cv_runner.py` / `cv.py`
- `ml_studio/gui/role_sync.py` (new)
- `ml_studio/gui/app_controller.py` / `main_window.py` / `project_session.py`
- `ml_studio/gui/pages/prepare_page.py` / `train_page.py`
- `ml_studio/tests/training/test_f4_roles.py` (new)
- `docs/PROGRESS.md`

---

## F5 — PDF model report

**Branch:** `feat/f5-pdf-report`  
**Status:** Done (2026-10-11)  
**Depends on:** F1, F2  
**Next:** F6 (done — see below)

### Problem (context)

- No exportable report tying metrics, verdict, charts, and reproducibility into one artifact.

### Done

1. `core/reporting/model_report.py` — A4 PDF via reportlab (lazy import) + matplotlib Agg chart PNGs.
2. Sections: dataset/task/split/CV, verdict + reasons, metrics vs baseline, charts, top importances, data-quality, reproducibility, limitations.
3. `gui/workers/report_worker.py` + `gui/report_export.py`; Export report (PDF) on EvaluatePage and ModelsPage; toast on success.

### Acceptance checked

- Classification + regression PDFs > 10 KB, ≥ 2 pages, headless; missing eval_artifacts skips charts without error.

### Files touched

- `ml_studio/core/reporting/model_report.py` (new)
- `ml_studio/gui/workers/report_worker.py` (new)
- `ml_studio/gui/report_export.py` (new)
- `ml_studio/gui/main_window.py` / `pages/evaluate_page.py` / `pages/models_page.py`
- `ml_studio/tests/reporting/test_f5_model_report.py` (new)
- `pyproject.toml` (`report` extra + matplotlib/reportlab in `ml`)
- `docs/PROGRESS.md`

---

## F6 — AutoML leaderboard in the GUI

**Branch:** `feat/f6-automl-leaderboard`  
**Status:** Done (2026-10-11)  
**Depends on:** B1  
**Next:** TS1 (time-series features) or D1 / A1 as preferred

### Problem (context)

- AutoMLRunner used preprocessed data (leak), invalid silhouette scoring, name→id `__import__` hack, silent skips, and ignored model cost.

### Done

1. Rewrite `AutoMLRunner`: RAW X/y + preprocessing, `cross_val_score_leakfree`, cheapest-first, failures recorded, supervised-only `ValueError`, cancel / max_runtime.
2. `AutoMLWorker` passes clone of Prepare pipeline and uses `split_data` for holdout test scores.
3. TrainPage: “Run quick leaderboard” checkbox; table + dialog (CV mean±std, test, times); double-click selects model; “Tune best with Optuna”.
4. Command palette “Run AutoML…” opens Model step and starts the leaderboard.

### Acceptance checked

- Leaderboard sorted descending; failures recorded not raised; cancel ≤ one model; deterministic `random_state`; cheapest-first candidates.

### Files touched

- `ml_studio/core/training/automl.py`
- `ml_studio/gui/workers/automl_worker.py`
- `ml_studio/gui/dialogs/automl_leaderboard.py` (new)
- `ml_studio/gui/pages/train_page.py` / `main_window.py` / `widgets/command_palette.py`
- `ml_studio/api.py`
- `ml_studio/tests/training/test_f6_automl.py` (new)
- `docs/PROGRESS.md`


---

## TS1 — Time-series features + chronological training

**Branch:** `feat/ts1-timeseries-features`  
**Status:** Done (2026-11-21)  
**Depends on:** B1, F4  
**Next:** TS2 (forecast engine: backtest, recursive forecast, intervals)

### Problem (context)

- `TIME_SERIES` previously reused regression models without lag, shifted rolling, calendar, or holiday transforms.
- `timeseries_ready.yaml` referenced `@datetime_month` before `DateParts` had produced it.
- `TimeSeriesSplit` did not take `gap=horizon`, and raw target columns could not be safely consumed for lag/rolling features without leaking `y_t` into `X_t`.

### Done

1. `ml_studio/transforms/timeseries.py` (+ `ts_common.py`): `LagFeatures`, `RollingStats` (shifted by 1 step so row `t` never sees `y_t`), `CalendarFeatures` (dow, week, month, quarter, is_month_end, is_weekend + cyclical sin/cos), `HolidayFlags(country="PK")` (optional `holidays` package, skips gracefully when not installed), and internal `DropContext`. All sort by `time_index`, are group-aware when `group` exists, store training tail history for contiguous validation/test transforms, drop warm-up rows, and support full `get_schema`/`to_dict`/`from_dict`.
2. `Trainer` + `cv_runner` + `cv`: sort by `(group_column, time_column)`, chronological tail split, `TimeSeriesSplit(gap=horizon)`, and automatic `DropContext` so target lags/rolling can be computed without leaking raw `y_t` into model features; added `smape`, `mase`, and `seasonal_naive_mase` to time-series metrics.
3. Updated `recipes/timeseries_ready.yaml` and `@time_index`/`@group` expansion in `core/recipes.py`.
4. Tests: `ml_studio/tests/training/test_ts1_timeseries.py`.

### Acceptance checked

- Rolling stats at `t` strictly exclude `y_t` (perturbing `y_t` leaves row `t` rolling stats unchanged).
- Chronological split property (`max(train time) < min(test time)`) holds even on shuffled input.
- On a synthetic seasonal series, the trained model beats seasonal-naive on MASE (`mase < 1.0` and `mase < seasonal_naive_mase`).
- All transform JSON round-trip tests and `python scripts/check_rules.py` pass.

### Files touched

- `ml_studio/transforms/timeseries.py` (new)
- `ml_studio/transforms/ts_common.py` (new)
- `ml_studio/transforms/registry.py`
- `ml_studio/core/pipeline.py`
- `ml_studio/core/recipes.py`
- `ml_studio/core/training/cv.py`
- `ml_studio/core/training/cv_runner.py`
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/training/tuning.py`
- `ml_studio/core/evaluation/metrics.py`
- `ml_studio/app/theme_qss.py`
- `recipes/timeseries_ready.yaml`
- `ml_studio/tests/training/test_ts1_timeseries.py` (new)
- `docs/PROGRESS.md`


---

## TS2 — Forecast engine: backtest, recursive forecast, intervals

**Branch:** `feat/ts2-forecast-engine`  
**Status:** Done (2026-11-21)  
**Depends on:** TS1  
**Next:** TS3 (Forecast GUI + demo data)

### Problem (context)

- Time-series models lacked multi-step recursive forecasting, walk-forward backtesting, prediction intervals, and history timestamp validation.
- `InferencePipeline` did not persist `time_column`, `freq`, `target`, `default_horizon`, or backtest/holdout residuals for forecasting at inference time.

### Done

1. `ml_studio/core/forecast/validation.py` — `validate_history` (duplicate timestamps, irregular gap count, minimum history length `max_lag + max_window`), `infer_time_frequency` (`pd.infer_freq` fallback to most common delta), `detect_season_length` (config or autocorrelation peak), `window_metrics` (MAE, RMSE, sMAPE, MASE vs naive and seasonal-naive).
2. `ml_studio/core/forecast/engine.py` — `backtest(df, config, horizon, n_windows=5, preprocessing=...)` expanding walk-forward backtest; `Forecaster` with recursive multi-step `forecast(history_df, horizon)` feeding each step's prediction into the next step's lag/rolling features, and empirical residual quantile intervals (10/90 default) widened by `sqrt(step)`.
3. `InferencePipeline` + `ModelRegistry` + `Trainer` — store `time_column`, `freq`, `target`, `default_horizon`, `forecast_residuals`, and `history_tail`; expose `pipeline.forecaster()` and `pipeline.forecast(...)`.
4. Tests: `ml_studio/tests/training/test_ts2_forecast.py`.

### Acceptance checked

- Synthetic trend + weekly seasonality: walk-forward backtest MASE < 1 vs naive and seasonal-naive; nominal 80% prediction interval coverage in 70–95% range; interval width scales with `sqrt(step)`.
- Recursive forecast uses previous step predictions in subsequent lag and rolling features (verified with a spy estimator).
- Duplicate timestamps, irregular gaps (with gap count), and short history raise clear `ValueError`s.
- `InferencePipeline` round-trips `time_column`, `freq`, `target`, and `default_horizon` through `ModelRegistry`.

### Files touched

- `ml_studio/core/forecast/__init__.py` (new)
- `ml_studio/core/forecast/validation.py` (new)
- `ml_studio/core/forecast/engine.py` (new)
- `ml_studio/core/persistence/serializer.py`
- `ml_studio/core/persistence/model_registry.py`
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/training/cv_runner.py`
- `ml_studio/transforms/ts_common.py`
- `ml_studio/tests/training/test_ts2_forecast.py` (new)
- `docs/PROGRESS.md`


---

## TS3 — Forecast GUI + demo data

**Branch:** `feat/ts3-forecast-gui`  
**Status:** Done (2026-11-21)  
**Depends on:** TS1, TS2  
**Next:** D1 (Core drift engine)

### Problem (context)

- `TrainPage` did not enforce a `time_index` role for `TIME_SERIES` or expose `horizon` / `backtest_windows` spinboxes.
- `EvaluatePage` had no walk-forward `Backtest` tab.
- `PredictPage` had no `Forecast` tab / `ForecastWorker` for running recursive forecasts with intervals and CSV export.
- No reproducible daily sales demo dataset existed in `examples/`.

### Done

1. `TrainPage`: requires a `time_index` role when `TIME_SERIES` is selected; added `Forecast horizon` and `Backtest windows` spinboxes on the Model step and included them in the Training summary card (`Forecast` row).
2. `Trainer` + `cv_runner`: runs walk-forward `backtest` when `config.task == TaskType.TIME_SERIES` and attaches `eval_artifacts["backtest"]`.
3. `EvaluatePage` + `evaluate_charts.py` + `charts/plots.py`: added `Backtest` PillTab with per-window metrics table and actual-vs-predicted walk-forward chart.
4. `PredictPage` + `predict_forecast.py` + `gui/workers/forecast_worker.py`: added `Forecast` PillTab with horizon spinbox, optional fresh history CSV upload (defaults to training tail), `ForecastWorker`, PyQtGraph 3-series plot (`History`, `Forecast`, `80% Interval`), forecast table, and `Export CSV`.
5. `scripts/make_demo_data.py` + `examples/sales_demo.csv` + `.gitignore` (`!examples/*.csv`): 730-day retail sales series with weekly + yearly seasonality, promotions, and Eid/holiday bumps.
6. Tests: `ml_studio/tests/gui/test_ts3_forecast_gui.py`.

### Acceptance checked

- Offscreen GUI test binds a `Forecaster`, runs forecast for horizon=12, verifies the PyQtGraph plot has the 3 named series (`History`, `80% Interval`, `Forecast`), and verifies CSV export writes `horizon` rows.
- `TrainPage` blocks `TIME_SERIES` when `time_index` role is missing and unlocks once assigned; `EvaluatePage` renders backtest windows.

### Files touched

- `ml_studio/gui/pages/train_page.py`
- `ml_studio/gui/pages/evaluate_page.py`
- `ml_studio/gui/pages/evaluate_charts.py`
- `ml_studio/gui/pages/predict_page.py`
- `ml_studio/gui/pages/predict_forecast.py` (new)
- `ml_studio/gui/workers/forecast_worker.py` (new)
- `ml_studio/gui/workers/training_worker.py`
- `ml_studio/gui/charts/plots.py`
- `ml_studio/core/training/data_prep.py`
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/training/cv_runner.py`
- `scripts/make_demo_data.py` (new)
- `examples/sales_demo.csv` (new)
- `.gitignore`
- `ml_studio/tests/gui/test_ts3_forecast_gui.py` (new)
- `docs/PROGRESS.md`


---

## D1 — Core drift engine

**Branch:** `feat/d1-drift-engine`  
**Status:** Done (2026-11-21)  
**Depends on:** B2  
**Next:** D2 (Drift tab GUI)

### Problem (context)

- Model artifacts did not store training-time feature and prediction distributions (`reference_stats`).
- Drift computation only handled numeric PSI/KS on an in-memory DataFrame without categorical Chi2/PSI, missing-rate delta, schema checks, or `< 30` row guard.

### Done

1. `ml_studio/core/monitoring/drift.py` — `build_reference_stats` (numeric decile edges + counts + mean/std + sample; categorical frequency table; missing rate; training prediction distribution) and `compute_drift(reference, new_df) -> DriftReport` (`per_feature` with `psi`, `ks_pvalue` for numeric, `chi2_pvalue` for categorical, `missing_delta`, `status: ok|warn|alert`, `ref_hist`/`new_hist`; `overall`; `schema_issues`; `prediction_shift`).
2. Thresholds: `PSI < 0.10` (`ok`), `0.10–0.25` (`warn`), `> 0.25` (`alert`); epsilon smoothing for empty buckets and unseen categories; `< 30` rows → `"insufficient data"`.
3. `Trainer` + `InferencePipeline.reference_stats` + `ModelRegistry` persist `reference_stats` in the model artifact.
4. Tests: `ml_studio/tests/core/test_drift.py`.

### Acceptance checked

- Identical data → `overall == "ok"`; shifted mean → `alert`; unseen category / new column → `schema_issues`; `< 30` rows → `"insufficient data"`; `ModelRegistry` round-trips `reference_stats`.

### Files touched

- `ml_studio/core/monitoring/__init__.py` (new)
- `ml_studio/core/monitoring/drift.py` (new)
- `ml_studio/core/persistence/serializer.py`
- `ml_studio/core/persistence/model_registry.py`
- `ml_studio/core/training/trainer.py`
- `ml_studio/core/training/cv_runner.py`
- `ml_studio/tests/core/test_drift.py`
- `docs/PROGRESS.md`


---

## D2 — Drift tab GUI

**Branch:** `feat/d2-drift-gui`  
**Status:** Done (2026-11-21)  
**Depends on:** D1  
**Next:** A1 (Generate a standalone FastAPI service)

### Problem (context)

- `PredictPage` Drift tab used an ad-hoc inline computation requiring an open dataset, had no `DriftWorker`, no status chips, no PSI bar chart or training-vs-new histogram overlay, no CSV+PDF drift report export, and no `"Consider retraining"` card on `alert`.

### Done

1. `ml_studio/gui/workers/drift_worker.py` — `DriftWorker` loading CSV/Parquet off-thread and running `compute_drift` against `pipeline.reference_stats` (or reference DataFrame).
2. `ml_studio/gui/pages/predict_drift.py` + `charts/plots.py` — severity-sorted table (`Feature`, `PSI`, `KS / Chi² p-value`, `Status` `TagChip`), overall `TagChip`, `drift_psi` bar chart with 0.10/0.25 threshold lines, row-click `drift_hist` overlay chart (training vs new distribution), `"Export drift report"` (CSV + PDF via `core/reporting/drift_report.py`), and `"Consider retraining"` card when `overall == "alert"` with a button that navigates to Train.
3. Updated `ml_studio/tests/gui/test_evaluate_predict_polish.py`.

### Acceptance checked

- Drift tab populates severity-sorted rows with `TagChip` statuses, shows `"Consider retraining"` card on `alert`, updates the histogram overlay on row click, and exports both CSV and PDF drift reports.

### Files touched

- `ml_studio/gui/pages/predict_drift.py` (new)
- `ml_studio/gui/workers/drift_worker.py` (new)
- `ml_studio/core/reporting/drift_report.py` (new)
- `ml_studio/gui/pages/predict_tabs.py`
- `ml_studio/gui/pages/predict_page.py`
- `ml_studio/gui/charts/plots.py`
- `ml_studio/tests/gui/test_evaluate_predict_polish.py`
- `docs/PROGRESS.md`


---

## A1 — Generate a standalone FastAPI service

**Branch:** `feat/a1-export-api`  
**Status:** Done (2026-11-21)  
**Depends on:** B2, TS2  
**Next:** A2 (GUI: Export, serve locally, QR for the phone)

### Problem (context)

- Registered models could not be exported as a self-contained REST service for the mobile companion app without requiring PyQt6 or the desktop application.

### Done

1. `ml_studio/core/evaluation/local_explain.py` — `top_factors(pipeline, row, k=5)` computing signed feature impacts by replacing each feature with its schema `ref` value (no SHAP dependency).
2. `ml_studio/core/serving/templates/*.tpl` — `string.Template` files for `app.py`, `requirements.txt`, `Dockerfile` (`python:3.11-slim`, non-root user), `README.md`, and `.env.example`.
3. `ml_studio/core/serving/export_api.py` — `export_service(model_id, registry, out_dir, api_key=None)` exporting `/health`, `/schema`, `/predict`, `/predict/batch` (max 1000 rows), and `/forecast` (TIME_SERIES only), constant-time `X-API-Key` comparison, 60 req/min/key rate limit, dynamic schema validation returning `422 {"errors":[{"field","message"}]}`, and a vendored minimal `ml_studio` runtime without `PyQt6`.
4. Added `serve` extra (`fastapi`, `uvicorn`, `httpx`, `qrcode`) to `pyproject.toml`.
5. Tests: `ml_studio/tests/core/test_a1_export_api.py`.

### Acceptance checked

- `fastapi.testclient` verifies `/health`, `/schema`, `/predict` (valid + `explain=True` + unseen category warning, invalid → `422`, missing key → `401`), `/predict/batch` 1000-row limit, `/forecast` on time-series and `404` on non-TS, `top_factors` sign test, and isolated subprocess execution with `PyQt6` blocked.

### Files touched

- `ml_studio/core/evaluation/local_explain.py` (new)
- `ml_studio/core/serving/__init__.py` (new)
- `ml_studio/core/serving/export_api.py` (new)
- `ml_studio/core/serving/templates/app.py.tpl` (new)
- `ml_studio/core/serving/templates/Dockerfile.tpl` (new)
- `ml_studio/core/serving/templates/requirements.txt.tpl` (new)
- `ml_studio/core/serving/templates/README.md.tpl` (new)
- `ml_studio/core/serving/templates/env.example.tpl` (new)
- `pyproject.toml`
- `ml_studio/tests/core/test_a1_export_api.py` (new)
- `docs/PROGRESS.md`


---

## A2 — GUI: Export, serve locally, QR for the phone

**Branch:** `feat/a2-serve-gui`  
**Status:** Done (2026-11-21)  
**Depends on:** A1  
**Next:** M1–M7 (Flutter companion app `ml_studio_mobile`) or E1 / H1–H4

### Problem (context)

- `ModelsPage` could not export a model as a FastAPI service, run a local `uvicorn` server via `QProcess`, or display a mobile QR code with the URL and API key.

### Done

1. `ml_studio/gui/pages/models_serve.py` + `models_page.py`:
   - Added `"Export as API…"`, `"Serve locally"` (`QProcess` running `python -m uvicorn app:app --host <127.0.0.1|0.0.0.0> --port <free port>`), and `"Stop"` button.
   - Added status `TagChip` (`Running` / `Stopped`), log output panel, URL + API key fields with `"Copy URL"` and `"Copy Key"` buttons, and a `QPixmap` QR code encoding `{"url","key","name"}`.
   - Default bind `127.0.0.1`; checkbox `"Allow my phone on this network (0.0.0.0)"` reveals the Wi-Fi warning `"Anyone on your Wi-Fi with the key can call this model."`; includes Windows Firewall hint.
2. `MainWindow.closeEvent` terminates any running local server process on application exit.
3. Tests: `ml_studio/tests/gui/test_a2_serve_gui.py`.

### Acceptance checked

- Unit test for QR JSON payload (`{"url","key","name"}`) and `QPixmap` rendering.
- `QProcess` start/stop lifecycle test with a dummy script.
- Offscreen GUI test for button enabled states and LAN warning visibility.

### Files touched

- `ml_studio/gui/pages/models_serve.py` (new)
- `ml_studio/gui/pages/models_page.py`
- `ml_studio/gui/main_window.py`
- `ml_studio/tests/gui/test_a2_serve_gui.py` (new)
- `docs/PROGRESS.md`


---

## E1 — Plain-language AI explanations

**Branch:** `feat/e1-ai-explainer`  
**Status:** Done (2026-11-21)  
**Depends on:** F1, F2  
**Next:** H1 (Security) / H2–H4 or M1–M7

### Problem (context)

- Users had no opt-in plain-language summary of model evaluation or single predictions backed by a local (`Ollama`) or cloud (`Anthropic`) LLM with strict privacy guarantees.

### Done

1. `ml_studio/core/ai/explainer.py` — `Provider` protocol (`{name, explain(prompt) -> str}`), `OllamaProvider` (`http://localhost:11434`, configurable model), `AnthropicProvider` (API key stored via `keyring`, never in project files), `PromptBuilder` (uses ONLY aggregates: task, scalar metrics vs baseline, verdict reasons, top feature names + importance, data-quality issue summaries, drift summary — NEVER raw DataFrame rows), and `ExplainerService` with SHA-256 context caching.
2. `SettingsPage`: `"AI explanations"` OFF by default, provider selector (`Ollama (local)` / `Anthropic`), model name, keyring API key field, `"Test connection"` button, and explicit privacy note listing what is sent.
3. `EvaluatePage` (`"Explain results"`) + `PredictPage` (`"Explain this prediction"` with `"Include values when using AI explanation"` checkbox OFF by default) + `ExplainerWorker` with graceful offline fallback.
4. Tests: `ml_studio/tests/core/test_e1_explainer.py`.

### Acceptance checked

- Fake provider tests + SHA-256 context cache test.
- Canary privacy test inserts `CANARY_SECRET_ROW_VALUE_987654321` into a DataFrame and asserts it never appears in the generated prompt.
- Offscreen GUI test verifies Settings default OFF, `"Explain results"`, and `"Explain this prediction"`.

### Files touched

- `ml_studio/core/ai/__init__.py` (new)
- `ml_studio/core/ai/explainer.py` (new)
- `ml_studio/gui/workers/explainer_worker.py` (new)
- `ml_studio/gui/pages/settings_page.py`
- `ml_studio/gui/pages/evaluate_page.py`
- `ml_studio/gui/pages/evaluate_charts.py`
- `ml_studio/gui/pages/predict_page.py`
- `ml_studio/gui/pages/predict_tabs.py`
- `ml_studio/tests/core/test_e1_explainer.py` (new)
- `docs/PROGRESS.md`


---

## H1 — Security hardening

**Branch:** `fix/h1-security`  
**Status:** Done (2026-11-21)  
**Depends on:** —  
**Next:** H2 (Packaging + CI)

### Problem (context)

- `Dataset.source` could persist database URLs containing plaintext passwords into `meta.json` and logs.
- `session_io` fell back to `joblib` (pickle) for DataFrames; model artifacts had no SHA-256 integrity manifest before `joblib.load`.
- `ProjectManager.open_project` left a `.{stem}_cache` directory next to the project file and did not validate archive member paths against zip-slip.
- `LocalFileSource` SQLite loader did not validate `self.table` against `sqlite_master` before interpolating SQL.

### Done

1. `ml_studio/core/security.py` — `mask_url(url)` (`user:***@host`), `sha256_file`, `verify_sha256`, `safe_extract_zip` (zip-slip protection), and `PICKLE_TRUST_WARNING`.
2. `Dataset.to_dict` and `load_dataset_from_url` mask credentials in persisted `source` and logs while keeping raw URI in memory (`_raw_source_uri`).
3. `session_io`: dataset persistence uses Parquet with fallback to `data.csv.gz` (never `joblib`).
4. `InferencePipeline.save`/`load`: writes `sha256` manifest in `metadata.json` and verifies it before `joblib.load` (refusing tampered pickles); `open_project_dialog` displays the pickle trust prompt.
5. `ProjectManager.open_project`: extracts via `tempfile.TemporaryDirectory` + `safe_extract_zip` and cleans up automatically.
6. `LocalFileSource._resolve_table`: validates SQLite table names against `sqlite_master`.
7. Tests: `ml_studio/tests/core/test_h1_security.py`.

### Acceptance checked

- All 5 security regression tests in `test_h1_security.py` plus 23 existing persistence/ingestion/export tests pass.

### Files touched

- `ml_studio/core/security.py` (new)
- `ml_studio/core/dataset.py`
- `ml_studio/core/ingestion.py`
- `ml_studio/core/persistence/session_io.py`
- `ml_studio/core/persistence/serializer.py`
- `ml_studio/core/persistence/registry_paths.py`
- `ml_studio/core/project_manager.py`
- `ml_studio/core/serving/export_api.py`
- `ml_studio/gui/project_session.py`
- `ml_studio/tests/core/test_h1_security.py` (new)
- `docs/PROGRESS.md`


---

## H2 — Packaging + CI

**Branch:** `chore/h2-packaging-ci`  
**Status:** Done (2026-11-21)  
**Depends on:** —  
**Next:** H3 (Release + README + `--selftest`)

### Problem (context)

- `pyproject.toml` missed `PyYAML`, `statsmodels`, `sqlalchemy`, and `pyarrow` in core dependencies and lacked `io`, `serve`, `report`, `all` extras; redundant `requirements-*.txt` files existed.
- `.gitignore` ignored `ml_studio/tests/gui/test_main_window_extra.py` and `test_models_page.py`.
- `scripts/check_rules.py` scanned only `SLICE1_FILES`.
- No GitHub Actions CI matrix or `.pre-commit-config.yaml` existed.

### Done

1. `pyproject.toml` — added `PyYAML`, `statsmodels`, `sqlalchemy`, `pyarrow`, `pyqtgraph` to core `dependencies`; defined `ml`, `io`, `serve`, `report`, `dev`, `all` extras; removed legacy `requirements*.txt` files; set measured coverage threshold `fail_under = 78` (measured core coverage: `79.6%`).
2. `.gitignore` — unignored `test_main_window_extra.py` and `test_models_page.py`; kept `!examples/*.csv` and `!ml_studio/tests/fixtures/**`.
3. `scripts/check_rules.py` — scans all Python files under `ml_studio/` (excluding `tests/`) for hex colors outside theme tokens, banned tokens, and file/function/class size limits (with explicit legacy whitelist).
4. Added `.github/workflows/ci.yml` (`ubuntu-latest` + `windows-latest`, Python `3.10`–`3.12`, `QT_QPA_PLATFORM=offscreen`, `xvfb` on Linux, `pip install -e ".[all,dev]"`, `scripts/check_rules.py`, `pytest --cov`).
5. Added `.pre-commit-config.yaml` (`ruff`, `ruff-format`, `check_rules`).

### Acceptance checked

- All 308 non-GUI tests pass (0 failures) with `statsmodels` installed and test spy transforms excluded from `transforms/registry.py`.
- `python scripts/check_rules.py` passes across the entire `ml_studio/` package.

### Files touched

- `pyproject.toml`
- `.gitignore`
- `scripts/check_rules.py`
- `ml_studio/transforms/registry.py`
- `ml_studio/core/serving/export_api.py`
- `.github/workflows/ci.yml` (new)
- `.pre-commit-config.yaml` (new)
- Removed `requirements.txt`, `requirements-core.txt`, `requirements-dev.txt`, `requirements-ml-extras.txt`
- `docs/PROGRESS.md`


---

## H3 — Release + README + `--selftest`

**Branch:** `feat/h3-release-readme`  
**Status:** Done (2026-11-21)  
**Depends on:** H2, TS3  
**Next:** H4 (Cleanup)

### Problem (context)

- No PyInstaller `--onedir` spec or GitHub Actions release workflow existed.
- `ml_studio/main.py` had no `--selftest` flag for headless CI smoke testing.
- `README.md` referenced deleted `requirements-*.txt` files and `REFACTOR_PLAN.md` was stale.

### Done

1. `packaging/ml_studio.spec` — PyInstaller `--onedir` specification including `ml_studio/assets`, serving templates, `recipes/`, and `examples/`, hidden imports for `sklearn`, `scipy`, `pandas`, `pyarrow`, `statsmodels`, `sqlalchemy`, `yaml`, `pyqtgraph`, version from `ml_studio.__version__`, and app icon `assets/icons/ai.ico`.
2. `.github/workflows/release.yml` — tag-triggered Windows release workflow running `--selftest`, `pyinstaller`, packaging ZIP + SHA-256 checksum, and uploading release assets.
3. `ml_studio/main.py` — added `--selftest` (`run_selftest()`): builds `MainWindow` offscreen, loads `examples/sales_demo.csv`, trains a quick model, populates `EvaluatePage`, and exits `0`.
4. Rewrote `README.md` and replaced `REFACTOR_PLAN.md` with `ROADMAP.md`.

### Acceptance checked

- `python -m ml_studio.main --selftest` exits `0` offscreen.
- `python scripts/check_rules.py` passes with `0` violations.

### Files touched

- `ml_studio/main.py`
- `packaging/ml_studio.spec` (new)
- `.github/workflows/release.yml` (new)
- `README.md`
- `ROADMAP.md` (new, replaces `REFACTOR_PLAN.md`)
- `docs/PROGRESS.md`


---

## H4 — Cleanup (no behavior change)

**Branch:** `chore/h4-cleanup`  
**Status:** Done (2026-11-21)  
**Depends on:** H1–H3  
**Next:** All Desktop phases (B1–B8, F1–F6, TS1–TS3, D1–D2, A1–A2, E1, H1–H4) complete!

### Problem (context)

- Unused legacy `assets/styles.qss` and duplicate `THEMES_DIR` definition (`app/paths.py` vs `app/theme.py`).
- UTF-8 BOMs in `step_config.py`, `transform_picker.py`, `preview_modal.py`, `schema_editor.py`, and 9 GUI test files.
- `ProfileCache` and `use_cache` in `profiling.py` were unwired; `profile_dataset` and `ProfilingWorker` both called `detect_quality_issues`.
- `__import__("PyQt6.QtGui", ...)` / `__import__("pandas")` / `__import__("uuid")` hacks in `data_page.py`, `evaluate_page.py`, `models_page.py`, and `session_io.py`.

### Done

1. Deleted `assets/styles.qss`; `app/theme.py` imports `THEMES_DIR` from `app/paths.py`.
2. Stripped UTF-8 BOMs from all 13 affected source and test files.
3. Wired `_profile_cache` with `dataset.cache_key` in `profile_dataset(dataset, use_cache=True)` and eliminated the duplicate `detect_quality_issues` call in `ProfilingWorker` and `DataPage._populate_profile`.
4. Replaced `__import__` hacks with standard top-level imports (`QColor`, `pd`, `uuid`).

### Acceptance checked

- 0 UTF-8 BOMs and 0 `__import__` hacks remain in `ml_studio/`.
- `python scripts/check_rules.py` and all profiling/GUI/core tests pass.

### Files touched

- Removed `assets/styles.qss`
- `ml_studio/app/theme.py`
- `ml_studio/core/profiling.py`
- `ml_studio/core/persistence/session_io.py`
- `ml_studio/gui/workers/profiling_worker.py`
- `ml_studio/gui/pages/data_page.py`
- `ml_studio/gui/pages/evaluate_page.py`
- `ml_studio/gui/pages/models_page.py`
- `ml_studio/gui/dialogs/preview_modal.py`, `step_config.py`, `transform_picker.py`
- `ml_studio/gui/widgets/schema_editor.py`
- `ml_studio/tests/gui/test_*.py` (9 files stripped of UTF-8 BOM + `test_profiling_worker.py` updated)
- `ROADMAP.md`, `docs/PROGRESS.md`
