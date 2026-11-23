"""Prediction page with Single, Batch, Forecast, Explain, and Drift tabs."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox
from ml_studio.gui.pages.predict_forecast import (
    build_forecast_tab,
    export_forecast,
    run_forecast_now,
    sync_forecast_warning,
)
from ml_studio.gui.pages.predict_single_batch import (
    build_batch_tab,
    build_single_tab,
    populate_batch_columns,
)
from ml_studio.gui.pages.predict_tabs import (
    build_drift_tab,
    build_explain_tab,
    explain_single_prediction_ai,
    pick_drift_file,
    refresh_explain_checklist,
    run_drift,
    run_importance,
)
from ml_studio.gui.pages.predict_widgets import PredictUnderlineTabs
from ml_studio.gui.widgets.empty_state import EmptyState
from ml_studio.gui.widgets.schema_form import (
    build_feature_row,
    clear_field_errors,
    clear_layout,
    collect_values,
    fill_typical_values,
    mark_field_errors,
    render_proba_bars,
    schema_or_empty,
)
from ml_studio.gui.workers.batch_predict_worker import BatchPredictWorker


class PredictPage(BasePage):
    """Unified prediction workspace: Single form, Batch dropzone, Forecast, Explain, Drift."""

    batch_predict_requested = pyqtSignal(str, str)

    def __init__(self, container, parent: QWidget | None = None) -> None:
        self._predictor = None
        self._forecaster = None
        self._last_forecast_df = None
        self._features: list[str] = []
        self._task = None
        self._mode = ThemeMode.LIGHT
        self._inputs: dict[str, QWidget] = {}
        self._error_labels: dict[str, QLabel] = {}
        self._model_display_label = ""
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(20, 16, 20, 16)
        self._layout.setSpacing(12)
        self._layout.addLayout(self._build_header())

        self._tabs = PredictUnderlineTabs(mode=self._mode, parent=self)
        self._tabs.add_tab("Single", build_single_tab(self))
        self._tabs.add_tab("Batch", build_batch_tab(self))
        self._tabs.add_tab("Forecast", build_forecast_tab(self), badge="time series")
        self._tabs.add_tab("Explain", build_explain_tab(self))
        self._tabs.add_tab("Drift", build_drift_tab(self))
        self._layout.addWidget(self._tabs, 1)

        self._empty = EmptyState(
            "No model loaded",
            "Train and register a model to run predictions.",
            icon_name="ai",
            mode=self._mode,
        )
        go_train = QPushButton("Go to Train")
        go_train.setObjectName("PrimaryButton")
        constrain_primary_button(go_train)
        go_train.clicked.connect(self._goto_train)
        self._empty.set_action(go_train)
        self._layout.addWidget(self._empty, 1)
        self._sync_loaded_chrome(False)

    def _build_header(self) -> QHBoxLayout:
        hdr = QHBoxLayout()
        hdr.setSpacing(12)
        title = QLabel("Predict", self)
        title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
        self._model_combo = CleanComboBox(mode=self._mode, parent=self)
        self._model_combo.setObjectName("PredModelCombo")
        self._model_combo.setMinimumWidth(220)
        self._model_combo.setMaximumWidth(340)
        self._model_combo.currentIndexChanged.connect(self._on_model_selected)
        self._model_badge = QLabel("• No model loaded", self)
        self._model_badge.setObjectName("PredModelBadge")
        self._model_badge.setProperty("loaded", "false")
        hdr.addWidget(title)
        hdr.addWidget(self._model_combo)
        hdr.addStretch(1)
        hdr.addWidget(self._model_badge)
        return hdr

    def _sync_loaded_chrome(self, loaded: bool) -> None:
        self._empty.setVisible(not loaded)
        self._tabs.setVisible(loaded)
        self._model_combo.setVisible(loaded)
        self._model_badge.setText("• Model loaded" if loaded else "• No model loaded")
        self._model_badge.setProperty("loaded", "true" if loaded else "false")
        self._model_badge.style().unpolish(self._model_badge)
        self._model_badge.style().polish(self._model_badge)

    def on_show(self) -> None:
        self._sync_model_combo()
        refresh_explain_checklist(self)
        sync_forecast_warning(self)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._empty.set_theme_mode(mode)
        self._tabs.set_theme_mode(mode)
        self._model_combo.set_theme_mode(mode)
        for attr in ("_single_alert", "_batch_dropzone", "_importance_chart", "_forecast_warn", "_drift_error_banner", "_explain_icon"):
            w = getattr(self, attr, None)
            if w is not None and hasattr(w, "set_theme_mode"):
                w.set_theme_mode(mode)
        for chart_attr in ("_forecast_chart", "_drift_psi_chart", "_drift_hist_chart"):
            c = getattr(self, chart_attr, None)
            if c is not None:
                c.set_theme_mode(mode)
        muted_css = f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;"
        for lbl_attr in ("_single_sub_lbl", "_batch_target_hint", "_explain_empty_sub", "_explain_res_sub", "_forecast_hint_lbl", "_forecast_empty_lbl", "_drift_hint_lbl", "_drift_empty_lbl"):
            lbl = getattr(self, lbl_attr, None)
            if lbl is not None:
                lbl.setStyleSheet(muted_css)

    def _goto_train(self) -> None:
        win = self.window()
        if hasattr(win, "_navigate"):
            win._navigate("train")

    def _sync_model_combo(self, active_label: str = "") -> None:
        ctrl = self._resolve_controller()
        models = ctrl.registry.list_models() if ctrl and getattr(ctrl, "registry", None) else []
        with QSignalBlocker(self._model_combo):
            self._model_combo.clear()
            for mv in models:
                ds = (mv.hyperparameters or {}).get("dataset_name") or mv.dataset_id or "dataset"
                label = f"{mv.name} v{mv.version} · {ds}"
                self._model_combo.addItem(label, mv.model_id)
            if not models and (active_label or self._model_display_label):
                self._model_combo.addItem(active_label or self._model_display_label, "")

    def _resolve_controller(self):
        win = self.window()
        return getattr(win, "controller", None)

    def _on_model_selected(self, idx: int) -> None:
        if idx < 0:
            return
        model_id = self._model_combo.itemData(idx)
        ctrl = self._resolve_controller()
        if not model_id or not ctrl or not getattr(ctrl, "registry", None):
            return
        try:
            from ml_studio.core.inference.predictor import Predictor

            mv = ctrl.registry.get(model_id)
            if not mv:
                return
            pipe = ctrl.registry.load_pipeline(model_id)
            ctrl.predictor = Predictor(pipe)
            cols = list(getattr(pipe, "input_feature_columns", None) or []) or list(mv.feature_columns or [])
            self.bind_predictor(ctrl.predictor, cols, mv.task)
        except Exception:
            pass

    def bind_predictor(self, predictor, features: list[str], task) -> None:
        self._predictor = predictor
        self._forecaster = None
        pipe = getattr(predictor, "pipeline", None)
        dh = getattr(pipe, "default_horizon", None) if pipe is not None else None
        if isinstance(dh, int) and not isinstance(dh, bool) and dh > 0:
            self._forecast_horizon.setValue(dh)
        self._features = list(features)
        self._task = task
        self._sync_loaded_chrome(True)
        self._update_model_meta(pipe)

        clear_layout(self._inputs_layout)
        self._inputs.clear()
        self._error_labels.clear()
        schema = schema_or_empty(pipe)
        cols = list(schema.keys()) if schema else list(features)
        for idx, col in enumerate(cols):
            wrap, inp, err = build_feature_row(col, schema.get(col), self)
            self._inputs[col] = inp
            self._error_labels[col] = err
            self._inputs_layout.addWidget(wrap, idx // 2, idx % 2)
        self._inputs_layout.setRowStretch(max(1, (len(cols) + 1) // 2), 1)
        self._reset_single_outputs()
        target = getattr(pipe, "target_column", "") if pipe is not None else ""
        populate_batch_columns(self, cols, target)
        refresh_explain_checklist(self)
        sync_forecast_warning(self)
        if hasattr(self, "_explain_stack"):
            self._explain_stack.setCurrentIndex(0)

    def _update_model_meta(self, pipe) -> None:
        ctrl = self._resolve_controller()
        models = ctrl.registry.list_models() if ctrl and getattr(ctrl, "registry", None) else []
        ds_name = getattr(getattr(ctrl, "current_dataset", None), "name", "") if ctrl else ""
        target = getattr(pipe, "target_column", "") if pipe is not None else ""
        self._result_eyebrow.setText(f"PREDICTED {target.upper()}" if target else "PREDICTION")
        fallback = f"{type(getattr(pipe, 'estimator', None)).__name__} v1" + (f" · {ds_name}" if ds_name else "")
        self._model_display_label = f"{models[0].name} v{models[0].version}" if models else type(getattr(pipe, "estimator", None)).__name__
        self._sync_model_combo(active_label=fallback)

    def _reset_single_outputs(self) -> None:
        self._result_label.clear()
        self._result_hero.setText("—")
        self._result_hero.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {color_token(self._mode, 'text_muted')}; background: transparent;")
        self._result_sub.setText("Fill every field, then press Predict.")
        self._result_sub.show()
        clear_layout(self._proba_host)
        self._validation_banner.hide()
        self._single_alert.hide()
        self._ai_pred_card.hide()
        self._ai_pred_label.hide()

    def _fill_typical(self) -> None:
        schema = schema_or_empty(getattr(self._predictor, "pipeline", None))
        fill_typical_values(self._inputs, schema)
        clear_field_errors(self._inputs, self._error_labels)
        self._single_alert.hide()
        self._validation_banner.hide()

    def _pick_batch_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Batch file", str(Path.home()), "Data (*.csv *.parquet)")
        if path:
            self._on_batch_file_chosen(path)

    def _on_batch_file_chosen(self, path: str) -> None:
        self._batch_path.setText(path)
        self._batch_status.clear()
        self._batch_run.setEnabled(True)

    def _run_single(self) -> None:
        if not self._predictor:
            return
        clear_field_errors(self._inputs, self._error_labels)
        self._validation_banner.hide()
        self._single_alert.hide()
        values = collect_values(self._inputs)
        pipe = getattr(self._predictor, "pipeline", None)
        try:
            if pipe is not None and schema_or_empty(pipe):
                pipe.coerce_row(values)
            result = self._predictor.predict_single(values, explain=self._explain_check.isChecked())
            self.show_prediction(result)
        except ValueError as exc:
            self._handle_single_error(exc, pipe)
        except Exception as exc:
            self._result_label.setText(f"Error: {exc}")
            self._result_hero.setText("Error")
            self._result_sub.setText(str(exc))

    def _handle_single_error(self, exc: ValueError, pipe) -> None:
        errors = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {}
        if errors:
            mark_field_errors(self._inputs, self._error_labels, errors)
            detail_str = "; ".join(f"{k}: {v}" for k, v in errors.items())
            self._validation_banner.setText(detail_str)
            m_lbl = (self._model_display_label or "Model").split(" v")[0]
            n = len(errors)
            summary = f"{n} {'field has' if n == 1 else 'fields have'} invalid or empty values. {m_lbl} cannot predict with missing values."
            self._single_alert.show_message(summary, details=detail_str, variant="error", action_text="Use typical values")
            return
        self._validation_banner.setText(str(exc))
        self._single_alert.show_message(str(exc), variant="error", action_text="Use typical values")

    def show_prediction(self, result) -> None:
        self._result_label.setText(f"Prediction: {result.prediction}")
        val = result.prediction
        hero_txt = f"{float(val):.4f}" if isinstance(val, float) else str(val)
        self._result_hero.setText(hero_txt)
        self._result_hero.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {color_token(self._mode, 'primary')}; background: transparent;")
        self._result_sub.hide()
        probs = getattr(result, "probabilities", None)
        render_proba_bars(self._proba_host, probs if isinstance(probs, dict) else None)
        if getattr(result, "explanation", None):
            note = QLabel("Local explanation available.")
            note.setObjectName("TextMuted")
            self._proba_host.addWidget(note)

    def _run_batch(self) -> None:
        path_text = self._batch_path.text()
        if not path_text or path_text == "No file selected" or not self._predictor:
            return
        path = Path(path_text)
        expected = list(getattr(self._predictor.pipeline, "input_feature_columns", None) or self._features)
        try:
            missing, extra = BatchPredictWorker.preflight(path, expected)
        except Exception as exc:
            self._batch_status.setText(str(exc))
            return
        if missing:
            self._batch_status.setText(f"Missing columns: {', '.join(missing)}")
            return
        self._batch_status.setText(f"Note: extra columns ignored: {', '.join(extra[:8])}" if extra else "")
        default = str(path.with_name(f"{path.stem}_predictions.csv"))
        out, _ = QFileDialog.getSaveFileName(self, "Save predictions", default, "CSV (*.csv)")
        if out:
            self.batch_predict_requested.emit(path_text, out)

    def _pick_drift_file(self) -> None:
        pick_drift_file(self)

    def _run_drift(self, batch_df=None):
        return run_drift(self, batch_df=batch_df)

    def _run_importance(self) -> None:
        run_importance(self)

    def bind_forecaster(self, forecaster) -> None:
        self._forecaster = forecaster
        self._sync_loaded_chrome(True)
        self._forecast_horizon.setValue(max(1, int(getattr(forecaster, "default_horizon", 14) or 14)))
        sync_forecast_warning(self)
        self._tabs.set_index(2)

    def run_forecast(self, history_df=None):
        return run_forecast_now(self, history_df=history_df)

    def export_forecast_csv(self, out_path=None):
        return export_forecast(self, out_path=out_path)

    def explain_prediction_ai(self, provider=None) -> str:
        return explain_single_prediction_ai(self, provider=provider)
