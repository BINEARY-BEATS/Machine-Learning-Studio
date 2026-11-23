"""Evaluate page — experiment history, KPI cards, verdict, interactive charts, and per-class/backtest/cluster tabs."""

from __future__ import annotations

import math

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.container import AppContainer
from ml_studio.app.metric_color import metric_color
from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.core.experiments import ExperimentRun, ExperimentStore
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox
from ml_studio.gui.pages.evaluate_charts import (
    build_backtest_host,
    build_charts_host,
    build_per_class_panel,
    build_per_class_table,
    fill_backtest_tab,
    fill_per_class_table,
    render_charts,
    run_evaluate_ai_explain,
)
from ml_studio.gui.pages.evaluate_clusters import build_clusters_table, fill_clusters_table
from ml_studio.gui.pages.evaluate_tabs import (
    AiExplanationBanner,
    EvaluateUnderlineTabs,
    HistoryRowDelegate,
)
from ml_studio.gui.widgets.empty_state import EmptyState
from ml_studio.gui.widgets.stat_card import StatCard
from ml_studio.gui.widgets.verdict_banner import VerdictBanner

_PRIMARY_BY_TASK: dict[str, tuple[tuple[str, str], ...]] = {
    "classification": (("f1", "F1"), ("accuracy", "Accuracy"), ("roc_auc", "ROC AUC")),
    "regression": (("r2", "R²"), ("rmse", "RMSE"), ("mae", "MAE")),
    "time_series": (("rmse", "RMSE"), ("mae", "MAE"), ("smape", "sMAPE"), ("r2", "R²")),
    "clustering": (("silhouette", "Silhouette"), ("davies_bouldin", "Davies-Bouldin"), ("calinski_harabasz", "Calinski-H")),
}


class EvaluatePage(BasePage):
    """Experiment leaderboard, KPI summary cards, verdict banner, and rich diagnostics."""

    report_requested = pyqtSignal()
    navigate_requested = pyqtSignal(str)

    def __init__(self, container: AppContainer, parent: QWidget | None = None) -> None:
        self._runs: list[ExperimentRun] = []
        self._mode = ThemeMode.LIGHT
        self._chart_cards: list = []
        self._selected_run: ExperimentRun | None = None
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(20, 16, 20, 16)
        self._layout.setSpacing(12)
        self._layout.addLayout(self._build_header())

        self._empty = EmptyState(
            "No experiment runs yet",
            "Train a model in the Train page to inspect its metrics, charts, verdict, and history.",
            "evaluate",
            mode=self._mode,
        )
        self._layout.addWidget(self._empty, 1)

        self._content = QWidget(self)
        c_lay = QVBoxLayout(self._content)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(12)

        self._verdict_banner = VerdictBanner(mode=self._mode, parent=self._content)
        c_lay.addWidget(self._verdict_banner)

        self._ai_banner = AiExplanationBanner(mode=self._mode, parent=self._content)
        self._ai_banner.retry_requested.connect(lambda: self.explain_results())
        self._ai_explain_label = QLabel("", self._ai_banner)
        self._ai_explain_label.setFixedSize(0, 0)
        self._ai_explain_label.setVisible(False)
        c_lay.addWidget(self._ai_banner)

        c_lay.addLayout(self._build_kpi_row())
        c_lay.addWidget(self._build_tabs_widget(), 1)
        self._layout.addWidget(self._content, 1)
        self._sync_empty_state()

    def _build_header(self) -> QHBoxLayout:
        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        title = QLabel("Evaluate", self)
        title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
        self._run_combo = CleanComboBox(mode=self._mode, parent=self)
        self._run_combo.setObjectName("EvalRunCombo")
        self._run_combo.setMinimumWidth(220)
        self._run_combo.setMaximumWidth(320)
        self._run_combo.currentIndexChanged.connect(self._on_combo_selected)
        self._task_badge = QLabel("Classification", self)
        self._task_badge.setObjectName("EvalTaskBadge")
        self._count_label = QLabel("0 experiments", self)
        self._count_label.setStyleSheet("font-size: 12px; background: transparent;")
        self._btn_explain_ai = QPushButton("Explain results", self)
        self._btn_explain_ai.setObjectName("GhostButton")
        self._btn_explain_ai.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_explain_ai.clicked.connect(lambda: self.explain_results())
        self._btn_report = QPushButton("Export report (PDF)", self)
        self._btn_report.setObjectName("PrimaryButton")
        self._btn_report.setCursor(Qt.CursorShape.PointingHandCursor)
        constrain_primary_button(self._btn_report)
        self._btn_report.clicked.connect(self.report_requested.emit)
        for w in (title, self._run_combo, self._task_badge):
            hdr.addWidget(w)
        hdr.addStretch(1)
        for w in (self._count_label, self._btn_explain_ai, self._btn_report):
            hdr.addWidget(w)
        return hdr

    def _build_kpi_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(12)
        self._primary_card = StatCard("F1", "—", metric_key="f1", highlighted=True, parent=self._content)
        self._cv_card = StatCard("CV mean", "—", parent=self._content)
        self._duration_card = StatCard("Duration", "—", parent=self._content)
        self._rows_card = StatCard("Train rows", "—", parent=self._content)
        for card in (self._primary_card, self._cv_card, self._duration_card, self._rows_card):
            card.set_theme_mode(self._mode)
            row.addWidget(card, 1)
        return row

    def _build_tabs_widget(self) -> EvaluateUnderlineTabs:
        self._tabs = EvaluateUnderlineTabs(mode=self._mode, parent=self._content)
        self._tabs.add_tab("Overview", self._build_overview_tab())
        self._charts_host, self._charts_layout = build_charts_host()
        self._tabs.add_tab("Charts", self._charts_host)
        self._per_class_table = build_per_class_table()
        self._per_class_panel, self._per_class_insight = build_per_class_panel(self._per_class_table)
        self._tabs.add_tab("Per-class", self._per_class_panel)
        self._backtest_host, self._backtest_table, self._backtest_chart = build_backtest_host(self._mode)
        self._backtest_host._go_train_btn.clicked.connect(lambda: self.navigate_requested.emit("train"))
        self._tabs.add_tab("Backtest", self._backtest_host)
        self._clusters_table = build_clusters_table()
        self._clusters_table.setObjectName("EvalPerClassTable")
        self._clusters_table.verticalHeader().setVisible(False)
        self._clusters_table.setShowGrid(False)
        self._clusters_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._tabs.add_tab("Clusters", self._wrap_card(self._clusters_table))
        return self._tabs

    def _build_overview_tab(self) -> QWidget:
        panel = QWidget()
        split = QHBoxLayout(panel)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(14)

        left = QFrame(panel)
        left.setObjectName("EvalPanelCard")
        l_lay = QVBoxLayout(left)
        l_lay.setContentsMargins(14, 12, 14, 10)
        l_lay.setSpacing(8)
        hdr_l = QLabel("EXPERIMENT HISTORY", left)
        hdr_l.setObjectName("EvalEyebrow")
        self._leaderboard = self._create_leaderboard(left)
        l_lay.addWidget(hdr_l)
        l_lay.addWidget(self._leaderboard, 1)

        right = QFrame(panel)
        right.setObjectName("EvalPanelCard")
        r_lay = QVBoxLayout(right)
        r_lay.setContentsMargins(14, 12, 14, 10)
        r_lay.setSpacing(8)
        hdr_r = QLabel("METRIC DETAILS", right)
        hdr_r.setObjectName("EvalEyebrow")
        self._metrics_table = self._create_metrics_table(right)
        r_lay.addWidget(hdr_r)
        r_lay.addWidget(self._metrics_table, 1)

        split.addWidget(left, 21)
        split.addWidget(right, 10)
        return panel

    def _create_leaderboard(self, parent: QWidget) -> QTableWidget:
        tbl = QTableWidget(parent)
        tbl.setObjectName("EvalHistoryTable")
        tbl.setColumnCount(8)
        headers = ["#", "MODEL", "TASK", "SCORE", "CV", "TIME", "DATASET", "RUN AT"]
        tbl.setHorizontalHeaderLabels(headers)
        for col in range(8):
            item = tbl.horizontalHeaderItem(col)
            if item is not None:
                item.setTextAlignment((Qt.AlignmentFlag.AlignRight if col in (3, 4, 5, 7) else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        tbl.verticalHeader().setVisible(False)
        tbl.setShowGrid(False)
        tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        tbl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tbl.setMouseTracking(True)
        configure_table_header(tbl.horizontalHeader(), contents_cols=(0, 2, 3, 4, 5, 6, 7), stretch_cols=(1,))
        self._history_delegate = HistoryRowDelegate(mode=self._mode, parent=tbl)
        tbl.setItemDelegate(self._history_delegate)
        tbl.itemSelectionChanged.connect(self._on_row_selected)
        return tbl

    def _create_metrics_table(self, parent: QWidget) -> QTableWidget:
        tbl = QTableWidget(parent)
        tbl.setObjectName("EvalMetricsTable")
        tbl.setColumnCount(2)
        tbl.horizontalHeader().setVisible(False)
        tbl.verticalHeader().setVisible(False)
        tbl.setShowGrid(False)
        tbl.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        configure_table_header(tbl.horizontalHeader(), contents_cols=(0,), stretch_cols=(1,))
        return tbl

    @staticmethod
    def _wrap_card(child: QWidget) -> QFrame:
        card = QFrame()
        card.setObjectName("EvalPanelCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.addWidget(child)
        return card

    # --- Persistence & Data API ---

    def on_show(self) -> None:
        if not self._runs:
            self.load_persisted_runs()
        else:
            self._refresh_leaderboard()
        if self._runs and not self._leaderboard.selectedItems():
            self._leaderboard.selectRow(0)

    def _persist_runs(self) -> None:
        try:
            pm = self.container.project_manager
            if not pm or not pm.current:
                return
            pm.current.experiment_runs = list(self._runs)
            if pm.current.path:
                ExperimentStore(pm.current.path).save_runs(self._runs)
        except Exception:
            pass

    def load_persisted_runs(self) -> None:
        try:
            pm = self.container.project_manager
            if not pm or not pm.current:
                return
            loaded = list(pm.current.experiment_runs or [])
            if not loaded and pm.current.path:
                loaded = ExperimentStore(pm.current.path).load_runs()
            if loaded:
                self.set_runs(loaded)
        except Exception:
            pass

    def add_run(self, result, model_display_name: str, dataset_name: str, registry_id: str = "") -> None:
        cv_mean = result.cv_scores.get("mean") if result.cv_scores else None
        cv_std = result.cv_scores.get("std") if result.cv_scores else None
        run = ExperimentRun(
            run_id=result.experiment_id,
            model_name=model_display_name,
            model_id=result.model_id,
            task=result.task.value,
            dataset_name=dataset_name,
            target=result.target_column,
            metrics=dict(result.metrics),
            cv_mean=cv_mean,
            cv_std=cv_std,
            duration_sec=result.training_duration,
            train_rows=result.train_size,
            test_rows=result.test_size,
            registry_id=registry_id,
            y_true=getattr(result, "y_true_holdout", None),
            y_pred=getattr(result, "y_pred_holdout", None),
            eval_artifacts=dict(getattr(result, "eval_artifacts", None) or {}),
            verdict=dict(getattr(result, "verdict", None) or (result.metrics or {}).get("verdict") or {}),
        )
        self._runs.insert(0, run)
        self._persist_runs()
        self._refresh_leaderboard()
        self._leaderboard.selectRow(0)
        self._show_run_detail(run)
        self._sync_empty_state()

    def set_runs(self, runs: list[ExperimentRun]) -> None:
        self._runs = list(runs)
        self._refresh_leaderboard()
        if self._runs:
            self._leaderboard.selectRow(0)
            self._show_run_detail(self._runs[0])
        else:
            self._selected_run = None
            self._verdict_banner.clear()
            self._ai_banner.clear()
        self._sync_empty_state()

    def get_runs(self) -> list[ExperimentRun]:
        return list(self._runs)

    def run_count(self) -> int:
        return len(self._runs)

    def selected_run(self) -> ExperimentRun | None:
        return self._selected_run

    def explain_results(self, provider=None) -> str:
        return run_evaluate_ai_explain(self, provider=provider)

    def show_metrics(self, metrics: dict) -> None:
        if not metrics:
            return
        self._populate_metrics(metrics, task="REGRESSION")
        fill_clusters_table(self._clusters_table, metrics.get("cluster_profile"))
        primary = metrics.get("r2") or metrics.get("f1") or metrics.get("accuracy") or metrics.get("silhouette")
        if isinstance(primary, (int, float)):
            self._primary_card.set_value(f"{float(primary):.4f}")
        self._empty.setVisible(False)
        self._content.setVisible(True)

    # --- Theme ---

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._empty.set_theme_mode(mode)
        self._verdict_banner.set_theme_mode(mode)
        self._ai_banner.set_theme_mode(mode)
        self._run_combo.set_theme_mode(mode)
        self._tabs.set_theme_mode(mode)
        self._history_delegate.set_theme_mode(mode)
        self._backtest_chart.set_theme_mode(mode)
        self._backtest_host._empty_icon.set_theme_mode(mode)
        self._backtest_host._empty_sub.setStyleSheet(
            f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;"
        )
        if hasattr(self._per_class_table, "_f1_delegate"):
            self._per_class_table._f1_delegate.set_theme_mode(mode)
        for card in (self._primary_card, self._cv_card, self._duration_card, self._rows_card):
            card.set_theme_mode(mode)
        for card in self._chart_cards:
            if hasattr(card, "set_theme_mode"):
                card.set_theme_mode(mode)
        self._count_label.setStyleSheet(
            f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;"
        )
        if self._selected_run is not None:
            self._show_run_detail(self._selected_run)

    # --- Internal rendering ---

    def _sync_empty_state(self) -> None:
        has_runs = len(self._runs) > 0
        self._empty.setVisible(not has_runs)
        self._content.setVisible(has_runs)
        self._run_combo.setVisible(has_runs)
        self._task_badge.setVisible(has_runs)
        self._btn_explain_ai.setEnabled(has_runs)
        self._btn_report.setEnabled(has_runs)
        n = len(self._runs)
        self._count_label.setText(f"{n} experiment" if n == 1 else f"{n} experiments")
        self._count_label.setStyleSheet(
            f"font-size: 12px; color: {color_token(self._mode, 'text_muted')}; background: transparent;"
        )

    def _refresh_leaderboard(self) -> None:
        with QSignalBlocker(self._leaderboard), QSignalBlocker(self._run_combo):
            self._leaderboard.setRowCount(len(self._runs))
            self._run_combo.clear()
            for i, r in enumerate(self._runs):
                self._fill_history_row(i, r)
                hms = self._format_hms(r.timestamp)
                ds = r.dataset_name or "dataset"
                self._run_combo.addItem(f"{r.model_name} · {ds} · {hms}")
        self._sync_empty_state()

    def _fill_history_row(self, row: int, r: ExperimentRun) -> None:
        _, score = self._primary_score(r)
        score_txt = "—" if score is None else f"{score:.4f}"
        cv_txt = "—" if r.cv_mean is None else f"{r.cv_mean:.4f}"
        cells = [
            str(row + 1),
            r.model_name,
            r.task.replace("_", " ").capitalize(),
            score_txt,
            cv_txt,
            f"{r.duration_sec:.1f}s",
            r.dataset_name or "—",
            self._format_hms(r.timestamp),
        ]
        for col, txt in enumerate(cells):
            self._leaderboard.setItem(row, col, QTableWidgetItem(txt))
        self._leaderboard.setRowHeight(row, 38)

    def _on_row_selected(self) -> None:
        rows = self._leaderboard.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._runs):
            with QSignalBlocker(self._run_combo):
                self._run_combo.setCurrentIndex(idx)
            self._show_run_detail(self._runs[idx])

    def _on_combo_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._runs):
            self._leaderboard.selectRow(idx)

    def _show_run_detail(self, run: ExperimentRun) -> None:
        self._selected_run = run
        self._ai_banner.clear()
        self._ai_explain_label.setVisible(False)
        self._task_badge.setText(run.task.replace("_", " ").capitalize())
        key, val = self._primary_score(run)
        self._primary_card.set_title(self._primary_label(run.task, key))
        self._primary_card.set_metric_key(key)
        self._primary_card.set_value("—" if val is None else f"{val:.4f}", raw=val, task=run.task)
        self._cv_card.set_value("—" if run.cv_mean is None else f"{run.cv_mean:.4f}")
        self._duration_card.set_value(f"{run.duration_sec:.1f}s")
        self._rows_card.set_value(f"{run.train_rows:,}")
        self._apply_verdict(run.verdict)
        self._populate_metrics(run.metrics, task=run.task, primary_key=key)
        self._render_charts(run.eval_artifacts, run.task)
        fill_per_class_table(
            self._per_class_table,
            run.metrics.get("per_class"),
            confusion_matrix=(run.eval_artifacts or {}).get("confusion_matrix"),
            insight_label=self._per_class_insight,
            mode=self._mode,
        )
        fill_backtest_tab(
            self._backtest_table,
            self._backtest_chart,
            (run.eval_artifacts or {}).get("backtest") or run.metrics.get("backtest"),
        )
        fill_clusters_table(self._clusters_table, run.metrics.get("cluster_profile"))
        self._tabs.set_tab_visible(2, run.task.lower() == "classification" or bool(run.metrics.get("per_class")))
        self._tabs.set_tab_visible(4, run.task.lower() == "clustering" or bool(run.metrics.get("cluster_profile")))

    def _apply_verdict(self, raw) -> None:
        if not raw:
            self._verdict_banner.clear()
            return
        self._verdict_banner.set_verdict(raw)

    def _populate_metrics(self, metrics: dict, task: str = "", primary_key: str = "") -> None:
        items = [
            (k, v)
            for k, v in metrics.items()
            if not isinstance(v, (dict, list)) and k not in ("per_class", "backtest", "cluster_profile", "verdict")
        ]
        self._metrics_table.setRowCount(len(items))
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(9)
        pri, muted = color_token(self._mode, "primary"), color_token(self._mode, "text_muted")
        for i, (k, v) in enumerate(items):
            key_item = QTableWidgetItem(str(k))
            key_item.setForeground(QColor(muted))
            txt = str(v) if isinstance(v, (int, bool, str)) else ("—" if v is None or math.isnan(float(v)) else f"{float(v):.4f}")
            val_item = QTableWidgetItem(txt)
            val_font = QFont(mono)
            val_font.setBold(k == primary_key)
            val_item.setFont(val_font)
            val_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_item.setForeground(QColor(pri if k == primary_key else metric_color(self._mode, k, v, task)))
            self._metrics_table.setItem(i, 0, key_item)
            self._metrics_table.setItem(i, 1, val_item)
            self._metrics_table.setRowHeight(i, 36)

    def _render_charts(self, artifacts: dict | None, task: str) -> None:
        self._chart_cards = render_charts(self._charts_layout, artifacts, task.lower(), self._mode)

    def _primary_score(self, run: ExperimentRun) -> tuple[str, float | None]:
        candidates = _PRIMARY_BY_TASK.get(run.task.lower(), ())
        for k, _ in candidates:
            val = run.metrics.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isnan(float(val)):
                return k, float(val)
        for k, v in run.metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v)):
                return str(k), float(v)
        return ("f1", None)

    @staticmethod
    def _primary_label(task: str, key: str) -> str:
        for k, label in _PRIMARY_BY_TASK.get(task.lower(), ()):
            if k == key:
                return label
        return key.upper() if len(key) <= 4 else key.replace("_", " ").capitalize()

    @staticmethod
    def _format_hms(ts: object) -> str:
        if hasattr(ts, "strftime"):
            return ts.strftime("%H:%M:%S")
        s = str(ts or "")
        if "T" in s:
            return s.split("T", 1)[1][:8]
        return s[11:19] if len(s) >= 19 else (s[:8] or "—")
