"""Evaluation page with semantic metrics and experiment history."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.metric_color import metric_color
from ml_studio.app.theme import ThemeMode
from ml_studio.core.experiments import ExperimentRun, ExperimentStore
from ml_studio.gui.layout_utils import constrain_primary_button, configure_table_header
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.evaluate_charts import (
    build_backtest_host,
    build_charts_host,
    build_per_class_table,
    fill_backtest_tab,
    fill_per_class_table,
    render_charts,
    run_evaluate_ai_explain,
)
from ml_studio.gui.pages.evaluate_clusters import build_clusters_table, fill_clusters_table
from ml_studio.gui.widgets.card import Card
from ml_studio.gui.widgets.empty_state import EmptyState
from ml_studio.gui.widgets.pill_tabs import PillTabs
from ml_studio.gui.widgets.stat_card import StatCard
from ml_studio.gui.widgets.verdict_banner import VerdictBanner

_SKIP_METRIC_KEYS = frozenset({"confusion_matrix", "cluster_profile", "per_class"})


class EvaluatePage(BasePage):
    report_requested = pyqtSignal()

    def __init__(self, container, parent=None):
        self._runs: list[ExperimentRun] = []
        self._mode = ThemeMode.LIGHT
        self._chart_cards: list = []
        self._selected_run: ExperimentRun | None = None
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.addLayout(self._build_header())
        self._verdict_banner = VerdictBanner()
        self._layout.addWidget(self._verdict_banner)
        self._ai_explain_label = QLabel("")
        self._ai_explain_label.setWordWrap(True)
        self._ai_explain_label.hide()
        self._layout.addWidget(self._ai_explain_label)
        self._build_metric_cards()
        overview = self._build_overview()
        self._charts_host, self._charts_layout = build_charts_host()
        self._per_class_table = build_per_class_table()
        self._backtest_host, self._backtest_table, self._backtest_chart = build_backtest_host(self._mode)
        self._tabs = PillTabs(
            [
                ("Overview", "chart", overview),
                ("Charts", "chart", self._charts_host),
                ("Per-class", "table", self._wrap(self._per_class_table)),
                ("Backtest", "chart", self._backtest_host),
            ],
            mode=self._mode,
        )
        self._layout.addWidget(self._tabs, 1)
        self._empty = EmptyState(
            "No experiments yet",
            "Train a model to see metrics, semantic warnings, and run history here.",
            icon_name="chart",
        )
        go_train = QPushButton("Go to Train")
        go_train.setObjectName("PrimaryButton")
        constrain_primary_button(go_train)
        go_train.clicked.connect(self._goto_train)
        self._empty.set_action(go_train)
        self._layout.addWidget(self._empty, 1)
        self._refresh_leaderboard()

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        title = QLabel("Model Evaluation")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()
        self._btn_explain_ai = QPushButton("Explain results")
        self._btn_explain_ai.setObjectName("GhostButton")
        self._btn_explain_ai.setEnabled(False)
        self._btn_explain_ai.clicked.connect(lambda: self.explain_results())
        header.addWidget(self._btn_explain_ai)
        self._btn_report = QPushButton("Export report (PDF)")
        self._btn_report.setObjectName("GhostButton")
        self._btn_report.setEnabled(False)
        self._btn_report.clicked.connect(self.report_requested.emit)
        header.addWidget(self._btn_report)
        self._count_label = QLabel("0 experiments")
        header.addWidget(self._count_label)
        return header

    def _build_metric_cards(self) -> None:
        self._metric_cards = QGridLayout()
        self._primary_card = StatCard("Primary metric", metric_key="r2")
        self._cv_card = StatCard("CV mean")
        self._duration_card = StatCard("Duration")
        self._rows_card = StatCard("Train rows")
        for i, card in enumerate((self._primary_card, self._cv_card, self._duration_card, self._rows_card)):
            self._metric_cards.addWidget(card, 0, i)
            self._metric_cards.setColumnStretch(i, 1)
        self._layout.addLayout(self._metric_cards)

    def _wrap(self, widget: QWidget) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(widget, 1)
        return box

    def _build_overview(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Experiment history"))
        self._leaderboard = QTableWidget()
        self._leaderboard.setColumnCount(7)
        self._leaderboard.setHorizontalHeaderLabels(
            ["Model", "Task", "Score", "CV", "Duration", "Dataset", "Time"]
        )
        configure_table_header(
            self._leaderboard.horizontalHeader(),
            contents_cols=(1, 2, 3, 4, 6),
            stretch_cols=(0, 5),
        )
        self._leaderboard.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._leaderboard.itemSelectionChanged.connect(self._on_run_selected)
        left_layout.addWidget(self._leaderboard, 1)
        splitter.addWidget(left)

        right = Card("Metric details")
        self._detail_tabs = QTabWidget()
        metrics_tab = QWidget()
        metrics_layout = QVBoxLayout(metrics_tab)
        metrics_layout.setContentsMargins(0, 0, 0, 0)
        self._metrics_table = QTableWidget()
        self._metrics_table.setColumnCount(2)
        self._metrics_table.setHorizontalHeaderLabels(["Metric", "Value"])
        configure_table_header(
            self._metrics_table.horizontalHeader(),
            contents_cols=(0,),
            stretch_cols=(1,),
        )
        metrics_layout.addWidget(self._metrics_table, 1)
        self._detail_tabs.addTab(metrics_tab, "Metrics")
        self._clusters_table = build_clusters_table()
        self._detail_tabs.addTab(self._clusters_table, "Clusters")
        right.add_widget(self._detail_tabs, stretch=1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([640, 360])
        self._content_splitter = splitter
        return splitter

    def _goto_train(self) -> None:
        win = self.window()
        if hasattr(win, "_navigate"):
            win._navigate("train")

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._primary_card.set_theme_mode(mode)
        self._empty.set_theme_mode(mode)
        self._tabs.set_theme_mode(mode)
        self._backtest_chart.set_theme_mode(mode)
        for card in self._chart_cards:
            card.set_theme_mode(mode)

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
            verdict=dict(
                getattr(result, "verdict", None)
                or (result.metrics or {}).get("verdict")
                or {}
            ),
        )
        self._runs.insert(0, run)
        self._persist_runs()
        self._refresh_leaderboard()
        self._leaderboard.selectRow(0)
        self._show_run_detail(run)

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
                self._runs = loaded
                self._refresh_leaderboard()
        except Exception:
            pass

    def set_runs(self, runs: list[ExperimentRun]) -> None:
        self._runs = list(runs or [])
        self._refresh_leaderboard()
        if self._runs:
            self._leaderboard.selectRow(0)
            self._show_run_detail(self._runs[0])

    def get_runs(self) -> list[ExperimentRun]:
        return list(self._runs)

    def run_count(self) -> int:
        return len(self._runs)

    def _primary_score(self, task: str, metrics: dict):
        if task in ("REGRESSION", "TIME_SERIES"):
            return metrics.get("r2")
        if task == "CLASSIFICATION":
            return metrics.get("f1") or metrics.get("accuracy")
        if task == "CLUSTERING":
            return metrics.get("silhouette")
        return None

    def _score_label(self, task: str) -> str:
        return {
            "REGRESSION": "R²",
            "TIME_SERIES": "R²",
            "CLASSIFICATION": "F1",
            "CLUSTERING": "Silhouette",
        }.get(task, "Score")

    def _refresh_leaderboard(self) -> None:
        empty = len(self._runs) == 0
        self._empty.setVisible(empty)
        self._tabs.setVisible(not empty)
        for card in (self._primary_card, self._cv_card, self._duration_card, self._rows_card):
            card.setVisible(not empty)
        self._count_label.setText(f"{len(self._runs)} experiment{'s' if len(self._runs) != 1 else ''}")
        self._leaderboard.setRowCount(len(self._runs))
        for i, run in enumerate(self._runs):
            score = self._primary_score(run.task, run.metrics)
            score_text = f"{score:.4f}" if isinstance(score, float) else "—"
            cv_text = f"{run.cv_mean:.4f}" if run.cv_mean is not None else "—"
            self._leaderboard.setItem(i, 0, QTableWidgetItem(run.model_name))
            self._leaderboard.setItem(i, 1, QTableWidgetItem(run.task))
            self._leaderboard.setItem(i, 2, QTableWidgetItem(score_text))
            self._leaderboard.setItem(i, 3, QTableWidgetItem(cv_text))
            self._leaderboard.setItem(i, 4, QTableWidgetItem(f"{run.duration_sec:.1f}s"))
            self._leaderboard.setItem(i, 5, QTableWidgetItem(run.dataset_name))
            self._leaderboard.setItem(i, 6, QTableWidgetItem(run.timestamp.strftime("%H:%M:%S")))

    def _on_run_selected(self) -> None:
        rows = self._leaderboard.selectionModel().selectedRows()
        if rows and 0 <= rows[0].row() < len(self._runs):
            self._show_run_detail(self._runs[rows[0].row()])

    def _show_run_detail(self, run: ExperimentRun) -> None:
        score_name = self._score_label(run.task)
        primary = self._primary_score(run.task, run.metrics)
        metric_key = {
            "REGRESSION": "r2",
            "TIME_SERIES": "r2",
            "CLASSIFICATION": "f1",
            "CLUSTERING": "silhouette",
        }.get(run.task, "r2")
        self._primary_card.set_metric_key(metric_key)
        self._primary_card.set_value(
            f"{primary:.4f}" if isinstance(primary, float) else "—",
            raw=primary,
            task=run.task,
        )
        self._primary_card.set_title(score_name)
        self._cv_card.set_value(f"{run.cv_mean:.4f}" if run.cv_mean is not None else "—")
        self._duration_card.set_value(f"{run.duration_sec:.1f}s")
        self._rows_card.set_value(f"{run.train_rows:,}")
        self._fill_metrics_table(run.metrics, run.task)
        fill_clusters_table(self._clusters_table, run.metrics.get("cluster_profile"))
        self._detail_tabs.setTabVisible(1, bool(run.metrics.get("cluster_profile")))
        fill_per_class_table(self._per_class_table, run.metrics.get("per_class"))
        fill_backtest_tab(
            self._backtest_table,
            self._backtest_chart,
            (run.eval_artifacts or {}).get("backtest"),
        )
        self._chart_cards = render_charts(
            self._charts_layout, run.eval_artifacts, run.task, self._mode
        )
        verdict = run.verdict or (run.metrics or {}).get("verdict") or {}
        self._verdict_banner.set_verdict(verdict)
        self._selected_run = run
        self._btn_report.setEnabled(True)
        self._btn_explain_ai.setEnabled(True)

    def explain_results(self, provider=None) -> str:
        return run_evaluate_ai_explain(self, provider=provider)

    def selected_run(self) -> ExperimentRun | None:
        return self._selected_run

    def _fill_metrics_table(self, metrics: dict, task: str) -> None:
        rows: list[tuple[str, str, object]] = []
        for key, val in metrics.items():
            if key in _SKIP_METRIC_KEYS:
                continue
            if isinstance(val, float):
                rows.append((key, f"{val:.4f}", val))
            elif isinstance(val, dict):
                continue
            else:
                rows.append((key, str(val), val))
        self._metrics_table.setRowCount(len(rows))
        for i, (key, text, raw) in enumerate(rows):
            self._metrics_table.setItem(i, 0, QTableWidgetItem(key))
            item = QTableWidgetItem(text)
            if isinstance(raw, float):
                color = metric_color(self._mode, key, raw, task)
                item.setForeground(
                    __import__("PyQt6.QtGui", fromlist=["QColor"]).QColor(color)
                )
            self._metrics_table.setItem(i, 1, item)

    def on_show(self) -> None:
        self._refresh_leaderboard()
        if self._runs and not self._leaderboard.selectedItems():
            self._leaderboard.selectRow(0)

    def show_metrics(self, metrics: dict) -> None:
        if not metrics:
            return
        self._empty.hide()
        self._tabs.show()
        for card in (
            self._primary_card,
            self._cv_card,
            self._duration_card,
            self._rows_card,
        ):
            card.show()
        self._fill_metrics_table(metrics, "REGRESSION")
        fill_clusters_table(self._clusters_table, metrics.get("cluster_profile"))
        primary = metrics.get("r2") or metrics.get("f1") or metrics.get("accuracy")
        self._primary_card.set_value(
            f"{primary:.4f}" if isinstance(primary, float) else "—",
            raw=primary if isinstance(primary, float) else None,
        )
        self._primary_card.set_title("Primary metric")
