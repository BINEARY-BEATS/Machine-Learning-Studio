"""Full data exploration page: Table, Profiling, Plots, and Quality issues."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.layout_utils import configure_table_header, constrain_primary_button
from ml_studio.gui.pages.base_page import BasePage
from ml_studio.gui.pages.data_page_helpers import (
    dataset_missing_pct,
    detect_target_column,
    populate_profiling_view,
)
from ml_studio.gui.pages.data_charts_widgets import CleanComboBox
from ml_studio.gui.pages.data_plots_tab import DataPlotsTab
from ml_studio.gui.pages.data_quality_tab import DataQualityTab
from ml_studio.gui.pages.data_table_widgets import (
    DataUnderlineTabs,
    RangeMarkerWidget,
    RichColumnHeader,
    TargetCellDelegate,
)
from ml_studio.gui.widgets.data_table import DataFrameTableModel
from ml_studio.gui.widgets.empty_state import EmptyState
from ml_studio.gui.widgets.loading_overlay import LoadingOverlay
from ml_studio.gui.widgets.search_bar import SearchBar


class DataPage(BasePage):
    """Dataset explorer featuring Table, Profiling, Plots, and Quality issues tabs."""

    def __init__(self, container, parent=None) -> None:
        self._dataset = None
        self._profile = None
        self._mode = ThemeMode.DARK
        self._model = DataFrameTableModel()
        self._range_markers: list[RangeMarkerWidget] = []
        super().__init__(container, parent)

    def _build_ui(self) -> None:
        self._layout.setContentsMargins(20, 14, 20, 14)
        self._layout.setSpacing(12)
        self._layout.addLayout(self._build_header())
        self._table_tab = self._build_table_tab()
        self._profiling_tab = self._build_profiling_tab()
        self._plots_tab = DataPlotsTab(mode=self._mode)
        self._plots_host = self._plots_tab
        self._plots_layout = self._plots_tab.layout()
        self._quality_tab = DataQualityTab(mode=self._mode)
        self._quality_tab.fix_requested.connect(self._goto_prepare)
        self._issues_table = self._make_compat_issues_table()
        self._tabs = DataUnderlineTabs(
            [
                ("Table", self._table_tab),
                ("Profiling", self._profiling_tab),
                ("Plots", self._plots_tab),
                ("Quality issues", self._quality_tab),
            ],
            mode=self._mode,
        )
        self._layout.addWidget(self._tabs, 1)
        self._build_empty_and_overlay()

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        left = QVBoxLayout()
        left.setSpacing(4)
        title = QLabel("Data")
        title.setObjectName("DataPageTitle")
        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)
        self._dataset_pill = QLabel("")
        self._dataset_pill.setObjectName("DataDatasetPill")
        self._dataset_pill.hide()
        self._dataset_meta = QLabel("")
        self._dataset_meta.setObjectName("DataMetaText")
        meta_row.addWidget(self._dataset_pill)
        meta_row.addWidget(self._dataset_meta)
        meta_row.addStretch(1)
        left.addWidget(title)
        left.addLayout(meta_row)

        self._optimize_btn = QPushButton("Optimize memory")
        self._optimize_btn.setObjectName("DataGhostBtn")
        self._profile_btn = QPushButton("Refresh profile")
        self._profile_btn.setObjectName("DataGhostBtn")
        self._import_btn = QPushButton("Import")
        self._import_btn.setObjectName("PrimaryButton")
        constrain_primary_button(self._import_btn)
        self._import_btn.setMinimumWidth(84)
        row.addLayout(left, 1)
        for btn in (self._optimize_btn, self._profile_btn, self._import_btn):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(btn, alignment=Qt.AlignmentFlag.AlignBottom)
        return row

    def _build_table_tab(self) -> QWidget:
        wrap = QWidget()
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)
        col.addLayout(self._build_filter_bar())

        card = QFrame()
        card.setObjectName("DataTableCard")
        card_col = QVBoxLayout(card)
        card_col.setContentsMargins(0, 0, 0, 0)
        card_col.setSpacing(0)
        self._setup_table_view()
        card_col.addWidget(self._table_view, 1)
        card_col.addWidget(self._build_table_footer())
        col.addWidget(card, 1)
        return wrap

    def _build_filter_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(10)
        self._search = SearchBar("Filter rows…")
        self._search.setProperty("rectSearch", "true")
        self._search.search_changed.connect(self._on_filter_changed)
        self._column_filter = CleanComboBox(mode=self._mode)
        self._column_filter.addItem("All columns")
        self._column_filter.currentIndexChanged.connect(self._on_filter_changed)
        self._row_count_label = QLabel("Showing 0 of 0 rows")
        self._row_count_label.setObjectName("DataMetaText")
        bar.addWidget(self._search, 1)
        bar.addWidget(self._column_filter)
        bar.addWidget(self._row_count_label)
        return bar

    def _setup_table_view(self) -> None:
        self._table_view = QTableView()
        self._table_view.setObjectName("DataGridView")
        self._table_view.setModel(self._model)
        self._rich_header = RichColumnHeader(mode=self._mode, parent=self._table_view)
        self._table_view.setHorizontalHeader(self._rich_header)
        self._cell_delegate = TargetCellDelegate(mode=self._mode, parent=self._table_view)
        self._table_view.setItemDelegate(self._cell_delegate)
        self._table_view.setSortingEnabled(True)
        self._table_view.setAlternatingRowColors(True)
        self._table_view.setShowGrid(False)
        self._table_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table_view.verticalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._table_view.verticalHeader().setFixedWidth(44)
        self._table_view.verticalHeader().setDefaultSectionSize(32)
        corner = self._table_view.findChild(QAbstractButton)
        if corner is not None:
            corner.setText("#")
            c_lay = QHBoxLayout(corner)
            c_lay.setContentsMargins(0, 0, 6, 0)
            c_lbl = QLabel("#")
            c_lbl.setObjectName("DataMetaText")
            c_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            c_lay.addWidget(c_lbl)
        self._table_view.verticalScrollBar().valueChanged.connect(lambda _v: self._update_range_footer())
        self._table_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def _build_table_footer(self) -> QFrame:
        foot = QFrame()
        foot.setObjectName("DataTableFooter")
        row = QHBoxLayout(foot)
        row.setContentsMargins(14, 8, 14, 8)
        self._range_label = QLabel("Rows 0 of 0")
        self._range_label.setObjectName("DataMetaText")
        hint = QLabel("Click a column header to sort")
        hint.setObjectName("DataMetaText")
        row.addWidget(self._range_label)
        row.addStretch(1)
        row.addWidget(hint)
        return foot

    def _build_profiling_tab(self) -> QWidget:
        wrap = QWidget()
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)
        col.addLayout(self._build_kpi_row())
        card = QFrame()
        card.setObjectName("DataTableCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(0, 0, 0, 0)
        self._profile_table = self._make_profile_table()
        c_lay.addWidget(self._profile_table, 1)
        col.addWidget(card, 1)
        note = QLabel(
            "The marker shows where the mean sits between min and max. "
            "A marker near the left edge means a long right tail."
        )
        note.setObjectName("DataMetaText")
        col.addWidget(note)
        return wrap

    def _build_kpi_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)
        self._kpi_labels: dict[str, QLabel] = {}
        c1, v1, s1 = self._make_kpi_card("NUMERIC COLUMNS", "0", "of 0", "DataKpiNumber")
        c2, v2, _ = self._make_kpi_card("MISSING VALUES", "0.0%", "", "DataKpiPrimary")
        c3, v3, _ = self._make_kpi_card("WIDEST SPREAD", "—", "", "DataKpiHeadline")
        self._kpi_labels = {"num_val": v1, "num_sub": s1, "miss_val": v2, "spread_lbl": v3}
        for card in (c1, c2, c3):
            row.addWidget(card, 1)
        return row

    def _make_kpi_card(self, eyebrow: str, val: str, sub: str, obj_name: str) -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("DataKpiCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(16, 12, 16, 12)
        col.setSpacing(6)
        ey = QLabel(eyebrow)
        ey.setObjectName("DataKpiEyebrow")
        v_row = QHBoxLayout()
        v_row.setSpacing(8)
        v_lbl = QLabel(val)
        v_lbl.setObjectName(obj_name)
        s_lbl = QLabel(sub)
        s_lbl.setObjectName("DataMetaText")
        v_row.addWidget(v_lbl)
        if sub:
            v_row.addWidget(s_lbl, alignment=Qt.AlignmentFlag.AlignBottom)
        v_row.addStretch(1)
        col.addWidget(ey)
        col.addLayout(v_row)
        return card, v_lbl, s_lbl

    def _make_profile_table(self) -> QTableWidget:
        tbl = QTableWidget()
        tbl.setObjectName("ProfileTable")
        headers = ["Column", "Type", "Missing", "Unique", "Min", "Max", "Mean", "Median", "Std", "Mean within range"]
        tbl.setColumnCount(len(headers))
        for i, h_txt in enumerate(headers):
            it = QTableWidgetItem(h_txt)
            align = Qt.AlignmentFlag.AlignRight if 2 <= i <= 8 else (Qt.AlignmentFlag.AlignCenter if i in (1, 9) else Qt.AlignmentFlag.AlignLeft)
            it.setTextAlignment(int(align | Qt.AlignmentFlag.AlignVCenter))
            tbl.setHorizontalHeaderItem(i, it)
        configure_table_header(tbl.horizontalHeader(), contents_cols=(1, 2, 3, 4, 5, 6, 7, 8), stretch_cols=(0, 9))
        tbl.verticalHeader().setVisible(False)
        tbl.setShowGrid(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        return tbl

    def _make_compat_issues_table(self) -> QTableWidget:
        tbl = QTableWidget()
        tbl.setColumnCount(5)
        tbl.setHorizontalHeaderLabels(["Severity", "Type", "Column", "Details", "Action"])
        tbl.hide()
        return tbl

    def _build_empty_and_overlay(self) -> None:
        self._empty = EmptyState(
            "No dataset loaded",
            "Import a CSV, Excel, Parquet, or JSON file to explore your data.",
            icon_name="import",
        )
        self._empty_import_btn = QPushButton("Import dataset")
        self._empty_import_btn.setObjectName("PrimaryButton")
        constrain_primary_button(self._empty_import_btn)
        self._empty.set_action(self._empty_import_btn)
        self._error_label = QLabel("")
        self._error_label.setObjectName("ErrorBanner")
        self._error_label.hide()
        self._layout.addWidget(self._error_label)
        self._layout.addWidget(self._empty, 1)
        self._overlay = LoadingOverlay(parent=self)
        self._tabs.hide()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._empty.set_theme_mode(mode)
        self._tabs.set_theme_mode(mode)
        self._column_filter.set_theme_mode(mode)
        self._rich_header.set_theme_mode(mode)
        self._cell_delegate.set_theme_mode(mode)
        self._plots_tab.set_theme_mode(mode)
        self._quality_tab.set_theme_mode(mode)
        for marker in self._range_markers:
            marker.set_theme_mode(mode)

    def set_loading(self, active: bool, message: str = "Loading dataset…") -> None:
        if active:
            self._overlay.set_message(message)
            self._overlay.show_overlay()
        else:
            self._overlay.hide_overlay()

    def show_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_label.show()

    def clear_error(self) -> None:
        self._error_label.hide()

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._profile = None
        self.clear_error()
        if dataset is None:
            self._model.set_dataframe(pd.DataFrame())
            self._dataset_pill.hide()
            self._dataset_meta.setText("")
            self._empty.show()
            self._tabs.hide()
            self._tabs.set_issues_count(0)
            self._clear_profile_tables()
            self._update_row_count_label()
            return
        self._empty.hide()
        self._tabs.show()
        df = dataset.dataframe
        self._model.set_dataframe(df)
        self._configure_table_columns(df)
        self._sync_header_meta(dataset, df)
        self._sync_column_filter(df)
        self._search.blockSignals(True)
        self._search.clear()
        self._search.blockSignals(False)
        self._update_row_count_label()
        self._clear_profile_tables()

    def _configure_table_columns(self, df: pd.DataFrame) -> None:
        hdr = self._table_view.horizontalHeader()
        mode = QHeaderView.ResizeMode.Stretch if len(df.columns) <= 12 else QHeaderView.ResizeMode.Interactive
        for i in range(len(df.columns)):
            hdr.setSectionResizeMode(i, mode)
        self._sync_target_highlight()

    def _sync_header_meta(self, dataset, df: pd.DataFrame) -> None:
        name = getattr(dataset, "name", "")
        self._dataset_pill.setText(name if isinstance(name, str) and name else "dataset")
        self._dataset_pill.setVisible(True)
        rows, cols = len(df), len(df.columns)
        miss = dataset_missing_pct(df)
        mem = getattr(dataset, "memory_bytes", None)
        mb = mem / (1024 * 1024) if isinstance(mem, (int, float)) else df.memory_usage(deep=True).sum() / (1024 * 1024)
        self._dataset_meta.setText(f"{rows:,} rows × {cols} columns  ·  {miss:.0f}% missing  ·  {mb:.1f} MB")

    def _sync_column_filter(self, df: pd.DataFrame) -> None:
        self._column_filter.blockSignals(True)
        self._column_filter.clear()
        self._column_filter.addItem("All columns")
        self._column_filter.addItems([str(c) for c in df.columns])
        self._column_filter.blockSignals(False)

    def _sync_target_highlight(self) -> None:
        if self._dataset is None:
            return
        df = self._dataset.dataframe
        target = detect_target_column(self._dataset, self.window())
        dtypes = [str(df[c].dtype) for c in df.columns]
        self._rich_header.set_schema_meta(dtypes, target)
        cols = [str(c) for c in df.columns]
        self._cell_delegate.set_target_column_index(cols.index(target) if target in cols else None)
        self._table_view.viewport().update()

    def _filter_column_name(self) -> str | None:
        return None if self._column_filter.currentIndex() <= 0 else self._column_filter.currentText()

    def _on_filter_changed(self, *_args) -> None:
        self._model.apply_filter(self._search.text(), column=self._filter_column_name())
        self._update_row_count_label()

    def _update_row_count_label(self) -> None:
        shown = self._model.visible_rows
        total = self._model.total_rows
        self._row_count_label.setText(f"Showing {shown:,} of {total:,} rows")
        self._update_range_footer()

    def _update_range_footer(self) -> None:
        total = self._model.visible_rows
        if total <= 0:
            self._range_label.setText("Rows 0 of 0")
            return
        first = max(1, self._table_view.rowAt(4) + 1)
        last_vis = self._table_view.rowAt(max(4, self._table_view.viewport().height() - 4))
        last = total if last_vis < 0 else min(total, last_vis + 1)
        self._range_label.setText(f"Rows {first:,}–{last:,} of {total:,}")

    def _clear_profile_tables(self) -> None:
        self._profile_table.setRowCount(0)
        self._issues_table.setRowCount(0)
        self._tabs.set_issues_count(0)
        self._quality_tab.set_issues([], None)
        self._refresh_plots()

    def _refresh_plots(self) -> None:
        if self._dataset is None:
            self._plots_tab.set_data(None, None)
            return
        target = detect_target_column(self._dataset, self.window())
        self._plots_tab.set_data(self._dataset.dataframe, target)

    def apply_profile_result(self, result) -> None:
        """Apply async profiling worker output to Profiling, Plots, and Quality tabs."""
        profile, issues = self._unpack_profile_result(result)
        if profile is None:
            return
        self._profile = profile
        target = detect_target_column(self._dataset, self.window()) if self._dataset else None
        populate_profiling_view(self._profile_table, profile, target, self._mode, self._kpi_labels, self._range_markers)
        self._quality_tab.set_issues(issues, profile)
        self._tabs.set_issues_count(len(issues))
        self._sync_compat_issues_table(issues)
        self._refresh_plots()

    def _unpack_profile_result(self, result) -> tuple:
        if isinstance(result, dict):
            return result.get("profile"), result.get("issues") or []
        issues = []
        if self._dataset is not None:
            from ml_studio.core.profiling import detect_quality_issues

            issues = detect_quality_issues(self._dataset)
        return result, issues

    def _sync_compat_issues_table(self, issues: list[dict]) -> None:
        self._issues_table.setRowCount(len(issues))
        for i, iss in enumerate(issues):
            self._issues_table.setItem(i, 0, QTableWidgetItem(str(iss.get("severity", ""))))
            self._issues_table.setItem(i, 1, QTableWidgetItem(str(iss.get("type", ""))))
            self._issues_table.setItem(i, 2, QTableWidgetItem(str(iss.get("column", "—"))))

    def _goto_prepare(self, _col: str = "") -> None:
        win = self.window()
        if hasattr(win, "_navigate"):
            win._navigate("prepare")

    def on_show(self) -> None:
        self._sync_target_highlight()
        if self._dataset is not None:
            target = detect_target_column(self._dataset, self.window())
            if target != self._plots_tab._target_col:
                self._plots_tab.set_data(self._dataset.dataframe, target)
        self._update_range_footer()

    def _populate_profile(self) -> None:
        if not self._dataset:
            return
        from ml_studio.core.profiling import profile_dataset

        profile = profile_dataset(self._dataset)
        self.apply_profile_result({"profile": profile, "issues": list(profile.issues or [])})
