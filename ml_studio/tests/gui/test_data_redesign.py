"""Tests for the redesigned interactive 4-tab Data page and EDA plots."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.app.theme import ThemeMode, build_stylesheet
from ml_studio.core.dataset import Dataset
from ml_studio.core.profiling import profile_dataset
from ml_studio.gui.pages.data_corr_dialog import FullCorrelationDialog
from ml_studio.gui.pages.data_page import DataPage


def _sample_dataset() -> Dataset:
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "sepal length (cm)": rng.uniform(4.3, 7.9, size=n).astype("float32"),
        "AveRooms": np.concatenate([rng.normal(5.0, 1.0, size=n - 3), [80.0, 100.0, 120.0]]).astype("float32"),
        "Region": pd.Series(["North", "South", "East"] * 40, dtype="object"),
        "MedHouseVal": np.linspace(1.0, 5.0, n).astype("float32"),
    })
    return Dataset(name="california_housing", _dataframe=df, target_column="MedHouseVal")


def test_data_stylesheet_contains_data_selectors():
    for mode in (ThemeMode.DARK, ThemeMode.LIGHT):
        qss = build_stylesheet(mode)
        for sel in (
            "#DataPageTitle",
            "#DataTabBtn",
            "#DataTableCard",
            "#DataKpiCard",
            "#DataPanelCard",
            "#QualityFilterPill",
            "#PlotMiniPill",
        ):
            assert sel in qss


def test_data_page_all_four_tabs_populate_and_filter(qtbot):
    page = DataPage(AppContainer(AppConfig()))
    qtbot.addWidget(page)
    ds = _sample_dataset()
    prof = profile_dataset(ds, use_cache=False)

    page.set_dataset(ds)
    page.apply_profile_result({"profile": prof, "issues": list(prof.issues or [])})

    # Header & tabs
    assert page._dataset_pill.text() == "california_housing"
    assert "120 rows × 4 columns" in page._dataset_meta.text()
    assert page._tabs._issue_badge.text() == str(len(prof.issues))

    # Table tab target highlight
    assert page._rich_header._target_col == "MedHouseVal"
    assert page._cell_delegate._target_index == 3
    assert "Showing 120 of 120 rows" in page._row_count_label.text()

    # Profiling KPIs and RangeMarkerWidget
    assert page._kpi_labels["num_val"].text() == "3"
    assert page._kpi_labels["miss_val"].text() == "0.0%"
    assert "AveRooms" in page._kpi_labels["spread_lbl"].text()
    assert page._profile_table.rowCount() == 4
    assert len(page._range_markers) == 3

    # Plots interactive histogram (bins, markers, categorical)
    plots = page._plots_tab
    assert plots._hist_title.text() == "Distribution of sepal length (cm)"
    plots._bin_pills[12].click()
    assert plots._bins == 12
    plots._markers_pill.click()
    assert not plots._hist_widget._show_markers
    plots._col_combo.setCurrentText("Region")
    assert plots._hist_widget._cat_labels == ["North", "South", "East"]

    # Correlations click & anchor switch
    assert "CORRELATION WITH MEDHOUSEVAL" == plots._corr_eyebrow.text()
    if plots._corr_rows:
        plots._corr_rows[0].clicked.emit("sepal length (cm)")
        assert plots._sx_combo.currentText() == "sepal length (cm)"

    # Scatter & Box plots
    assert "r =" in plots._scatter_r_chip.text()
    plots._trend_pill.click()
    assert not plots._scatter_widget._show_trend
    plots._box_sel_pill.click()
    assert plots._box_single_mode is True
    assert len(plots._box_widget._rows) <= 1

    # Quality tab filters
    qt = page._quality_tab
    assert qt._grid.count() >= 1
    fixed = []
    qt.fix_requested.connect(fixed.append)
    if "high_skew" in qt._filter_buttons:
        qt._filter_buttons["high_skew"].click()
        assert qt._active_filter == "high_skew"
    if prof.issues:
        first_col = str(prof.issues[0].get("column") or "Dataset")
        qt.fix_requested.emit(first_col)
        assert fixed == [first_col]

    # Theme round-trip
    page.set_theme_mode(ThemeMode.LIGHT)
    assert page._mode == ThemeMode.LIGHT
    page.set_theme_mode(ThemeMode.DARK)
    assert page._mode == ThemeMode.DARK


def test_full_correlation_dialog_sizes_headers_and_emits_pair(qtbot):
    df = _sample_dataset().dataframe[["sepal length (cm)", "AveRooms", "MedHouseVal"]]
    dlg = FullCorrelationDialog(df.corr(), mode=ThemeMode.DARK)
    qtbot.addWidget(dlg)

    assert dlg._table.verticalHeader().width() >= 110
    assert dlg._table.rowCount() == 3
    picked = []
    dlg.pair_selected.connect(lambda x, y: picked.append((x, y)))
    dlg._on_cell_clicked(0, 2)
    assert picked == [("MedHouseVal", "sepal length (cm)")]
