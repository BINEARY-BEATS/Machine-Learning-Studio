"""Interactive Plots tab: Histogram, Correlations, Missingness, Scatter, Box/Outliers."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode
from ml_studio.gui.pages.data_charts_widgets import (
    CleanComboBox,
    DistributionHistogramWidget,
)
from ml_studio.gui.pages.data_corr_dialog import FullCorrelationDialog
from ml_studio.gui.pages.data_plots_cards import (
    ClickableCorrRow,
    build_box_card,
    build_scatter_card,
    make_mini_pill,
    make_panel_card,
    populate_correlations_list,
    populate_missingness_chips,
    set_pill_active,
)


class DataPlotsTab(QWidget):
    """Scrollable multi-chart EDA explorer with cross-filtered interactive charts."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._df: pd.DataFrame = pd.DataFrame()
        self._target_col: str | None = None
        self._bins = 24
        self._box_single_mode = False
        self._corr_rows: list[ClickableCorrRow] = []
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.viewport().setAutoFillBackground(False)
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 4)
        col.setSpacing(16)
        col.addLayout(self._build_top_row())
        col.addLayout(self._build_bottom_row())
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

    def _build_top_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self._build_hist_card(), 58)
        right = QVBoxLayout()
        right.setSpacing(16)
        right.addWidget(self._build_corr_card(), 1)
        right.addWidget(self._build_missing_card())
        row.addLayout(right, 42)
        return row

    def _build_bottom_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)
        sc_card, sc = build_scatter_card(self._mode, lambda _t: self._refresh_scatter(), self._toggle_trendline)
        self._scatter_title = sc["title"]
        self._scatter_r_chip = sc["r_chip"]
        self._sx_combo, self._sy_combo = sc["sx"], sc["sy"]
        self._trend_pill, self._scatter_widget = sc["trend"], sc["plot"]
        bx_card, bx = build_box_card(self._mode, self._set_box_mode, self._select_hist_col)
        self._box_title, self._box_all_pill = bx["title"], bx["all"]
        self._box_sel_pill, self._box_widget = bx["sel"], bx["plot"]
        row.addWidget(sc_card, 1)
        row.addWidget(bx_card, 1)
        return row

    def _build_hist_card(self) -> QFrame:
        card, col, ey, self._hist_title = make_panel_card("HISTOGRAM", "Distribution")
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(ey)
        titles.addWidget(self._hist_title)
        hdr.addLayout(titles)
        hdr.addStretch(1)
        self._mean_chip = QLabel("mean —")
        self._mean_chip.setObjectName("DataStatChip")
        self._med_chip = QLabel("median —")
        self._med_chip.setObjectName("DataStatChip")
        self._col_combo = CleanComboBox(mode=self._mode)
        self._col_combo.setMinimumWidth(0)
        self._col_combo.setMaximumWidth(160)
        self._col_combo.currentTextChanged.connect(self._on_hist_col_changed)
        hdr.addWidget(self._mean_chip)
        hdr.addWidget(self._med_chip)
        hdr.addWidget(self._col_combo)
        col.addLayout(hdr)
        col.addLayout(self._build_hist_controls())
        self._hist_widget = DistributionHistogramWidget(mode=self._mode)
        self._hist_widget.hover_changed.connect(self._on_hist_hover)
        col.addWidget(self._hist_widget, 1)
        return card

    def _build_hist_controls(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel("Bins:")
        lbl.setObjectName("DataMetaText")
        row.addWidget(lbl)
        self._bin_pills: dict[int, QPushButton] = {}
        for b in (12, 24, 36):
            p = make_mini_pill(str(b), active=(b == self._bins))
            p.clicked.connect(lambda _c=False, cnt=b: self._set_bins(cnt))
            self._bin_pills[b] = p
            row.addWidget(p)
        self._markers_pill = make_mini_pill("Mean / median lines", active=True)
        self._markers_pill.clicked.connect(self._toggle_markers)
        row.addSpacing(8)
        row.addWidget(self._markers_pill)
        row.addStretch(1)
        self._hist_hover_lbl = QLabel("Hover bars to inspect bins")
        self._hist_hover_lbl.setObjectName("DataMetaText")
        row.addWidget(self._hist_hover_lbl)
        return row

    def _build_corr_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DataPanelCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(18, 16, 18, 14)
        col.setSpacing(8)
        hdr = QHBoxLayout()
        self._corr_eyebrow = QLabel("CORRELATION")
        self._corr_eyebrow.setObjectName("DataKpiEyebrow")
        self._corr_anchor_combo = CleanComboBox(mode=self._mode)
        self._corr_anchor_combo.setMinimumWidth(0)
        self._corr_anchor_combo.setMaximumWidth(142)
        self._corr_anchor_combo.currentTextChanged.connect(lambda _t: self._populate_correlations())
        btn = QPushButton("Full matrix →")
        btn.setObjectName("DataLinkBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(self._open_full_matrix)
        hdr.addWidget(self._corr_eyebrow)
        hdr.addStretch(1)
        hdr.addWidget(self._corr_anchor_combo)
        hdr.addWidget(btn)
        self._corr_list_box = QVBoxLayout()
        self._corr_list_box.setSpacing(5)
        col.addLayout(hdr)
        col.addLayout(self._corr_list_box)
        col.addStretch(1)
        return card

    def _build_missing_card(self) -> QFrame:
        card, col, ey, self._miss_headline = make_panel_card("MISSINGNESS", "No missing values")
        self._miss_headline.setObjectName("DataKpiHeadline")
        self._miss_chips_box = QVBoxLayout()
        self._miss_chips_box.setSpacing(6)
        col.addWidget(ey)
        col.addWidget(self._miss_headline)
        col.addLayout(self._miss_chips_box)
        return card

    def set_data(self, df: pd.DataFrame | None, target_col: str | None = None) -> None:
        self._df = df if df is not None else pd.DataFrame()
        self._target_col = target_col
        all_cols = [str(c) for c in self._df.columns]
        num_cols = [str(c) for c in self._df.select_dtypes(include="number").columns]
        self._set_combo_items(self._col_combo, all_cols)
        self._set_combo_items(self._corr_anchor_combo, num_cols, preferred=target_col)
        self._set_combo_items(self._sx_combo, num_cols, preferred=num_cols[0] if num_cols else None)
        y_pref = target_col if target_col in num_cols else (num_cols[-1] if num_cols else None)
        self._set_combo_items(self._sy_combo, num_cols, preferred=y_pref)
        self._on_hist_col_changed(self._col_combo.currentText())
        self._populate_correlations()
        self._populate_missingness()
        self._refresh_scatter()
        self._refresh_boxplot()

    def _set_combo_items(self, combo: QComboBox, items: list[str], preferred: str | None = None) -> None:
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(items)
        if preferred and preferred in items:
            combo.setCurrentText(preferred)
        combo.blockSignals(False)

    def _select_hist_col(self, col_name: str) -> None:
        if col_name in [self._col_combo.itemText(i) for i in range(self._col_combo.count())]:
            self._col_combo.setCurrentText(col_name)

    def _select_pair(self, x_col: str, y_col: str) -> None:
        self._set_combo_items(self._sx_combo, [self._sx_combo.itemText(i) for i in range(self._sx_combo.count())], x_col)
        self._set_combo_items(self._sy_combo, [self._sy_combo.itemText(i) for i in range(self._sy_combo.count())], y_col)
        self._refresh_scatter()
        self._select_hist_col(x_col)

    def _set_bins(self, count: int) -> None:
        self._bins = count
        for k, btn in self._bin_pills.items():
            set_pill_active(btn, k == count)
        self._on_hist_col_changed(self._col_combo.currentText())

    def _toggle_markers(self) -> None:
        nxt = self._markers_pill.property("active") != "true"
        set_pill_active(self._markers_pill, nxt)
        self._hist_widget.set_show_markers(nxt)

    def _toggle_trendline(self) -> None:
        nxt = self._trend_pill.property("active") != "true"
        set_pill_active(self._trend_pill, nxt)
        self._scatter_widget.set_show_trend(nxt)

    def _set_box_mode(self, single: bool) -> None:
        self._box_single_mode = single
        set_pill_active(self._box_all_pill, not single)
        set_pill_active(self._box_sel_pill, single)
        self._refresh_boxplot()

    def _on_hist_hover(self, text: str) -> None:
        self._hist_hover_lbl.setText(text or "Hover bars to inspect bins")

    def _on_hist_col_changed(self, col_name: str) -> None:
        if not col_name or col_name not in self._df.columns:
            self._hist_title.setText("Distribution")
            self._mean_chip.setText("mean —")
            self._med_chip.setText("median —")
            self._hist_widget.set_series(None)
            return
        series = self._df[col_name]
        self._hist_title.setText(f"Distribution of {col_name}")
        if pd.api.types.is_numeric_dtype(series):
            num = pd.to_numeric(series, errors="coerce").dropna()
            self._mean_chip.setText(f"mean {num.mean():.4g}" if len(num) else "mean —")
            self._med_chip.setText(f"median {num.median():.4g}" if len(num) else "median —")
        else:
            self._mean_chip.setText(f"{series.nunique(dropna=True)} unique")
            top = series.mode().iloc[0] if not series.mode().empty else "—"
            self._med_chip.setText(f"top {str(top)[:12]}")
        self._hist_widget.set_series(series, bins=self._bins)
        if self._box_single_mode:
            self._refresh_boxplot()

    def _populate_correlations(self) -> None:
        populate_correlations_list(
            self._corr_list_box,
            self._corr_rows,
            self._corr_eyebrow,
            self._corr_anchor_combo,
            self._df,
            self._target_col,
            self._mode,
            self._select_pair,
        )
        card_w = self._corr_list_box.parentWidget()
        if card_w is not None:
            card_w.setMinimumHeight(max(190, 90 + len(self._corr_rows) * 28))
            card_w.updateGeometry()

    def _populate_missingness(self) -> None:
        populate_missingness_chips(
            self._miss_chips_box,
            self._miss_headline,
            self._df,
            self._mode,
            self._select_hist_col,
        )

    def _refresh_scatter(self) -> None:
        xc, yc = self._sx_combo.currentText(), self._sy_combo.currentText()
        if not xc or not yc or xc not in self._df.columns or yc not in self._df.columns:
            self._scatter_title.setText("Scatter plot")
            self._scatter_r_chip.setText("r —")
            self._scatter_widget.set_data(None, None)
            return
        self._scatter_title.setText(f"{xc} vs {yc}")
        hue = self._df[self._target_col] if self._target_col in self._df.columns else None
        self._scatter_r_chip.setText(self._scatter_widget.set_data(self._df[xc], self._df[yc], hue))

    def _refresh_boxplot(self) -> None:
        col = self._col_combo.currentText() if self._box_single_mode else None
        self._box_title.setText(f"Spread of {col}" if col else "Quartile spread (1.5×IQR)")
        self._box_widget.set_dataframe(self._df, col_filter=col)

    def _open_full_matrix(self) -> None:
        num = self._df.select_dtypes(include="number")
        if num.shape[1] < 2:
            return
        dlg = FullCorrelationDialog(num.corr(), mode=self._mode, parent=self)
        dlg.pair_selected.connect(lambda x, y: (self._select_pair(x, y), dlg.accept()))
        dlg.exec()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._hist_widget.set_theme_mode(mode)
        self._scatter_widget.set_theme_mode(mode)
        self._box_widget.set_theme_mode(mode)
        for cb in (self._col_combo, self._corr_anchor_combo, self._sx_combo, self._sy_combo):
            cb.set_theme_mode(mode)
        for rw in self._corr_rows:
            rw.bar.set_theme_mode(mode)
        self._populate_missingness()
