"""Quality issues tab with category filter pills and 2-column column-grouped cards."""

from __future__ import annotations

from collections import OrderedDict

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode

_FRIENDLY_COPY = {
    "high_skew": "Strongly right-skewed. A log transform often helps.",
    "heavy_outliers": "Extreme values far from the typical range. Consider clipping or robust scaling.",
}


def _issue_label(issue_type: str) -> str:
    return {
        "high_skew": "High skew",
        "heavy_outliers": "Heavy outliers",
        "missing": "Missing",
        "duplicates": "Duplicates",
        "leakage": "Leakage",
        "constant": "Constant",
        "near-constant": "Near-constant",
        "high_cardinality": "High cardinality",
    }.get(issue_type, issue_type.replace("_", " ").capitalize())


class DataQualityTab(QWidget):
    """Grouped column quality cards with severity pills, filter chips, and Prepare jump."""

    fix_requested = pyqtSignal(str)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._issues: list[dict] = []
        self._col_meta: dict[str, object] = {}
        self._active_filter = "all"
        self._filter_buttons: dict[str, QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(8)
        self._filter_row = QHBoxLayout()
        self._filter_row.setSpacing(8)
        self._summary_lbl = QLabel("0 warnings · 0 errors · 0 columns affected")
        self._summary_lbl.setObjectName("DataMetaText")
        top.addLayout(self._filter_row)
        top.addStretch(1)
        top.addWidget(self._summary_lbl)
        root.addLayout(top)

        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.viewport().setAutoFillBackground(False)
        body = QWidget()
        self._grid = QGridLayout(body)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(14)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1)
        self._scroll.setWidget(body)
        root.addWidget(self._scroll, 1)

    def set_issues(self, issues: list[dict], profile=None) -> None:
        self._issues = list(issues or [])
        cols = getattr(profile, "columns", None) or []
        self._col_meta = {c.name: c for c in cols}
        self._active_filter = "all"
        self._rebuild_filters()
        self._render_cards()

    def _rebuild_filters(self) -> None:
        self._clear_layout(self._filter_row)
        self._filter_buttons.clear()
        counts: OrderedDict[str, int] = OrderedDict()
        for iss in self._issues:
            t = str(iss.get("type") or "other")
            counts[t] = counts.get(t, 0) + 1
        self._add_filter_pill("all", f"All {len(self._issues)}")
        for issue_type, cnt in counts.items():
            self._add_filter_pill(issue_type, f"{_issue_label(issue_type)} {cnt}")
        warns = sum(1 for i in self._issues if str(i.get("severity", "")).lower() == "warning")
        errs = sum(1 for i in self._issues if str(i.get("severity", "")).lower() in ("error", "critical"))
        cols = {str(i.get("column") or "Dataset") for i in self._issues}
        self._summary_lbl.setText(f"{warns} warnings · {errs} errors · {len(cols)} columns affected")

    def _add_filter_pill(self, key: str, label: str) -> None:
        btn = QPushButton(label)
        btn.setObjectName("QualityFilterPill")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setProperty("active", "true" if key == self._active_filter else "false")
        btn.clicked.connect(lambda _c=False, k=key: self._select_filter(k))
        self._filter_buttons[key] = btn
        self._filter_row.addWidget(btn)

    def _select_filter(self, key: str) -> None:
        self._active_filter = key
        for k, btn in self._filter_buttons.items():
            btn.setProperty("active", "true" if k == key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._render_cards()

    def _render_cards(self) -> None:
        self._clear_layout(self._grid)
        filtered = [
            i for i in self._issues
            if self._active_filter == "all" or i.get("type") == self._active_filter
        ]
        if not filtered:
            self._grid.addWidget(self._build_clean_card(), 0, 0, 1, 2)
            return
        grouped: OrderedDict[str, list[dict]] = OrderedDict()
        for iss in filtered:
            col = str(iss.get("column") or "Dataset")
            grouped.setdefault(col, []).append(iss)
        for idx, (col_name, col_issues) in enumerate(grouped.items()):
            card = self._build_column_card(col_name, col_issues)
            self._grid.addWidget(card, idx // 2, idx % 2)
        self._grid.setRowStretch(len(grouped) // 2 + 1, 1)

    def _build_clean_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("DataPanelCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(20, 20, 20, 20)
        col.setSpacing(6)
        t = QLabel("No quality issues detected")
        t.setObjectName("DataPanelTitle")
        d = QLabel("Columns look balanced with no detected missingness, leakage, or extreme skew alerts.")
        d.setObjectName("DataMetaText")
        d.setWordWrap(True)
        col.addWidget(t)
        col.addWidget(d)
        return card

    def _build_column_card(self, col_name: str, issues: list[dict]) -> QFrame:
        card = QFrame()
        card.setObjectName("DataPanelCard")
        col = QVBoxLayout(card)
        col.setContentsMargins(18, 16, 18, 16)
        col.setSpacing(10)
        col.addLayout(self._card_header(col_name))
        for iss in issues:
            col.addWidget(self._build_issue_row(col_name, iss))
        col.addStretch(1)
        fix_btn = QPushButton("Fix in Prepare →")
        fix_btn.setObjectName("PrimaryButton")
        fix_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        fix_btn.clicked.connect(lambda _c=False, c=col_name: self.fix_requested.emit(c))
        col.addWidget(fix_btn)
        return card

    def _card_header(self, col_name: str) -> QHBoxLayout:
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        name_lbl = QLabel(col_name)
        name_lbl.setObjectName("DataPanelTitle")
        hdr.addWidget(name_lbl)
        meta = self._col_meta.get(col_name)
        if meta is not None:
            dt = QLabel(str(getattr(meta, "dtype", "")))
            dt.setObjectName("DataTypeChip")
            hdr.addWidget(dt)
        hdr.addStretch(1)
        stat_txt = self._stat_context_text(meta)
        if stat_txt:
            stat = QLabel(stat_txt)
            stat.setObjectName("DataMetaText")
            hdr.addWidget(stat)
        return hdr

    @staticmethod
    def _stat_context_text(meta) -> str:
        if meta is None:
            return ""
        mx, mean = getattr(meta, "max", None), getattr(meta, "mean", None)
        if isinstance(mx, (int, float)) and isinstance(mean, (int, float)):
            return f"max {mx:.4g} vs mean {mean:.4g}"
        return f"{getattr(meta, 'unique', 0):,} unique"

    def _build_issue_row(self, col_name: str, iss: dict) -> QFrame:
        row_frame = QFrame()
        row_frame.setObjectName("QualityIssueRow")
        row = QHBoxLayout(row_frame)
        row.setContentsMargins(0, 10, 0, 6)
        row.setSpacing(12)
        sev = str(iss.get("severity") or "warning").lower()
        pill = QLabel(sev.upper())
        pill.setObjectName("QualityErrPill" if sev in ("error", "critical") else "QualityWarnPill")
        row.addWidget(pill, alignment=Qt.AlignmentFlag.AlignTop)
        mid = QVBoxLayout()
        mid.setSpacing(2)
        t_lbl = QLabel(str(iss.get("type") or ""))
        t_lbl.setObjectName("HomeTimelineTitle")
        msg = _FRIENDLY_COPY.get(str(iss.get("type")), str(iss.get("description") or iss.get("suggestion") or ""))
        d_lbl = QLabel(msg)
        d_lbl.setObjectName("DataMetaText")
        d_lbl.setWordWrap(True)
        mid.addWidget(t_lbl)
        mid.addWidget(d_lbl)
        row.addLayout(mid, 1)
        rev = QPushButton("Review")
        rev.setObjectName("DataGhostBtn")
        rev.setCursor(Qt.CursorShape.PointingHandCursor)
        rev.clicked.connect(lambda _c=False, c=col_name, i=iss: self._review_issue(c, i))
        row.addWidget(rev, alignment=Qt.AlignmentFlag.AlignVCenter)
        return row_frame

    def _review_issue(self, col_name: str, iss: dict) -> None:
        desc = str(iss.get("description") or "")
        sugg = str(iss.get("suggestion") or "Open Prepare to apply a transform.")
        QMessageBox.information(
            self,
            f"{col_name} · {iss.get('type', 'issue')}",
            f"{desc}\n\nSuggestion: {sugg}".strip(),
        )

    def _clear_layout(self, lay) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
