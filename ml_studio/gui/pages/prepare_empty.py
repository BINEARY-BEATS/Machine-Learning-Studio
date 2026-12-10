"""Empty state hero, flow breadcrumb strip, and pipeline warnings for PreparePage."""

from __future__ import annotations

import pathlib

import yaml
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.core.recipes import RECIPES_DIR, get_available_recipes
from ml_studio.core.schema import ColumnKind, ColumnSchema
from ml_studio.transforms.registry import list_all

_RECIPE_SUMMARIES: dict[str, str] = {
    "numeric_only": "For tables with numeric columns only.",
    "standard_tabular": "General-purpose tabular preprocessing.",
    "timeseries_ready": "Prepares data for time-series models.",
}
_CATEGORY_MAP: dict[str, str] | None = None


def _recipe_summary(name: str) -> str:
    if name in _RECIPE_SUMMARIES:
        return _RECIPE_SUMMARIES[name]
    path = RECIPES_DIR / f"{name}.yaml"
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if data.get("description"):
            return str(data["description"])
    return f"Load {name} preprocessing steps."


def compute_pipeline_warnings(pipeline, columns: list[ColumnSchema]) -> str:
    """Return an inline advisory when enabled steps have no matching columns."""
    global _CATEGORY_MAP
    if _CATEGORY_MAP is None:
        _CATEGORY_MAP = {t["name"]: str(t["category"]) for t in list_all()}
    active_cats = {
        _CATEGORY_MAP.get(str(getattr(s, "name", None) or type(s).__name__), "")
        for s in pipeline.steps
        if getattr(s, "enabled", True)
    }
    if not active_cats or not columns:
        return ""
    has_cat = any(c.kind in (ColumnKind.CATEGORICAL, ColumnKind.TEXT) for c in columns)
    if "encoding" in active_cats and not has_cat:
        return "Encoding steps work on categorical columns, and this dataset has none. This step will have no effect."
    has_nulls = any(c.nullable for c in columns)
    if "missing" in active_cats and not has_nulls:
        return "This dataset has no missing values detected. Imputation steps will leave data unchanged."
    return ""


class _LayeredStackIcon(QFrame):
    """Teal-tinted rounded box with a vector 3-layer stack icon."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setObjectName("PrepareEmptyIcon")
        self.setFixedSize(48, 48)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color_token(self._mode, "primary")), 1.7)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        top = QPainterPath()
        top.moveTo(cx, cy - 9)
        top.lineTo(cx + 10, cy - 4)
        top.lineTo(cx, cy + 1)
        top.lineTo(cx - 10, cy - 4)
        top.closeSubpath()
        painter.drawPath(top)
        for dy in (4.5, 9.0):
            line = QPainterPath()
            line.moveTo(cx - 10, cy - 4 + dy)
            line.lineTo(cx, cy + 1 + dy)
            line.lineTo(cx + 10, cy - 4 + dy)
            painter.drawPath(line)


class _RecipeCard(QFrame):
    """Clickable starter recipe card inside Prepare empty state."""

    clicked = pyqtSignal(str)

    def __init__(self, recipe_name: str, summary: str, parent=None) -> None:
        super().__init__(parent)
        self._name = recipe_name
        self.setObjectName("PrepareRecipeCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(6)
        title = QLabel(recipe_name)
        title.setObjectName("PrepareRecipeTitle")
        desc = QLabel(summary)
        desc.setProperty("muted", "true")
        desc.setWordWrap(True)
        lay.addWidget(title)
        lay.addWidget(desc)
        lay.addStretch()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._name)
        super().mousePressEvent(event)


class FlowBreadcrumbBar(QWidget):
    """Compact flow pill strip showing Raw data -> N steps -> Train."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 4)
        lay.setSpacing(8)
        raw_pill = QLabel("Raw data")
        raw_pill.setObjectName("PrepareFlowPill")
        self._mid_pill = QLabel("no steps yet")
        self._mid_pill.setObjectName("PrepareFlowPill")
        train_pill = QLabel("Train")
        train_pill.setObjectName("PrepareFlowPillActive")
        lay.addWidget(raw_pill)
        lay.addWidget(self._arrow())
        lay.addWidget(self._mid_pill)
        lay.addWidget(self._arrow())
        lay.addWidget(train_pill)
        lay.addStretch()

    @staticmethod
    def _arrow() -> QLabel:
        lbl = QLabel("→")
        lbl.setProperty("muted", "true")
        return lbl

    def set_step_count(self, count: int) -> None:
        if count == 0:
            self._mid_pill.setText("no steps yet")
            self._mid_pill.setObjectName("PrepareFlowPill")
        else:
            unit = "step" if count == 1 else "steps"
            self._mid_pill.setText(f"{count} {unit}")
            self._mid_pill.setObjectName("PrepareFlowPillActive")
        if self._mid_pill.style() is not None:
            self._mid_pill.style().unpolish(self._mid_pill)
            self._mid_pill.style().polish(self._mid_pill)


class PrepareEmptyPanel(QWidget):
    """Centered empty-state callout with 3 clickable starter recipe cards."""

    recipe_clicked = pyqtSignal(str)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent=None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 18, 0, 4)
        lay.setSpacing(10)
        lay.addStretch(1)

        self._icon = _LayeredStackIcon(mode=self._mode)
        self._title = self._hero_title()
        self._subtitle = self._hero_subtitle()
        lay.addWidget(self._icon, alignment=Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._title)
        lay.addWidget(self._subtitle)
        lay.addStretch(1)

        eyebrow = QLabel("START FROM A RECIPE")
        eyebrow.setObjectName("PrepareEyebrow")
        lay.addWidget(eyebrow)
        lay.addLayout(self._recipe_row())

    @staticmethod
    def _hero_title() -> QLabel:
        lbl = QLabel("Build your first pipeline step")
        font = QFont()
        font.setPointSize(13)
        font.setWeight(QFont.Weight.Bold)
        lbl.setFont(font)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return lbl

    @staticmethod
    def _hero_subtitle() -> QLabel:
        lbl = QLabel(
            "Add imputation, scaling, encoding or feature engineering.\n"
            "Or start from a ready-made recipe."
        )
        lbl.setProperty("muted", "true")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setWordWrap(True)
        lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        lbl.setContentsMargins(16, 2, 16, 2)
        return lbl

    def _recipe_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        for name in get_available_recipes()[:3]:
            card = _RecipeCard(name, _recipe_summary(name))
            card.clicked.connect(self.recipe_clicked.emit)
            row.addWidget(card, stretch=1)
        return row

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._icon.set_theme_mode(mode)
