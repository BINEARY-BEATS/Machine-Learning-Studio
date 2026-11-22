"""First-launch Welcome view for HomePage."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.widgets.circular_gauge import StatusDotWidget

_WORKFLOW_STEPS = [
    ("1", "Data", "Table, profiling, plots and quality checks.", "data"),
    ("2", "Prepare", "Column roles, imputation, scaling and encoding. Optional.", "prepare"),
    ("3", "Train", "Guided wizard, AutoML and Optuna tuning.", "train"),
    ("4", "Evaluate", "Metrics, charts, backtests and PDF reports.", "evaluate"),
    ("5", "Predict", "Single, batch, forecast, explain and drift.", "predict"),
]

_TASK_LABELS = [
    "Classification",
    "Regression",
    "Clustering",
    "Anomaly detection",
    "Time series",
]


class _WelcomeStepsStrip(QWidget):
    """5-card workflow row painting dashed connector segments in card gaps."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._cards: list[QFrame] = []
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(12)

    def add_card(self, card: QFrame) -> None:
        self._cards.append(card)
        self._row.addWidget(card, 1)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        if len(self._cards) < 2:
            return
        painter = QPainter(self)
        pen = QPen(QColor(color_token(self._mode, "border")), 1.25, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        y = self.height() / 2.0
        for left, right in zip(self._cards, self._cards[1:]):
            x1 = left.x() + left.width() + 2
            x2 = right.x() - 2
            if x2 > x1:
                painter.drawLine(QPointF(x1, y), QPointF(x2, y))


class _StepCard(QFrame):
    """Clickable dashed step card inside WHAT YOU WILL DO."""

    clicked = pyqtSignal(str)

    def __init__(self, num: str, title: str, desc: str, page_key: str, parent=None) -> None:
        super().__init__(parent)
        self._page_key = page_key
        self.setObjectName("WelcomeStepCard")
        self.setMinimumWidth(0)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(118)
        self._populate(num, title, desc)

    def _populate(self, num: str, title: str, desc: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        badge = QLabel(num)
        badge.setObjectName("WelcomeStepNum")
        badge.setFixedSize(22, 22)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl = QLabel(title)
        lbl.setObjectName("WelcomeStepTitle")
        head.addWidget(badge)
        head.addWidget(lbl)
        head.addStretch()
        body = QLabel(desc)
        body.setObjectName("WelcomeStepDesc")
        body.setWordWrap(True)
        root.addLayout(head)
        root.addWidget(body)
        root.addStretch()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._page_key)
        super().mouseReleaseEvent(event)


class HomeWelcomeView(QWidget):
    """First-launch Welcome screen matching the ML Studio welcome layout."""

    load_sample_requested = pyqtSignal()
    import_requested = pyqtSignal()
    open_requested = pyqtSignal()
    navigate_requested = pyqtSignal(str)

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setObjectName("HomeWelcomeRoot")
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 16, 14, 10)
        outer.setSpacing(20)
        outer.addStretch(1)
        outer.addLayout(self._build_top_section())
        outer.addSpacing(4)
        outer.addLayout(self._build_steps_section())
        outer.addWidget(self._build_tasks_bar())
        outer.addStretch(1)

    def _build_top_section(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(36)
        row.addLayout(self._build_hero_copy(), 10)
        row.addLayout(self._build_action_stack(), 11)
        return row

    def _build_hero_copy(self) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(12)
        eyebrow = QLabel("WELCOME TO ML STUDIO")
        eyebrow.setObjectName("HomeEyebrow")
        title = QLabel("Your local machine\nlearning lab")
        title.setObjectName("HomeHeroTitle")
        subtitle = QLabel(
            "Import tabular data, train and compare models, then predict, "
            "explain and serve them. Everything runs offline on this computer."
        )
        subtitle.setObjectName("HomeHeroSubtitle")
        subtitle.setWordWrap(True)
        privacy = QHBoxLayout()
        privacy.setSpacing(8)
        self._privacy_dot = StatusDotWidget(active=True, diameter=8, mode=self._mode)
        privacy_lbl = QLabel("Your data never leaves this machine")
        privacy_lbl.setObjectName("HomePrivacyText")
        privacy.addWidget(self._privacy_dot)
        privacy.addWidget(privacy_lbl)
        privacy.addStretch()
        col.addWidget(eyebrow)
        col.addWidget(title)
        col.addWidget(subtitle)
        col.addSpacing(4)
        col.addLayout(privacy)
        col.addStretch()
        return col

    def _build_action_stack(self) -> QVBoxLayout:
        stack = QVBoxLayout()
        stack.setSpacing(12)
        sample_card, self.load_sample_btn = self._make_action_card(
            "HomeSampleCard",
            "Try the sample dataset",
            "California housing · 20,640 rows · predict house prices",
            "Load sample",
            primary=True,
        )
        import_card, self.choose_file_btn = self._make_action_card(
            "HomeActionCard",
            "Import your own data",
            "CSV or Excel file",
            "Choose file",
            primary=False,
        )
        open_card, self.open_project_btn = self._make_action_card(
            "HomeActionCard",
            "Open a saved project",
            "Continue where you left off",
            "Open project",
            primary=False,
        )
        self.load_sample_btn.clicked.connect(self.load_sample_requested.emit)
        self.choose_file_btn.clicked.connect(self.import_requested.emit)
        self.open_project_btn.clicked.connect(self.open_requested.emit)
        for card in (sample_card, import_card, open_card):
            stack.addWidget(card)
        return stack

    def _make_action_card(
        self, obj_name: str, title: str, desc: str, btn_text: str, *, primary: bool
    ) -> tuple[QFrame, QPushButton]:
        card = QFrame()
        card.setObjectName(obj_name)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(16)
        text_col = QVBoxLayout()
        text_col.setSpacing(4)
        lbl_t = QLabel(title)
        lbl_t.setObjectName("HomeActionTitle")
        lbl_d = QLabel(desc)
        lbl_d.setObjectName("HomeActionDesc")
        lbl_d.setWordWrap(True)
        text_col.addWidget(lbl_t)
        text_col.addWidget(lbl_d)
        btn = QPushButton(btn_text)
        btn.setObjectName("PrimaryButton" if primary else "HomeActionGhostBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if primary:
            constrain_primary_button(btn)
            btn.setMinimumWidth(114)
        layout.addLayout(text_col, 1)
        layout.addWidget(btn)
        return card, btn

    def _build_steps_section(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(10)
        hdr = QLabel("WHAT YOU WILL DO")
        hdr.setObjectName("HomeSectionEyebrow")
        box.addWidget(hdr)
        self._steps_strip = _WelcomeStepsStrip(mode=self._mode)
        for num, title, desc, key in _WORKFLOW_STEPS:
            card = _StepCard(num, title, desc, key)
            card.clicked.connect(self.navigate_requested.emit)
            self._steps_strip.add_card(card)
        box.addWidget(self._steps_strip)
        return box

    def _build_tasks_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("SupportedTasksBar")
        bar.setMinimumWidth(0)
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(6)
        hdr = QLabel("SUPPORTED TASKS")
        hdr.setObjectName("HomeSectionEyebrow")
        row.addWidget(hdr)
        for task_name in _TASK_LABELS:
            pill = QLabel(task_name)
            pill.setObjectName("HomeTaskPill")
            row.addWidget(pill)
        row.addStretch(1)
        note = QLabel("Serve models to your phone with the local API and QR code")
        note.setObjectName("HomePrivacyText")
        row.addWidget(note)
        return bar

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self._privacy_dot.set_theme_mode(mode)
        self._steps_strip.set_theme_mode(mode)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(color_token(self._mode, "background")))
        center = QPointF(self.width() * 0.72, self.height() * 0.16)
        radius = max(self.width(), self.height()) * 0.45
        grad = QRadialGradient(center, radius)
        glow = QColor(color_token(self._mode, "primary"))
        glow.setAlpha(28 if self._mode == ThemeMode.DARK else 18)
        fade = QColor(glow)
        fade.setAlpha(0)
        grad.setColorAt(0.0, glow)
        grad.setColorAt(1.0, fade)
        painter.fillRect(self.rect(), grad)
