"""Custom cards, provider choice tiles, and privacy comparison grid for SettingsPage."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

SENT_ITEMS = (
    "Task type",
    "Scalar metrics compared with the baseline",
    "Verdict reasons",
    "Top feature names with importance scores",
    "Data-quality issue summaries",
    "Drift summary",
)

NEVER_ITEMS = (
    "Raw dataset rows",
    "Cell values",
)


class ProviderChoiceCard(QFrame):
    """Selectable provider option card with dynamic QSS [selected='true'] styling."""

    clicked = pyqtSignal()

    def __init__(self, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsChoiceCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("selected", "false")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(4)
        self._title = QLabel(title, self)
        self._title.setObjectName("SettingsChoiceTitle")
        desc = QLabel(subtitle, self)
        desc.setObjectName("SettingsChoiceDesc")
        desc.setWordWrap(True)
        lay.addWidget(self._title)
        lay.addWidget(desc)
        lay.addStretch(1)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        for w in (self, self._title):
            w.style().unpolish(w)
            w.style().polish(w)
            w.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def add_divider(lay: QVBoxLayout, parent: QWidget) -> None:
    div = QFrame(parent)
    div.setObjectName("SettingsDivider")
    lay.addWidget(div)


def make_setting_row(
    title: str,
    subtitle: str,
    right: QWidget | QLayout,
    *,
    parent: QWidget | None = None,
    right_stretch: int = 0,
    left_stretch: int = 1,
) -> QHBoxLayout:
    """Create a 2-column settings row with title/description on left and control on right."""
    row = QHBoxLayout()
    row.setSpacing(18)
    left = QVBoxLayout()
    left.setSpacing(2)
    t_lbl = QLabel(title, parent)
    t_lbl.setObjectName("SettingsRowTitle")
    s_lbl = QLabel(subtitle, parent)
    s_lbl.setObjectName("SettingsMutedText")
    s_lbl.setWordWrap(True)
    row.subtitle_label = s_lbl  # type: ignore[attr-defined]
    left.addWidget(t_lbl)
    left.addWidget(s_lbl)
    left.addStretch(1)
    row.addLayout(left, left_stretch)
    if isinstance(right, QLayout):
        row.addLayout(right, right_stretch)
    else:
        row.addWidget(right, right_stretch, Qt.AlignmentFlag.AlignVCenter)
    return row


def _build_privacy_list_box(
    obj_name: str, header_text: str, header_obj: str, icon: str, icon_obj: str, items: tuple[str, ...]
) -> tuple[QFrame, QVBoxLayout]:
    box = QFrame()
    box.setObjectName(obj_name)
    lay = QVBoxLayout(box)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(8)
    hdr = QLabel(header_text, box)
    hdr.setObjectName(header_obj)
    lay.addWidget(hdr)
    for text in items:
        row = QHBoxLayout()
        row.setSpacing(8)
        ic = QLabel(icon, box)
        ic.setObjectName(icon_obj)
        ic.setFixedWidth(14)
        lbl = QLabel(text, box)
        lbl.setObjectName("SettingsPrivacyText")
        lbl.setWordWrap(True)
        row.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(lbl, 1)
        lay.addLayout(row)
    return box, lay


def build_privacy_card(parent: QWidget | None = None) -> tuple[QFrame, QLabel]:
    """Return the Privacy comparison card and the _ai_privacy_note QLabel."""
    card = QFrame(parent)
    card.setObjectName("SettingsPanelCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(20, 16, 20, 18)
    lay.setSpacing(6)
    title = QLabel("Privacy: what AI explanations can see", card)
    title.setObjectName("SettingsSectionHeading")
    sub = QLabel("ML Studio sends only summary information about your results.", card)
    sub.setObjectName("SettingsMutedText")
    lay.addWidget(title)
    lay.addWidget(sub)
    lay.addSpacing(8)

    cols = QHBoxLayout()
    cols.setSpacing(14)
    sent_box, sent_lay = _build_privacy_list_box(
        "SettingsPrivacySentCard", "SENT", "SettingsSentHeader", "\u2713", "SettingsPrivacyIconOk", SENT_ITEMS
    )
    sent_lay.addStretch(1)
    never_box, never_lay = _build_privacy_list_box(
        "SettingsPrivacyNeverCard", "NEVER SENT", "SettingsNeverHeader", "\u2715", "SettingsPrivacyIconNo", NEVER_ITEMS
    )
    add_divider(never_lay, never_box)
    note = QLabel(
        "Raw rows are NEVER sent. One exception: if you tick \u201cInclude values\u201d "
        "on a single prediction, those values are sent for that prediction only.",
        never_box,
    )
    note.setObjectName("SettingsPrivacyNote")
    note.setWordWrap(True)
    never_lay.addWidget(note)
    never_lay.addStretch(1)
    cols.addWidget(sent_box, 1)
    cols.addWidget(never_box, 1)
    lay.addLayout(cols)
    return card, note
