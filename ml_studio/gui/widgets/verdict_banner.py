"""Verdict banner: TagChip level + bullet reasons/suggestions."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ml_studio.gui.widgets.tag_chip import TagChip

_VARIANT = {
    "good": "success",
    "fair": "info",
    "weak": "warning",
    "unreliable": "danger",
}


class VerdictBanner(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("VerdictBanner")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 8)
        self._chip = TagChip("—", variant="default")
        lay.addWidget(self._chip)
        self._body = QLabel("")
        self._body.setObjectName("TextMuted")
        self._body.setWordWrap(True)
        lay.addWidget(self._body)
        self.hide()

    def clear(self) -> None:
        self._chip.setText("—")
        self._chip.set_variant("default")
        self._body.setText("")
        self.hide()

    def set_verdict(self, verdict: dict | None) -> None:
        if not verdict:
            self.clear()
            return
        level = str(verdict.get("level") or "fair")
        self._chip.setText(level.upper())
        self._chip.set_variant(_VARIANT.get(level, "default"))
        lines: list[str] = []
        for r in verdict.get("reasons") or []:
            lines.append(f"• {r}")
        for s in verdict.get("suggestions") or []:
            lines.append(f"→ {s}")
        self._body.setText("\n".join(lines) if lines else "No details.")
        self.show()
