"""Compact dark VerdictCard displaying Rating pill alongside check/warning bullets."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ml_studio.app.theme import ThemeMode, color_token

_POSITIVE_PREFIXES = (
    "beats baseline",
    "strong",
    "good",
    "low generalization",
    "low cv",
    "stable",
    "consistent",
    "no leakage",
    "unsupervised run",
)


def _classify_reason(text: str) -> tuple[str, str]:
    low = text.strip().lower()
    if low.startswith(_POSITIVE_PREFIXES):
        return "✓", "primary"
    return "!", "warning"


def _clear_layout(lay: QVBoxLayout) -> None:
    while lay.count():
        it = lay.takeAt(0)
        w = it.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()


class VerdictBanner(QFrame):
    """Horizontally aligned rating pill + semantic bullet reasons/suggestions."""

    def __init__(self, parent: QWidget | None = None, mode: ThemeMode = ThemeMode.DARK) -> None:
        super().__init__(parent)
        self._mode = mode
        self._verdict: dict | None = None
        self.setObjectName("VerdictBanner")
        self._body = QLabel("")
        self._body.hide()
        self._build_ui()
        self.hide()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(4)
        left.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chip = QLabel("• —")
        self._chip.setObjectName("EvalVerdictPill")
        self._chip.setProperty("level", "fair")
        self._chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rating_lbl = QLabel("RATING")
        rating_lbl.setObjectName("EvalEyebrow")
        rating_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self._chip)
        left.addWidget(rating_lbl)

        self._rows_host = QWidget()
        self._rows_host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._rows_lay = QVBoxLayout(self._rows_host)
        self._rows_lay.setContentsMargins(0, 0, 0, 0)
        self._rows_lay.setSpacing(4)
        self._bullet_glyphs: list[QLabel] = []

        root.addLayout(left)
        root.addWidget(self._rows_host, stretch=1, alignment=Qt.AlignmentFlag.AlignVCenter)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        if self._verdict:
            self.set_verdict(self._verdict)

    def clear(self) -> None:
        self._verdict = None
        self._chip.setText("• —")
        self._body.setText("")
        self._bullet_glyphs = []
        _clear_layout(self._rows_lay)
        self.hide()

    def set_verdict(self, verdict: dict | object | None) -> None:
        if not verdict:
            self.clear()
            return
        data = (
            dict(verdict)
            if isinstance(verdict, dict)
            else {
                "level": getattr(verdict, "level", "fair"),
                "reasons": list(getattr(verdict, "reasons", ()) or ()),
                "suggestions": list(getattr(verdict, "suggestions", ()) or ()),
            }
        )
        self._verdict = data
        level = str(data.get("level") or "fair").lower()
        self._chip.setText(f"• {level.upper()}")
        self._chip.setProperty("level", level)
        if self._chip.style() is not None:
            self._chip.style().unpolish(self._chip)
            self._chip.style().polish(self._chip)

        self._bullet_glyphs = []
        _clear_layout(self._rows_lay)
        text_lines = self._populate_rows(data)
        self._body.setText("\n".join(text_lines))
        self.show()

    def _populate_rows(self, data: dict) -> list[str]:
        lines: list[str] = []
        for reason in data.get("reasons") or []:
            sym, col_key = _classify_reason(str(reason))
            self._add_bullet_row(sym, str(reason), col_key, muted=False)
            lines.append(f"• {reason}")
        for sug in data.get("suggestions") or []:
            self._add_bullet_row("→", str(sug), "text_muted", muted=True)
            lines.append(f"→ {sug}")
        if not lines:
            self._add_bullet_row("•", "No details.", "text_muted", muted=True)
            lines.append("No details.")
        return lines

    def _add_bullet_row(self, symbol: str, text: str, col_key: str, muted: bool) -> None:
        row_w = QWidget()
        row_w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        hb = QHBoxLayout(row_w)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setSpacing(10)
        sym_lbl = QLabel(symbol)
        sym_lbl.setFixedWidth(14)
        sym_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sf = QFont()
        sf.setWeight(QFont.Weight.Bold)
        sym_lbl.setFont(sf)
        sym_lbl.setStyleSheet(f"color: {color_token(self._mode, col_key)}; background: transparent;")
        txt_lbl = QLabel(text)
        txt_lbl.setWordWrap(True)
        txt_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        if muted:
            txt_lbl.setProperty("muted", "true")
        hb.addWidget(sym_lbl, alignment=Qt.AlignmentFlag.AlignTop)
        hb.addWidget(txt_lbl, stretch=1)
        self._bullet_glyphs.append(sym_lbl)
        self._rows_lay.addWidget(row_w)
