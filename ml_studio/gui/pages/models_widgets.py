"""Custom widgets, delegates, toggle switch, cube icon, and empty view for ModelsPage."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QPainter, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ml_studio.app.theme import ThemeMode, color_token
from ml_studio.app.theme_tokens import ColorPalette, palette_for
from ml_studio.gui.layout_utils import constrain_primary_button
from ml_studio.gui.pages.evaluate_tabs import _blend


def _mono_font(size_pt: int = 9) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    f.setPointSize(size_pt)
    return f


class ToggleSwitchCheckBox(QCheckBox):
    """QCheckBox rendered as a sleek pill toggle switch while keeping standard checkbox API."""

    def __init__(self, parent: QWidget | None = None, mode: ThemeMode = ThemeMode.DARK) -> None:
        super().__init__("", parent)
        self._mode = mode
        self.setFixedSize(40, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        p = palette_for(self._mode)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        checked = self.isChecked()
        track = QRectF(1, 1, self.width() - 2, self.height() - 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.primary if checked else p.border))
        painter.drawRoundedRect(track, 10, 10)
        kx = self.width() - 19 if checked else 3
        painter.setBrush(QColor(p.on_primary if checked else p.surface_raised))
        painter.drawEllipse(QRectF(kx, 3, 16, 16))


class CubeIconWidget(QWidget):
    """Painted 3D cube outline inside the empty registry icon card."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self.setFixedSize(26, 26)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color_token(self._mode, "primary")), 1.7)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        top, left, right, ctr, bot = QPointF(13, 3), QPointF(4, 8), QPointF(22, 8), QPointF(13, 13), QPointF(13, 23)
        bl, br = QPointF(4, 18), QPointF(22, 18)
        for a, b in ((top, left), (left, ctr), (ctr, right), (right, top), (left, bl), (bl, bot), (bot, br), (br, right), (ctr, bot)):
            p.drawLine(a, b)


class ModelTableDelegate(QStyledItemDelegate):
    """Paints #ModelRegistryTable rows with teal accent bar and pill chips for VER/TASK/STATUS."""

    def __init__(self, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        sh = super().sizeHint(option, index)
        col = index.column()
        if col in (1, 2, 3, 7):
            txt = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            f = _mono_font(9 if col == 3 else 8)
            w = QFontMetrics(f).horizontalAdvance(txt) + (16 if col == 3 else 22)
            return QSize(max(sh.width(), w), max(38, sh.height()))
        return QSize(sh.width() + 6, max(38, sh.height()))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        p = palette_for(self._mode)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = option.rect
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        self._paint_bg(painter, rect, index.column(), selected, bool(option.state & QStyle.StateFlag.State_MouseOver), p)
        txt = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        col = index.column()
        if col in (1, 2, 7) and txt:
            self._paint_pill(painter, rect, txt, col == 7 and ("active" in txt or "prod" in txt), p)
        else:
            self._paint_text(painter, rect, index, txt, col, p)
        painter.restore()

    def _paint_bg(self, painter: QPainter, rect, col: int, selected: bool, hover: bool, p: ColorPalette) -> None:
        if selected:
            painter.fillRect(rect, _blend(p.surface, p.primary, 0.12))
            if col == 0:
                painter.fillRect(rect.left(), rect.top() + 2, 3, max(4, rect.height() - 4), QColor(p.primary))
        elif hover:
            painter.fillRect(rect, _blend(p.surface, p.surface_raised, 0.55))
        else:
            painter.fillRect(rect, QColor(p.surface))
        painter.setPen(QPen(QColor(p.border_subtle), 1))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())

    def _paint_pill(self, painter: QPainter, rect, txt: str, is_active: bool, p: ColorPalette) -> None:
        f = _mono_font(8)
        f.setWeight(QFont.Weight.Medium)
        painter.setFont(f)
        tw = painter.fontMetrics().horizontalAdvance(txt) + 12
        pill = QRectF(rect.left() + 4, rect.center().y() - 10, min(tw, max(20, rect.width() - 8)), 20)
        if is_active:
            painter.setPen(QPen(QColor(p.primary), 1))
            painter.setBrush(_blend(p.surface, p.primary, 0.14))
            painter.drawRoundedRect(pill, 5, 5)
            painter.setPen(QColor(p.primary))
        else:
            painter.setPen(QPen(QColor(p.border), 1))
            painter.setBrush(QColor(p.surface_raised))
            painter.drawRoundedRect(pill, 5, 5)
            painter.setPen(QColor(p.text_muted))
        elided = painter.fontMetrics().elidedText(txt, Qt.TextElideMode.ElideRight, int(pill.width()) - 6)
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, elided)

    def _paint_text(self, painter: QPainter, rect, index, txt: str, col: int, p: ColorPalette) -> None:
        if col == 3:
            painter.setFont(_mono_font(9))
        else:
            f = QFont(painter.font())
            f.setWeight(QFont.Weight.DemiBold if col == 0 else QFont.Weight.Normal)
            painter.setFont(f)
        fg = index.data(Qt.ItemDataRole.ForegroundRole)
        painter.setPen(fg.color() if fg is not None else QColor(p.text if col in (0, 4) else p.text_muted))
        avail = max(16, rect.width() - 12)
        elided = painter.fontMetrics().elidedText(txt, Qt.TextElideMode.ElideRight, avail)
        painter.drawText(rect.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)


class ModelsEmptyView(QWidget):
    """Empty Model Registry state matching header columns, cube card, Go to Train CTA, and 3 feature cards."""

    def __init__(self, on_go_train, mode: ThemeMode = ThemeMode.DARK, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._on_go_train = on_go_train
        self._subs: list[QLabel] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        card = QFrame(self)
        card.setObjectName("ModelsPanelCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(1, 1, 1, 24)
        cl.setSpacing(10)
        cl.addWidget(self._build_header_strip(card))
        cl.addStretch(1)
        cl.addLayout(self._build_center_cta(card))
        cl.addStretch(1)
        root.addWidget(card, 1)

        ey = QLabel("ONCE YOU HAVE A MODEL", self)
        ey.setObjectName("ModelsEyebrow")
        root.addWidget(ey)
        root.addLayout(self._build_feature_cards())

    def _build_header_strip(self, parent: QWidget) -> QFrame:
        strip = QFrame(parent)
        strip.setObjectName("ModelsEmptyHeader")
        row = QHBoxLayout(strip)
        row.setContentsMargins(16, 9, 16, 9)
        row.setSpacing(8)
        for col, st in (("NAME", 2), ("VERSION", 1), ("TASK", 1), ("SCORE", 1), ("DATASET", 2), ("DATE", 1), ("TAGS", 1), ("STATUS", 1)):
            lbl = QLabel(col, strip)
            lbl.setObjectName("ModelsEyebrow")
            row.addWidget(lbl, st)
        return strip

    def _build_center_cta(self, parent: QWidget) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(8)
        icon_frame = QFrame(parent)
        icon_frame.setObjectName("ModelsEmptyIconBox")
        icon_frame.setFixedSize(52, 52)
        il = QVBoxLayout(icon_frame)
        il.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon = CubeIconWidget(self._mode, icon_frame)
        il.addWidget(self._icon)
        title = QLabel("No models registered", parent)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 16px; font-weight: 700; background: transparent;")
        sub = QLabel("Train a model to populate the registry.", parent)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._subs.append(sub)
        btn = QPushButton("Go to Train", parent)
        btn.setObjectName("ModelsPrimaryBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        constrain_primary_button(btn)
        btn.clicked.connect(self._on_go_train)
        for w in (icon_frame, title, sub, btn):
            box.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        return box

    def _build_feature_cards(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(12)
        items = (
            ("Predict", "Use a registered model on single rows or whole batch files."),
            ("Serve to your phone", "Run a local API and scan a QR code from your phone."),
            ("Export a report", "Save a PDF report with metrics and charts."),
        )
        for title, desc in items:
            c = QFrame(self)
            c.setObjectName("ModelsPanelCard")
            cl = QVBoxLayout(c)
            cl.setContentsMargins(16, 14, 16, 14)
            cl.setSpacing(4)
            tl = QLabel(title, c)
            tl.setStyleSheet("font-size: 13px; font-weight: 700; background: transparent;")
            dl = QLabel(desc, c)
            dl.setWordWrap(True)
            self._subs.append(dl)
            cl.addWidget(tl)
            cl.addWidget(dl)
            row.addWidget(c, 1)
        self.set_theme_mode(self._mode)
        return row

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        if hasattr(self, "_icon"):
            self._icon.set_theme_mode(mode)
        css = f"font-size: 12px; color: {color_token(mode, 'text_muted')}; background: transparent;"
        for lbl in self._subs:
            lbl.setStyleSheet(css)


def build_qr_payload(url: str, key: str, name: str) -> str:
    """Return compact JSON string {"url","key","name"} for mobile companion app QR scanning."""
    import json

    return json.dumps({"url": str(url), "key": str(key), "name": str(name)}, separators=(",", ":"))


def render_qr_pixmap(payload: str, size: int = 160):
    """Render a QR code string into a QPixmap using ``qrcode`` matrix (no Pillow dependency)."""
    from PyQt6.QtGui import QImage, QPixmap

    try:
        import qrcode
    except ImportError:
        pm = QPixmap(size, size)
        pm.fill(QColor(240, 240, 240))
        return pm
    qr = qrcode.QRCode(border=2, box_size=1)
    qr.add_data(payload)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    n = max(len(matrix), 1)
    img = QImage(n, n, QImage.Format.Format_RGB32)
    black, white = QColor(15, 23, 42).rgb(), QColor(255, 255, 255).rgb()
    for y, row in enumerate(matrix):
        for x, cell in enumerate(row):
            img.setPixel(x, y, black if cell else white)
    return QPixmap.fromImage(img).scaled(
        size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
    )


def render_paused_qr_pixmap(size: int = 96):
    """Render a dimmed 28%-opacity placeholder QR code when LAN access is off."""
    from PyQt6.QtGui import QPixmap

    base = render_qr_pixmap("http://127.0.0.1:8000", size=size)
    out = QPixmap(base.size())
    out.fill(QColor(255, 255, 255))
    painter = QPainter(out)
    painter.setOpacity(0.28)
    painter.drawPixmap(0, 0, base)
    painter.end()
    return out
