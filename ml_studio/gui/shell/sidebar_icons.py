"""Crisp QPainter vector icons matching the ML Studio navigation rail."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def draw_nav_icon(key: str, color_hex: str, size: int = 18) -> QIcon:
    """Render a crisp 2x vector QIcon for a sidebar item key."""
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(scale)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_hex), 1.45)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    _dispatch_draw(key, painter, float(size), QColor(color_hex))
    painter.end()
    return QIcon(pm)


def _dispatch_draw(key: str, p: QPainter, s: float, color: QColor) -> None:
    drawers = {
        "home": _draw_home,
        "data": _draw_data,
        "prepare": _draw_prepare,
        "train": _draw_train,
        "evaluate": _draw_evaluate,
        "predict": _draw_predict,
        "models": _draw_models,
        "settings": _draw_settings,
        "moon": _draw_moon,
    }
    fn = drawers.get(key, _draw_data)
    fn(p, s, color)


def _draw_home(p: QPainter, s: float, _c: QColor) -> None:
    path = QPainterPath()
    path.moveTo(s * 0.14, s * 0.48)
    path.lineTo(s * 0.50, s * 0.16)
    path.lineTo(s * 0.86, s * 0.48)
    path.lineTo(s * 0.86, s * 0.84)
    path.lineTo(s * 0.14, s * 0.84)
    path.closeSubpath()
    p.drawPath(path)
    p.drawRect(QRectF(s * 0.39, s * 0.56, s * 0.22, s * 0.28))


def _draw_data(p: QPainter, s: float, _c: QColor) -> None:
    p.drawRoundedRect(QRectF(s * 0.14, s * 0.18, s * 0.72, s * 0.64), 2.0, 2.0)
    p.drawLine(QPointF(s * 0.14, s * 0.42), QPointF(s * 0.86, s * 0.42))
    p.drawLine(QPointF(s * 0.44, s * 0.42), QPointF(s * 0.44, s * 0.82))


def _draw_prepare(p: QPainter, s: float, _c: QColor) -> None:
    rows = [(0.26, 0.35), (0.50, 0.65), (0.74, 0.42)]
    for y_r, k_r in rows:
        y, kx = s * y_r, s * k_r
        p.drawLine(QPointF(s * 0.14, y), QPointF(s * 0.86, y))
        p.drawLine(QPointF(kx, y - s * 0.08), QPointF(kx, y + s * 0.08))


def _draw_train(p: QPainter, s: float, _c: QColor) -> None:
    path = QPainterPath()
    path.moveTo(s * 0.56, s * 0.12)
    path.lineTo(s * 0.22, s * 0.54)
    path.lineTo(s * 0.48, s * 0.54)
    path.lineTo(s * 0.42, s * 0.88)
    path.lineTo(s * 0.78, s * 0.44)
    path.lineTo(s * 0.52, s * 0.44)
    path.closeSubpath()
    p.drawPath(path)


def _draw_evaluate(p: QPainter, s: float, _c: QColor) -> None:
    p.drawLine(QPointF(s * 0.14, s * 0.84), QPointF(s * 0.86, s * 0.84))
    p.drawLine(QPointF(s * 0.28, s * 0.84), QPointF(s * 0.28, s * 0.52))
    p.drawLine(QPointF(s * 0.50, s * 0.84), QPointF(s * 0.50, s * 0.24))
    p.drawLine(QPointF(s * 0.72, s * 0.84), QPointF(s * 0.72, s * 0.40))


def _draw_predict(p: QPainter, s: float, color: QColor) -> None:
    c = QPointF(s * 0.50, s * 0.50)
    p.drawEllipse(c, s * 0.36, s * 0.36)
    p.drawEllipse(c, s * 0.20, s * 0.20)
    p.setBrush(color)
    p.drawEllipse(c, s * 0.06, s * 0.06)


def _draw_models(p: QPainter, s: float, _c: QColor) -> None:
    cx, cy = s * 0.50, s * 0.50
    top = QPointF(cx, s * 0.14)
    tr = QPointF(s * 0.82, s * 0.32)
    br = QPointF(s * 0.82, s * 0.68)
    bot = QPointF(cx, s * 0.86)
    bl = QPointF(s * 0.18, s * 0.68)
    tl = QPointF(s * 0.18, s * 0.32)
    path = QPainterPath(top)
    for pt in (tr, br, bot, bl, tl, top):
        path.lineTo(pt)
    p.drawPath(path)
    p.drawLine(tl, QPointF(cx, cy))
    p.drawLine(tr, QPointF(cx, cy))
    p.drawLine(QPointF(cx, cy), bot)


def _draw_settings(p: QPainter, s: float, _c: QColor) -> None:
    import math

    cx, cy = s * 0.50, s * 0.50
    p.drawEllipse(QPointF(cx, cy), s * 0.16, s * 0.16)
    for idx in range(8):
        ang = idx * math.pi / 4.0
        x1 = cx + math.cos(ang) * s * 0.26
        y1 = cy + math.sin(ang) * s * 0.26
        x2 = cx + math.cos(ang) * s * 0.37
        y2 = cy + math.sin(ang) * s * 0.37
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))


def _draw_moon(p: QPainter, s: float, _c: QColor) -> None:
    p.drawArc(QRectF(s * 0.18, s * 0.16, s * 0.66, s * 0.66), 55 * 16, 225 * 16)
    p.drawArc(QRectF(s * 0.36, s * 0.16, s * 0.48, s * 0.48), 95 * 16, 150 * 16)
