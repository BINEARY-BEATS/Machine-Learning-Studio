"""PyQtGraph evaluation plot widgets — colors from theme tokens only."""

from __future__ import annotations

from typing import Any

import numpy as np
from PyQt6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from ml_studio.app.theme import ThemeMode, color_token


def _fallback(msg: str) -> QWidget:
    lab = QLabel(msg)
    lab.setWordWrap(True)
    lab.setObjectName("Breadcrumb")
    return lab


def _try_pg():
    try:
        import pyqtgraph as pg

        return pg
    except ImportError:
        return None


class PlotCard(QWidget):
    """Host for a themed pyqtgraph plot with rebuild-on-theme."""

    def __init__(self, title: str = "", mode: ThemeMode = ThemeMode.LIGHT, parent=None):
        super().__init__(parent)
        self._title = title
        self._mode = mode
        self._data: dict[str, Any] = {}
        self._kind = ""
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._host = QWidget()
        self._layout.addWidget(self._host)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._mode = mode
        if self._kind and self._data:
            self.bind(self._kind, self._data)

    def bind(self, kind: str, data: dict[str, Any]) -> None:
        self._kind = kind
        self._data = data or {}
        while self._layout.count():
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        widget = _build_plot(kind, self._data, self._mode, self._title)
        self._layout.addWidget(widget)


def _build_plot(kind: str, data: dict, mode: ThemeMode, title: str) -> QWidget:
    pg = _try_pg()
    if pg is None:
        return _fallback("Install pyqtgraph for interactive charts")
    builders = {
        "confusion": _confusion_plot,
        "roc": _roc_plot,
        "residuals": _residual_plot,
        "pred_vs_actual": _parity_plot,
        "importance": _importance_plot,
        "backtest": _backtest_plot,
        "forecast": _forecast_plot,
        "drift_psi": _drift_psi_plot,
        "drift_hist": _drift_hist_plot,
    }
    fn = builders.get(kind)
    if fn is None or not data:
        return _fallback(f"No data for {kind or 'chart'}")
    try:
        return fn(pg, data, mode, title)
    except Exception as exc:
        return _fallback(f"Chart unavailable: {exc}")


def _style_plot(pw, mode: ThemeMode) -> None:
    pw.setBackground(None)
    pw.showGrid(x=True, y=True, alpha=0.2)
    axis_pen = color_token(mode, "text_muted")
    for ax in ("bottom", "left"):
        pw.getAxis(ax).setPen(axis_pen)
        pw.getAxis(ax).setTextPen(axis_pen)


def _confusion_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    matrix = np.asarray(data.get("matrix") or [], dtype=float)
    if matrix.size == 0:
        return _fallback("Empty confusion matrix")
    labels = data.get("labels") or [str(i) for i in range(matrix.shape[0])]
    pw = pg.PlotWidget(title=title or "Confusion matrix")
    _style_plot(pw, mode)
    # ImageItem: row 0 at top visually → flip
    img = pg.ImageItem(matrix.T)
    lut = np.zeros((256, 3), dtype=np.ubyte)
    primary = color_token(mode, "primary")
    # Simple blue-ish ramp from surface to primary (parse hex)
    base = _hex_rgb(color_token(mode, "surface"))
    top = _hex_rgb(primary)
    for i in range(256):
        t = i / 255.0
        lut[i] = [int(base[j] * (1 - t) + top[j] * t) for j in range(3)]
    img.setLookupTable(lut)
    pw.addItem(img)
    pw.getViewBox().invertY(True)
    pw.hideAxis("bottom")
    pw.hideAxis("left")
    # Text labels for counts
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            txt = pg.TextItem(str(int(matrix[i, j])), anchor=(0.5, 0.5), color=color_token(mode, "text"))
            txt.setPos(j + 0.5, i + 0.5)
            pw.addItem(txt)
    pw.setTitle(f"{title or 'Confusion'} · {', '.join(labels[:6])}")
    return pw


def _roc_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    from PyQt6.QtCore import Qt as QtCore

    fpr = np.asarray(data.get("fpr") or [], dtype=float)
    tpr = np.asarray(data.get("tpr") or [], dtype=float)
    if len(fpr) == 0:
        return _fallback("Empty ROC data")
    pw = pg.PlotWidget(title=title or "ROC")
    _style_plot(pw, mode)
    pw.plot(fpr, tpr, pen=pg.mkPen(color_token(mode, "primary"), width=2))
    pw.plot(
        [0, 1],
        [0, 1],
        pen=pg.mkPen(color_token(mode, "text_muted"), style=QtCore.PenStyle.DashLine),
    )
    pw.setLabel("bottom", "FPR")
    pw.setLabel("left", "TPR")
    return pw


def _residual_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    resid = np.asarray(data.get("residuals") or [], dtype=float)
    idx = np.asarray(data.get("index") or np.arange(len(resid)), dtype=float)
    if len(resid) == 0:
        return _fallback("Empty residuals")
    pw = pg.PlotWidget(title=title or "Residuals")
    _style_plot(pw, mode)
    pw.plot(
        idx,
        resid,
        pen=None,
        symbol="o",
        symbolSize=4,
        symbolBrush=color_token(mode, "info"),
    )
    pw.addLine(y=0, pen=pg.mkPen(color_token(mode, "danger"), width=1))
    pw.setLabel("bottom", "Index")
    pw.setLabel("left", "Residual")
    return pw


def _parity_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    actual = np.asarray(data.get("actual") or [], dtype=float)
    pred = np.asarray(data.get("predicted") or [], dtype=float)
    if len(actual) == 0:
        return _fallback("Empty parity data")
    pw = pg.PlotWidget(title=title or "Predicted vs actual")
    _style_plot(pw, mode)
    pw.plot(
        actual,
        pred,
        pen=None,
        symbol="o",
        symbolSize=5,
        symbolBrush=color_token(mode, "primary"),
    )
    lo = float(min(actual.min(), pred.min()))
    hi = float(max(actual.max(), pred.max()))
    pw.plot([lo, hi], [lo, hi], pen=pg.mkPen(color_token(mode, "danger"), width=1))
    pw.setLabel("bottom", "Actual")
    pw.setLabel("left", "Predicted")
    return pw


def _importance_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    feats = list(data.get("features") or [])[:20]
    imps = list(data.get("importances") or [])[:20]
    if not feats:
        return _fallback("No feature importances")
    pw = pg.PlotWidget(title=title or "Permutation importance")
    _style_plot(pw, mode)
    y = np.arange(len(feats))
    bar = pg.BarGraphItem(
        x0=0,
        y=y,
        height=0.6,
        width=imps,
        brush=color_token(mode, "primary"),
    )
    pw.addItem(bar)
    pw.getAxis("left").setTicks([[(i, feats[i]) for i in range(len(feats))]])
    pw.setLabel("bottom", "Importance")
    return pw


def _hex_rgb(token: str) -> tuple[int, int, int]:
    h = token.lstrip("#")
    if len(h) >= 6:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 45, 45, 45


def _backtest_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    from PyQt6.QtCore import Qt as QtCore

    windows = list(data.get("windows") or [])
    if not windows:
        return _fallback("No backtest windows available")
    pw = pg.PlotWidget(title=title or "Walk-forward backtest (actual vs predicted)")
    _style_plot(pw, mode)
    pw.addLegend()
    offset = 0
    for i, w in enumerate(windows):
        yt = np.asarray(w.get("y_true") or [], dtype=float)
        yp = np.asarray(w.get("y_pred") or [], dtype=float)
        if not len(yt):
            continue
        x = np.arange(offset, offset + len(yt), dtype=float)
        pw.plot(
            x, yt, pen=pg.mkPen(color_token(mode, "text"), width=2),
            name="Actual" if i == 0 else None,
        )
        pw.plot(
            x, yp,
            pen=pg.mkPen(color_token(mode, "primary"), width=2, style=QtCore.PenStyle.DashLine),
            name="Predicted" if i == 0 else None,
        )
        if i > 0:
            pw.addLine(x=offset - 0.5, pen=pg.mkPen(color_token(mode, "border"), width=1))
        offset += len(yt)
    pw.setLabel("bottom", "Backtest step")
    pw.setLabel("left", "Value")
    return pw


def _forecast_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    from PyQt6.QtCore import Qt as QtCore

    hist_y = np.asarray(data.get("history_y") or [], dtype=float)
    yhat = np.asarray(data.get("yhat") or [], dtype=float)
    lo = np.asarray(data.get("lo") or [], dtype=float)
    hi = np.asarray(data.get("hi") or [], dtype=float)
    if not len(yhat):
        return _fallback("Run a forecast to view the chart")
    pw = pg.PlotWidget(title=title or "Forecast with prediction interval")
    _style_plot(pw, mode)
    pw.addLegend()
    n_h = len(hist_y)
    if n_h:
        pw.plot(
            np.arange(n_h, dtype=float), hist_y,
            pen=pg.mkPen(color_token(mode, "text"), width=2), name="History",
        )
    fx = np.arange(n_h, n_h + len(yhat), dtype=float)
    if len(lo) == len(yhat) and len(hi) == len(yhat):
        rgb = _hex_rgb(color_token(mode, "primary"))
        c_lo = pg.PlotDataItem(fx, lo, pen=pg.mkPen((*rgb, 90), width=1))
        c_hi = pg.PlotDataItem(fx, hi, pen=pg.mkPen((*rgb, 90), width=1), name="80% Interval")
        pw.addItem(c_lo)
        pw.addItem(c_hi)
        pw.addItem(pg.FillBetweenItem(c_lo, c_hi, brush=pg.mkBrush(*rgb, 45)))
    pw.plot(
        fx, yhat,
        pen=pg.mkPen(color_token(mode, "primary"), width=2, style=QtCore.PenStyle.DashLine),
        name="Forecast",
    )
    pw.setLabel("bottom", "Step")
    pw.setLabel("left", "Target")
    return pw


def charts_for_artifacts(
    artifacts: dict[str, Any],
    task: str,
    mode: ThemeMode = ThemeMode.LIGHT,
) -> list[PlotCard]:
    """Pick PlotCards for a task from eval_artifacts (≤5000 pts already enforced)."""
    cards: list[PlotCard] = []
    task_u = str(task).upper()
    if task_u == "CLASSIFICATION":
        if "confusion_matrix" in artifacts:
            c = PlotCard("Confusion matrix", mode)
            c.bind("confusion", artifacts["confusion_matrix"])
            cards.append(c)
        if "roc" in artifacts:
            c = PlotCard("ROC", mode)
            c.bind("roc", artifacts["roc"])
            cards.append(c)
    if task_u in ("REGRESSION", "TIME_SERIES"):
        if "pred_vs_actual" in artifacts:
            c = PlotCard("Predicted vs actual", mode)
            c.bind("pred_vs_actual", artifacts["pred_vs_actual"])
            cards.append(c)
        if "residuals" in artifacts:
            c = PlotCard("Residuals", mode)
            c.bind("residuals", artifacts["residuals"])
            cards.append(c)
    if "importance" in artifacts and (artifacts["importance"].get("features")):
        c = PlotCard("Feature importance", mode)
        c.bind("importance", artifacts["importance"])
        cards.append(c)
    return cards



def _drift_psi_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    feats = list(data.get("features") or [])[:25]
    psis = [float(v or 0.0) for v in (data.get("psis") or [])[:25]]
    if not feats:
        return _fallback("Run drift analysis to view PSI per feature")
    pw = pg.PlotWidget(title=title or "PSI per feature")
    _style_plot(pw, mode)
    y = np.arange(len(feats), dtype=float)
    bar = pg.BarGraphItem(
        x0=0, y=y, height=0.6, width=psis, brush=color_token(mode, "primary"),
    )
    pw.addItem(bar)
    pw.addLine(x=0.10, pen=pg.mkPen(color_token(mode, "warning"), width=1))
    pw.addLine(x=0.25, pen=pg.mkPen(color_token(mode, "danger"), width=1))
    pw.getAxis("left").setTicks([[(i, feats[i]) for i in range(len(feats))]])
    pw.setLabel("bottom", "PSI")
    return pw


def _drift_hist_plot(pg, data: dict, mode: ThemeMode, title: str) -> QWidget:
    bins = list(data.get("bins") or [])
    ref_w = [float(v) for v in (data.get("ref_weights") or [])]
    new_w = [float(v) for v in (data.get("new_weights") or [])]
    if not bins or not ref_w:
        return _fallback("Click a feature row to overlay training vs new distributions")
    pw = pg.PlotWidget(title=title or f"Distribution overlay: {data.get('name', '')}")
    _style_plot(pw, mode)
    x = np.arange(len(bins), dtype=float)
    b_ref = pg.BarGraphItem(
        x=x - 0.18, height=ref_w, width=0.34, brush=color_token(mode, "info"),
    )
    b_new = pg.BarGraphItem(
        x=x + 0.18, height=new_w, width=0.34, brush=color_token(mode, "warning"),
    )
    pw.addItem(b_ref)
    pw.addItem(b_new)
    pw.getAxis("bottom").setTicks([[(i, str(bins[i])[:12]) for i in range(len(bins))]])
    pw.setLabel("left", "Share")
    return pw
