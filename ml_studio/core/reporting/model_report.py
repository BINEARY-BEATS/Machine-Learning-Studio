"""Build a multi-page A4 PDF model report (reportlab + matplotlib, no Qt)."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_pdf(
    model_version: Any,
    out_path: str | Path,
    *,
    eval_artifacts: dict | None = None,
    verdict: dict | None = None,
    dataset_profile: dict | None = None,
) -> Path:
    """Write an A4 PDF report. Raises ImportError with a clear message if reportlab missing."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise ImportError(
            "PDF export requires reportlab. Install with: pip install reportlab matplotlib"
        ) from exc

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("RTitle", parent=styles["Heading1"], fontSize=16, spaceAfter=8)
    h2 = ParagraphStyle("RH2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body = styles["BodyText"]
    story: list = []

    name = getattr(model_version, "name", None) or "Model"
    task = getattr(model_version, "task", None)
    task_s = task.value if hasattr(task, "value") else str(task or "—")
    metrics = dict(getattr(model_version, "metrics", None) or {})
    hp = dict(getattr(model_version, "hyperparameters", None) or {})
    train_cfg = dict(hp.get("training_config") or {})
    verdict = verdict or metrics.get("verdict") or {}
    artifacts = eval_artifacts or {}

    story.append(Paragraph(f"Model Report — {name}", title_style))
    story.append(
        Paragraph(
            f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            body,
        )
    )
    story.append(Spacer(1, 6))

    ds_name = hp.get("dataset_name") or getattr(model_version, "dataset_id", "") or "—"
    profile = dataset_profile or {}
    rows = profile.get("row_count") or profile.get("rows") or "—"
    cols = profile.get("column_count") or profile.get("cols") or "—"
    story.append(Paragraph("Dataset", h2))
    story.append(
        Paragraph(
            f"Name: {ds_name} · Rows: {rows} · Columns: {cols} · "
            f"Version: {getattr(model_version, 'dataset_version', 1)}",
            body,
        )
    )

    story.append(Paragraph("Training setup", h2))
    target = train_cfg.get("target_column") or "—"
    split = train_cfg.get("test_size", "—")
    cv = train_cfg.get("cv_splits", "—")
    story.append(
        Paragraph(
            f"Task: {task_s} · Target: {target} · Test size: {split} · CV splits: {cv}",
            body,
        )
    )

    story.append(Paragraph("Verdict", h2))
    level = str(verdict.get("level") or "—")
    story.append(Paragraph(f"<b>{level.upper()}</b>", body))
    for reason in verdict.get("reasons") or []:
        story.append(Paragraph(f"• {reason}", body))
    for sug in verdict.get("suggestions") or []:
        story.append(Paragraph(f"→ {sug}", body))

    story.append(Paragraph("Metrics vs baseline", h2))
    story.append(_metrics_table(metrics, Table, TableStyle, colors))

    charts = _chart_images(artifacts, task_s)
    if charts:
        story.append(Paragraph("Charts", h2))
        for title, png in charts:
            story.append(Paragraph(title, body))
            story.append(Image(io.BytesIO(png), width=160 * mm, height=90 * mm))
            story.append(Spacer(1, 4))

    story.append(PageBreak())
    story.append(Paragraph("Feature importance (top 10)", h2))
    story.append(_importance_table(artifacts, Table, TableStyle, colors, body, Paragraph))

    story.append(Paragraph("Data quality", h2))
    issues = profile.get("issues") or profile.get("quality_issues") or []
    if issues:
        for issue in issues[:20]:
            text = issue if isinstance(issue, str) else str(issue.get("message") or issue)
            story.append(Paragraph(f"• {text}", body))
    else:
        story.append(Paragraph("No quality issues recorded in the profile.", body))

    story.append(Paragraph("Reproducibility", h2))
    story.append(Paragraph(_repro_block(model_version, train_cfg, hp), body))

    story.append(Paragraph("Limitations", h2))
    story.append(Paragraph(_limitations_paragraph(verdict, metrics), body))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    doc.build(story, onFirstPage=_page_number, onLaterPages=_page_number)
    return out_path


def _page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(A4_WIDTH / 2, 10 * mm_unit(), f"Page {doc.page}")
    canvas.restoreState()


def mm_unit():
    from reportlab.lib.units import mm

    return mm


A4_WIDTH = 595.27  # points


def _metrics_table(metrics, Table, TableStyle, colors):
    rows = [["Metric", "Value"]]
    baseline = metrics.get("baseline_score")
    for key in (
        "r2",
        "accuracy",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "mae",
        "rmse",
        "train_score",
        "baseline_score",
        "baseline_accuracy",
    ):
        if key in metrics and not isinstance(metrics[key], (dict, list)):
            val = metrics[key]
            rows.append([key, f"{val:.4f}" if isinstance(val, float) else str(val)])
    if baseline is not None and "baseline_score" not in {r[0] for r in rows[1:]}:
        rows.append(["baseline_score", f"{float(baseline):.4f}"])
    if len(rows) == 1:
        rows.append(["—", "No scalar metrics"])
    table = Table(rows, colWidths=[200, 200])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.91, 0.93, 0.94)),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _importance_table(artifacts, Table, TableStyle, colors, body, Paragraph):
    imp = (artifacts or {}).get("importance") or {}
    feats = list(imp.get("features") or [])[:10]
    vals = list(imp.get("importances") or [])[:10]
    if not feats:
        return Paragraph("No importance data available.", body)
    rows = [["Feature", "Importance"]] + [
        [str(f), f"{float(v):.4f}"] for f, v in zip(feats, vals)
    ]
    table = Table(rows, colWidths=[260, 140])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.91, 0.93, 0.94)),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return table


def _repro_block(model_version, train_cfg, hp) -> str:
    import numpy
    import pandas
    import sklearn

    pipe_hash = getattr(model_version, "pipeline_hash", "") or hp.get("pipeline_hash") or "—"
    rs = train_cfg.get("random_state", "—")
    return (
        f"Pipeline hash: {pipe_hash}<br/>"
        f"random_state: {rs}<br/>"
        f"sklearn {sklearn.__version__} · pandas {pandas.__version__} · numpy {numpy.__version__}"
    )


def _limitations_paragraph(verdict: dict, metrics: dict) -> str:
    level = str(verdict.get("level") or "unknown")
    reasons = verdict.get("reasons") or []
    bits = [f"Overall verdict is <b>{level}</b>."]
    if any("leak" in r.lower() for r in reasons):
        bits.append("Scores may reflect target leakage; audit features before deployment.")
    if any("baseline" in r.lower() and "does not" in r.lower() for r in reasons):
        bits.append("The model does not clearly beat a naive baseline.")
    if any("overfit" in r.lower() or "gap" in r.lower() for r in reasons):
        bits.append("Train/test gap suggests overfitting risk.")
    if any("small" in r.lower() for r in reasons):
        bits.append("Dataset size may be too small for stable estimates.")
    if len(bits) == 1:
        bits.append("Interpret hold-out metrics in the context of the business objective.")
    return " ".join(bits)


def _chart_images(artifacts: dict, task: str) -> list[tuple[str, bytes]]:
    if not artifacts:
        return []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    out: list[tuple[str, bytes]] = []
    try:
        if "roc" in artifacts:
            png = _plot_xy(plt, artifacts["roc"], "fpr", "tpr", "ROC curve")
            if png:
                out.append(("ROC", png))
        if "pr" in artifacts:
            png = _plot_xy(plt, artifacts["pr"], "recall", "precision", "Precision–Recall")
            if png:
                out.append(("PR", png))
        if "residuals" in artifacts:
            png = _plot_scatter(
                plt, artifacts["residuals"], "index", "residuals", "Residuals"
            )
            if png:
                out.append(("Residuals", png))
        if "parity" in artifacts:
            png = _plot_scatter(plt, artifacts["parity"], "y_true", "y_pred", "Parity")
            if png:
                out.append(("Parity", png))
    except Exception:
        return out
    finally:
        plt.close("all")
    return out


def _plot_xy(plt, data: dict, xk: str, yk: str, title: str) -> bytes | None:
    xs, ys = data.get(xk), data.get(yk)
    if not xs or not ys:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(xs, ys)
    ax.set_title(title)
    ax.set_xlabel(xk)
    ax.set_ylabel(yk)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _plot_scatter(plt, data: dict, xk: str, yk: str, title: str) -> bytes | None:
    xs, ys = data.get(xk), data.get(yk)
    if not xs or not ys:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter(xs[:2000], ys[:2000], s=6, alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel(xk)
    ax.set_ylabel(yk)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def pdf_page_count(path: Path) -> int:
    """Count PDF pages without an extra dependency."""
    import re

    data = Path(path).read_bytes()
    return len(re.findall(rb"/Type\s*/Page[^s]", data))
