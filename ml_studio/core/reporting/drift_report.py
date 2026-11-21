"""Export DriftReport to CSV and A4 PDF (no Qt)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml_studio.core.monitoring.drift import DriftReport


def export_drift_csv(report: DriftReport | dict[str, Any], out_path: str | Path) -> Path:
    """Write per-feature drift metrics to CSV."""
    rep = report.to_dict() if hasattr(report, "to_dict") else dict(report or {})
    rows = []
    for f in rep.get("per_feature") or []:
        pval = f.get("ks_pvalue") if f.get("kind") == "numeric" else f.get("chi2_pvalue")
        rows.append(
            {
                "feature": f.get("name", ""),
                "kind": f.get("kind", ""),
                "psi": f.get("psi"),
                "pvalue": pval,
                "missing_delta": f.get("missing_delta", 0.0),
                "status": f.get("status", ""),
            }
        )
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest, index=False)
    return dest


def build_drift_pdf(
    report: DriftReport | dict[str, Any], out_path: str | Path, *, model_name: str = "Model"
) -> Path:
    """Build an A4 PDF drift report using reportlab."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise ImportError("PDF export requires reportlab. Install with: pip install reportlab") from exc
    rep = report.to_dict() if hasattr(report, "to_dict") else dict(report or {})
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story: list = [
        Paragraph(f"Drift Report — {model_name}", styles["Heading1"]),
        Paragraph(
            f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
            f"Overall: <b>{str(rep.get('overall', 'ok')).upper()}</b> · "
            f"Rows: {int(rep.get('n_rows', 0)):,}",
            styles["BodyText"],
        ),
        Spacer(1, 8),
    ]
    for issue in rep.get("schema_issues") or []:
        story.append(Paragraph(f"• {issue}", styles["BodyText"]))
    story.append(Paragraph("Feature drift", styles["Heading2"]))
    story.append(_drift_table(rep.get("per_feature") or [], Table, TableStyle, colors))
    doc = SimpleDocTemplate(
        str(dest), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm
    )
    doc.build(story)
    return dest


def _drift_table(per_feature: list[dict], Table, TableStyle, colors):
    rows = [["Feature", "Kind", "PSI", "KS / Chi2 p-val", "Missing Δ", "Status"]]
    for f in per_feature:
        psi = "—" if f.get("psi") is None else f"{float(f['psi']):.4f}"
        pv = f.get("ks_pvalue") if f.get("kind") == "numeric" else f.get("chi2_pvalue")
        pv_s = "—" if pv is None else f"{float(pv):.4g}"
        md = f"{float(f.get('missing_delta', 0.0)):+.4f}"
        rows.append([str(f.get("name", "")), str(f.get("kind", "")), psi, pv_s, md, str(f.get("status", ""))])
    if len(rows) == 1:
        rows.append(["—", "—", "—", "—", "—", "No features"])
    t = Table(rows, colWidths=[125, 65, 65, 85, 65, 70])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.91, 0.93, 0.94)),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return t
