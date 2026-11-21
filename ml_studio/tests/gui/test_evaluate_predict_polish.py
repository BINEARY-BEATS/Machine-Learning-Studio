"""Evaluate / Predict polish tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ml_studio.app.config import AppConfig
from ml_studio.app.container import AppContainer
from ml_studio.gui.pages.evaluate_page import EvaluatePage
from ml_studio.gui.pages.predict_page import PredictPage
from ml_studio.gui.shell.top_bar import TopBar


@pytest.fixture
def container():
    return AppContainer(AppConfig())


def test_evaluate_show_metrics(qtbot, container):
    page = EvaluatePage(container)
    qtbot.addWidget(page)
    page.show_metrics({"accuracy": 0.91, "f1": 0.88})
    assert page._metrics_table.rowCount() == 2
    assert "0.9100" in page._primary_card._value.text() or "0.88" in page._primary_card._value.text()


def test_top_bar_breadcrumb(qtbot):
    bar = TopBar()
    qtbot.addWidget(bar)
    bar.set_breadcrumb(["ML Studio", "Prepare"])
    assert "Prepare" in bar._breadcrumb.text()
    assert "›" in bar._breadcrumb.text()


def test_predict_drift_tab_has_psi_controls(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    page._tabs.set_index(4)
    from PyQt6.QtWidgets import QLabel, QPushButton

    texts = [w.text() for w in page.findChildren(QLabel)]
    assert any("PSI" in t or "Drift" in t or "drift" in t for t in texts)
    assert any("Compute drift" in b.text() for b in page.findChildren(QPushButton))
    assert any("Export drift report" in b.text() for b in page.findChildren(QPushButton))
    assert hasattr(page, "_drift_table")
    assert page._drift_table.columnCount() == 4
    assert hasattr(page, "_drift_overall_chip")
    assert hasattr(page, "_drift_retrain_card")


def test_predict_drift_tab_alert_shows_retrain_and_exports_csv_pdf(qtbot, container, tmp_path):
    import numpy as np
    import pandas as pd
    from ml_studio.core.monitoring.drift import build_reference_stats
    from ml_studio.gui.pages.predict_drift import export_drift_report

    rng = np.random.default_rng(9)
    ref_df = pd.DataFrame(
        {
            "income": rng.normal(50.0, 5.0, size=150),
            "age": rng.normal(35.0, 6.0, size=150),
            "city": rng.choice(["Lahore", "Karachi"], size=150),
        }
    )
    new_df = pd.DataFrame(
        {
            "income": rng.normal(85.0, 5.0, size=150),  # severe drift -> alert
            "age": rng.normal(35.0, 6.0, size=150),      # ok
            "city": rng.choice(["Lahore", "Karachi"], size=150),
        }
    )
    batch_file = tmp_path / "batch_new.csv"
    new_df.to_csv(batch_file, index=False)

    page = PredictPage(container)
    qtbot.addWidget(page)
    predictor = MagicMock()
    predictor.pipeline.feature_schema = {}
    predictor.pipeline.reference_stats = build_reference_stats(ref_df)
    page.bind_predictor(predictor, ["income", "age", "city"], MagicMock())
    page._drift_path.setText(str(batch_file))
    rep = page._run_drift()

    assert rep is not None and rep.overall == "alert"
    assert page._drift_overall_chip.text() == "ALERT"
    assert not page._drift_retrain_card.isHidden()
    assert page._drift_table.rowCount() == 3
    # Sorted by severity descending: 'income' (alert) must be row 0
    assert page._drift_table.item(0, 0).text() == "income"

    csv_out = tmp_path / "drift_out.csv"
    pdf_out = tmp_path / "drift_out.pdf"
    export_drift_report(page, csv_path=csv_out, pdf_path=pdf_out)
    assert csv_out.exists() and len(pd.read_csv(csv_out)) == 3
    assert pdf_out.exists() and pdf_out.stat().st_size > 500


def test_predict_bind_shows_tabs(qtbot, container):
    page = PredictPage(container)
    qtbot.addWidget(page)
    predictor = MagicMock()
    predictor.pipeline.feature_schema = {}
    page.bind_predictor(predictor, ["a", "b"], MagicMock())
    assert page._empty.isHidden()
    assert "a" in page._inputs
