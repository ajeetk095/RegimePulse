"""Smoke-check every page module headlessly with Streamlit's AppTest.

Keys are mocked via environment variables so provider paths are exercised without
touching a real account.
"""
from __future__ import annotations

import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("FRED_API_KEY", "test-fred")
os.environ.setdefault("ALPHAVANTAGE_API_KEY", "test-av")
os.environ.setdefault("FMP_API_KEY", "test-fmp")
os.environ.setdefault("POLYGON_API_KEY", "test-poly")
os.environ.setdefault("EIA_API_KEY", "test-eia")
os.environ.setdefault("OILPRICEAPI_API_KEY", "test-oil")
os.environ.setdefault("GMAIL_ADDRESS", "test@example.com")
os.environ.setdefault("GMAIL_APP_PASSWORD", "test-app-password")

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

PAGES = [
    "app.py",
    "pages/1_Simulator.py",
    "pages/2_Market_data.py",
    "pages/3_Model_lab.py",
    "pages/4_Contact.py",
    "pages/5_About.py",
]


@pytest.mark.parametrize("path", sorted(str(p.relative_to(ROOT)) for d in ("core", "pages", "scripts", "tests")
                                        for p in (ROOT / d).glob("*.py")) + ["app.py"])
def test_file_compiles(path):
    # AppTest does not report compile errors through at.exception, so check them directly
    compile((ROOT / path).read_text(encoding="utf-8"), path, "exec")


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=180)
    at.run()
    assert not at.exception, f"{page} raised: {at.exception}"


def test_dashboard_shows_core_metrics():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Turbulence score" in labels
    assert "Forecast volatility" in labels


def test_contact_form_validation_blocks_empty_submit():
    at = AppTest.from_file(str(ROOT / "pages/4_Contact.py"), default_timeout=180)
    at.run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("required" in e.value for e in at.error)


def test_simulator_runs_end_to_end():
    at = AppTest.from_file(str(ROOT / "pages/1_Simulator.py"), default_timeout=180)
    at.run()
    next(b for b in at.button if "Run simulation" in b.label).click().run()
    assert not at.exception and not at.error
    assert any("horizon VaR" in m.label for m in at.metric)


def test_model_lab_buttons_work():
    at = AppTest.from_file(str(ROOT / "pages/3_Model_lab.py"), default_timeout=180)
    at.run()
    for label in ("ADF / KPSS", "regime model", "VIF", "GARCH specifications"):
        next(b for b in at.button if label in b.label).click().run()
        assert not at.exception and not at.error, label


def test_model_lab_coursework_sections():
    at = AppTest.from_file(str(ROOT / "pages/3_Model_lab.py"), default_timeout=180)
    at.run()

    def click(label):
        next(b for b in at.button if label in b.label).click().run()
        assert not at.exception, label
        assert not at.error, (label, [e.value for e in at.error])

    click("Test cointegration")                      # BTC pair: precondition fails, no ECM
    assert any("precondition" in w.value for w in at.warning)
    assert any("Not fitted" in i.value for i in at.info)
    at.radio(key="eq_pair").set_value(at.radio(key="eq_pair").options[1]).run()
    click("Test cointegration")                      # GOOGL/GOOG: cointegrated, ECM shown
    assert any("cointegrated" in s.value for s in at.success)
    assert any(m.label == "Half-life of a gap" for m in at.metric)
    click("Run PCA")
    assert any(m.label == "Largest VIF" for m in at.metric)
    click("Extract features")
    assert any(m.label == "Kalman signal-to-noise" for m in at.metric)


def test_chat_limit_falls_back_to_the_explainer(monkeypatch):
    from core import limits

    limits.reset()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("CHAT_HOURLY_LIMIT", "0")
    at = AppTest.from_file(str(ROOT / "pages/5_About.py"), default_timeout=180)
    at.run()
    at.chat_input[0].set_value("What are the model's limitations?").run()
    assert not at.exception
    assert any("limit reached" in c.value for c in at.caption)
    limits.reset()
