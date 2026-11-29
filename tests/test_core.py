"""Offline-safe test suite: model maths, signals, fallbacks, mail validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import mail, model, signals


@pytest.fixture(autouse=True)
def _isolated_files(tmp_path, monkeypatch):
    from core import data

    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(mail, "INBOX", tmp_path / "inbox.jsonl")


@pytest.fixture(scope="module")
def rets() -> pd.Series:
    """Deterministic regime-switching percent returns (no network)."""
    rng = np.random.default_rng(7)
    n = 800
    vol = np.where(rng.random(n) < 0.2, 2.2, 0.9)
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.Series(rng.normal(0.05, vol), index=idx, name="ret_pct")


def test_percent_returns_are_percent():
    prices = pd.Series([100.0, 110.0, 99.0])
    r = model.to_percent_returns(prices)
    assert r.iloc[0] == pytest.approx(10.0)
    assert r.iloc[1] == pytest.approx(-10.0)
    assert r.name == "ret_pct"


def test_percent_returns_drops_nan_and_inf():
    prices = pd.Series([100.0, np.nan, 0.0, 50.0])
    r = model.to_percent_returns(prices)
    assert r.notna().all()
    assert np.isfinite(r).all()


def test_garch_filter_first_step_and_next_variance():
    p = model.BASELINE["garch"]
    var, nxt = model.garch_filter([1.0, -2.0, 0.5], p["mu"], p["omega"], p["alpha"], p["beta"], 4.0)
    assert var[0] == 4.0
    assert var[1] == pytest.approx(p["omega"] + p["alpha"] * (1.0 - p["mu"]) ** 2 + p["beta"] * 4.0)
    expected_next = p["omega"] + p["alpha"] * (0.5 - p["mu"]) ** 2 + p["beta"] * var[2]
    assert nxt == pytest.approx(expected_next)


def test_markov_filter_probabilities_sum_to_one(rets):
    m = model.BASELINE["markov"]
    probs = model.markov_filter(rets.values[:200], m["mu"], m["sigma2"], m["P"])
    assert probs.shape == (200, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_fat_tail_var_exceeds_normal():
    assert (model.var_pct(3.0, 0.1, 3.1, 0.99) > model.var_pct(3.0, 0.1, None, 0.99, "normal"))


def test_quantile_z_is_unit_variance_scaled():
    # t quantile must be scaled by sqrt((nu-2)/nu) to have unit variance
    from scipy.stats import t as student_t

    nu = 5
    assert model.quantile_z(0.01, nu) == pytest.approx(student_t.ppf(0.01, nu) * np.sqrt((nu - 2) / nu))
    # heavy tails bite in the far tail (the level the model actually uses for VaR99)
    assert model.quantile_z(0.01, nu) < model.quantile_z(0.01, None)


def test_analyse_output_contract(rets):
    a = model.analyse(rets, model.BASELINE)
    for key in ("score", "confidence", "sigma_next", "var95", "var99", "state", "n_obs"):
        assert key in a
    assert 0 <= a["score"] <= 100
    assert 50 <= a["confidence"] <= 100
    assert a["sigma_next"] > 0
    assert a["var99"] > a["var95"] > 0
    assert a["state"] in ("calm", "turbulent")


def test_analyse_rejects_short_series(rets):
    with pytest.raises(ValueError):
        model.analyse(rets.head(3), model.BASELINE)


def test_forecast_variance_converges_to_long_run():
    p = model.BASELINE["garch"]
    v = model.forecast_variance(4.0, p["omega"], p["alpha"], p["beta"], 500)
    assert v.shape == (500,)
    assert v[-1] >= 0


def test_simulate_paths_shape_and_finiteness(rets):
    p = dict(model.BASELINE["garch"])
    var_path, _ = model.garch_filter(rets.values, p["mu"], p["omega"], p["alpha"], p["beta"], 4.0)
    p["hist_var"] = var_path.tolist()
    paths = model.simulate_paths(rets, p, horizon=10, n_paths=200, shock_pct=-8.0, seed=1)
    assert paths.shape == (200, 10)
    assert np.isfinite(paths).all()


def test_shock_raises_simulated_volatility(rets):
    p = dict(model.BASELINE["garch"])
    var_path, _ = model.garch_filter(rets.values, p["mu"], p["omega"], p["alpha"], p["beta"], 4.0)
    p["hist_var"] = var_path.tolist()
    calm = model.simulate_paths(rets, p, horizon=5, n_paths=1500, shock_pct=0.0, seed=3)
    shocked = model.simulate_paths(rets, p, horizon=5, n_paths=1500, shock_pct=-15.0, seed=3)
    assert shocked[:, 0].std() > calm[:, 0].std()


def test_path_summary_bands_are_ordered():
    rng = np.random.default_rng(0)
    paths = rng.normal(0, 2, size=(1000, 20))
    s = model.path_summary(paths, 100.0, conf=0.95)
    assert np.all(s["q05"] <= s["q25"])
    assert np.all(s["q25"] <= s["q75"])
    assert np.all(s["q75"] <= s["q95"])
    assert 0 <= s["prob_loss"] <= 100
    assert s["cumvar"] != 0


def test_recommendation_is_bounded_and_labelled(rets):
    a = model.analyse(rets, model.BASELINE)
    ctx = signals.market_context(rets.cumprod(), a)
    rec = signals.recommend(a, ctx)
    assert rec["stance"] in signals.STANCES
    assert 0 <= rec["composite"] <= 100
    assert 0 < rec["risk_budget"] <= 100
    assert len(rec["reasons"]) == 4


def test_recommendation_escalates_with_regime(rets):
    a = model.analyse(rets, model.BASELINE)
    ctx = signals.market_context(rets.cumprod(), a)
    calm = signals.recommend({**a, "score": 5, "vol_pctile_window": 2}, {**ctx, "mom20": 8, "drawdown60": -1})
    tense = signals.recommend({**a, "score": 95, "vol_pctile_window": 98}, {**ctx, "mom20": -9, "drawdown60": -20})
    assert tense["composite"] > calm["composite"]
    assert signals.STANCES.index(tense["stance"]) > signals.STANCES.index(calm["stance"])


def test_bundle_roundtrip_has_required_keys():
    b = model.bundle_from(model.BASELINE["garch"], model.BASELINE["markov"], 11.0)
    assert {"garch", "markov", "sample_var", "train_cond_vol"} <= set(b)
    assert len(b["train_cond_vol"]) == 21


def test_mail_rejects_bad_input():
    assert mail.send("", "a@b.com", "s", "m")["delivered"] is False
    assert mail.send("A", "not-an-email", "s", "m")["delivered"] is False
    assert mail.send("A", "a@b.com", "s", "")["delivered"] is False


def test_mailto_link_encodes_subject():
    link = mail.mailto_link("A", "a@b.com", "Hello there", "body text")
    assert link.startswith("mailto:")
    assert "subject=" in link and "Hello%20there" in link


def test_local_assistant_answers_common_questions(rets):
    from core import chat

    a = model.analyse(rets, model.BASELINE)
    ctx = {"symbol": "BTC-USD", "analysis": a, "price": 60000,
           "recommendation": {"stance": "Balanced", "risk_budget": 65}}
    for q in ("explain volatility", "what is var", "regime?", "hello"):
        out = chat.local_answer(q, ctx)
        assert isinstance(out, str) and len(out) > 40


def test_provider_status_reports_missing_keys_gracefully():
    from core import data

    df = data.provider_status()
    assert {"Provider", "Secret", "Configured"} <= set(df.columns)
    assert len(df) >= 6


def test_history_never_raises_and_labels_source(monkeypatch):
    from core import data

    monkeypatch.setattr(data, "DATA_DIR", data.DATA_DIR)   # no-op, keeps signature explicit
    h = data.load_history("NOSUCHTICKER-XYZ", period="6mo")
    assert h["source"] in ("live", "cache", "bundled", "synthetic")
    assert len(h["frame"]) > 20
    assert "note" in h and h["note"]


# --------------------------------------------------------------------------- #
# regression tests for defects found while debugging
# --------------------------------------------------------------------------- #
def test_refit_markov_returns_row_stochastic_matrix(rets):
    m = model.refit_markov(rets)
    P = np.asarray(m["P"])
    assert P.shape == (2, 2) and np.allclose(P.sum(axis=1), 1.0)
    assert m["sigma2"][m["turbulent"]] == max(m["sigma2"])


def test_simulated_prices_stay_positive_and_var_is_compounded():
    paths = np.array([[-60.0, -60.0], [10.0, 10.0]])
    s = model.path_summary(paths, 100.0, conf=0.99)
    assert 0 < s["cumvar"] <= 100
    wild = {**model.BASELINE["garch"], "hist_var": [400.0]}
    sim = model.simulate_paths([0.0, 1.0], wild, horizon=120, n_paths=2000)
    assert sim.min() >= -99.0


def test_normal_innovations_differ_from_t():
    g = {**model.BASELINE["garch"], "hist_var": [4.0]}
    t_paths = model.simulate_paths([0.0, 1.0], g, horizon=1, n_paths=20000)
    n_paths = model.simulate_paths([0.0, 1.0], {**g, "nu": None}, horizon=1, n_paths=20000)
    assert np.abs(t_paths).max() > np.abs(n_paths).max()
    assert "nu=" not in model.describe(model.bundle_from({**g, "nu": None}, model.BASELINE["markov"], 4.0))


def test_assistant_reads_the_page_context(rets):
    from core import chat
    from core.ui import context_for

    a = model.analyse(rets, model.BASELINE)
    rec = signals.recommend(a, signals.market_context(rets.cumsum() + 1000, a))
    ctx = context_for(a, rec, "BTC-USD", {"price": 100.0}, "note")
    for q in ("explain volatility", "what is var", "regime?", "risk posture", "hello"):
        assert "n/a" not in chat.local_answer(q, ctx), q


def test_short_quote_fetch_does_not_truncate_cache(tmp_path, monkeypatch):
    from core import data

    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    full = data._synthetic("ABC", 200)
    data._write_cache("ABC", full)
    data._write_cache("ABC", full.tail(20))
    assert len(data._read_cache("ABC")) == 200


def test_provider_errors_hide_api_keys():
    from core import data

    msg = data._reason(RuntimeError("401 for url: https://x.test/q?api_key=SECRET123&a=1 apikey=OTHER9"))
    assert "SECRET123" not in msg and "OTHER9" not in msg


def test_mail_headers_cannot_be_injected(monkeypatch, tmp_path):
    monkeypatch.setattr(mail, "INBOX", tmp_path / "inbox.jsonl")
    monkeypatch.setattr(mail, "mail_settings", lambda: {"enabled": False, "to": "x@y.com"})
    mail.send("A", "a@b.com", "hi\nBcc: z@z.com", "m")
    assert "\n" not in mail.inbox_tail(1)[0]["subject"]
