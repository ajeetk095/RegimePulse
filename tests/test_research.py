"""Coursework analyses: reproduction of the submitted notebook, and behaviour checks.

All of these run offline on the datasets committed in data/. The reference numbers in
the first tests are the printed outputs of notebooks/GWP2_submission_8665.ipynb.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.stattools import adfuller

from core import data, model, research


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """BTC exactly as the notebook saw it (volume not cleaned)."""
    return research.prepare(data.load_bundled("BTC-USD"), "BTC-USD", clean=False)


@pytest.fixture(scope="module")
def goog() -> pd.DataFrame:
    logs = {k: np.log(data.load_bundled(k)["Close"]).rename(f"ln {k}") for k in ("GOOGL", "GOOG")}
    return pd.concat(logs.values(), axis=1).dropna()


# ------------------------------------------------------------- reproduction
def test_reproduces_notebook_unit_root(raw):
    assert len(raw) == 1884
    stat, p_value = adfuller(raw["dClose"])[:2]
    assert stat == pytest.approx(-7.645346885768741, rel=1e-8)
    assert p_value == pytest.approx(1.8489879342183905e-11, rel=1e-4)


def test_reproduces_notebook_engle_granger_and_ecm(raw):
    eg = research.engle_granger(raw["Close"], raw["Volume"])
    assert eg["r2"] == pytest.approx(0.101, abs=5e-4)
    assert eg["beta"] == pytest.approx(3.736e-07, rel=1e-3)
    assert eg["durbin_watson"] == pytest.approx(0.074, abs=5e-4)
    assert eg["naive_adf_p"] == pytest.approx(0.92174914, abs=1e-6)
    ecm = research.error_correction(raw["Close"], raw["Volume"], eg["residuals"])
    assert ecm["phi"] == pytest.approx(-0.0013, abs=5e-5)
    assert ecm["phi_p"] == pytest.approx(0.347, abs=5e-4)


def test_reproduces_notebook_var_lag_orders(raw):
    var = research.var_model(raw[["dClose", "dVolume"]])
    assert var["orders"] == {"aic": 15, "bic": 6, "hqic": 15, "fpe": 15}
    assert var["lags"] == 6


def test_reproduces_notebook_markov_regimes(raw):
    with research._quiet():
        res = MarkovRegression(raw["dClose"].to_numpy(), k_regimes=2, trend="c",
                               switching_variance=True).fit()
    assert res.llf == pytest.approx(-15623.409, abs=0.05)


# ------------------------------------------------------------- behaviour
def test_volume_spike_is_the_only_value_changed():
    frame = data.load_bundled("BTC-USD")
    cleaned, spikes = research.clean_volume(frame["Volume"])
    assert list(frame.index[spikes]) == [pd.Timestamp("2021-02-26")]
    assert (cleaned[~spikes] == frame["Volume"][~spikes]).all()
    assert cleaned[spikes].iloc[0] < frame["Volume"][spikes].iloc[0]


def test_prepare_does_not_mutate_input_and_rejects_short_samples():
    frame = data.load_bundled("BTC-USD")
    before = frame.copy()
    research.prepare(frame)
    pd.testing.assert_frame_equal(frame, before)
    with pytest.raises(ValueError):
        research.prepare(frame.iloc[:50])


def test_price_volume_pair_fails_the_cointegration_precondition(raw):
    eg = research.engle_granger(raw["Close"], raw["Volume"])
    assert [o["order"] for o in eg["orders"]] == ["I(1)", "I(0)"]
    assert not eg["both_i1"] and not eg["cointegrated"]


def test_google_share_classes_are_cointegrated_and_error_correct(goog):
    eg = research.engle_granger(goog["ln GOOGL"], goog["ln GOOG"])
    assert eg["both_i1"] and eg["cointegrated"]
    ecm = research.error_correction(goog["ln GOOGL"], goog["ln GOOG"], eg["residuals"])
    assert ecm["corrects"] and ecm["phi"] < 0
    assert 0 < ecm["half_life_days"] < 60


@pytest.mark.parametrize("day", ["2021-02-26", "2021-02-27", "2023-06-15", "2025-02-27"])
def test_no_feature_uses_same_day_or_later_information(day):
    frame = data.load_bundled("BTC-USD")
    features, target = research.build_features(frame)
    assert features.index.equals(target.index)
    changed = frame.copy()
    changed.loc[day:, ["Close", "Volume"]] *= 3                # alter that day and everything after
    features_changed, _ = research.build_features(changed)
    pd.testing.assert_frame_equal(features.loc[:day], features_changed.loc[:day])


def test_a_day_without_volume_does_not_turn_returns_into_two_day_returns():
    frame = data.load_bundled("BTC-USD")
    gap = frame.index[300]
    frame.loc[gap, "Volume"] = 0
    features, target = research.build_features(frame)
    after, later = frame.index[301], frame.index[302]
    assert after not in features.index                          # its lagged volume is unusable
    assert gap in features.index and later in features.index
    close = frame["Close"]
    assert target[later] == pytest.approx(100 * (close[later] / close[after] - 1))
    prepared = research.prepare(frame, "BTC-USD", clean=False)
    assert gap not in prepared.index
    assert prepared.loc[later, "dClose"] == pytest.approx(close[later] - close[after])


def test_vif_filter_and_pca():
    features, _ = research.build_features(data.load_bundled("BTC-USD"))
    assert research.vif_table(features)["VIF"].iloc[0] > 10
    assert research.vif_table(features[research.low_vif_subset(features)])["VIF"].max() <= 10
    pca = research.pca_summary(features)
    assert pca["explained"].sum() == pytest.approx(1.0)
    assert pca["condition_standardised"] < pca["condition_raw"]


def test_remedy_comparison_ignores_the_future():
    features, target = research.build_features(data.load_bundled("BTC-USD"))
    table = research.remedy_comparison(features.iloc[:600], target.iloc[:600], n_splits=3)
    assert len(table) == 5 and np.isfinite(table["out_of_sample_mse"]).all()
    # the benchmark for the first fold can only know the training mean
    full = table.set_index("model").loc["OLS, all predictors"]
    assert full["better_than_full_ols_pct"] == pytest.approx(0.0)


def test_feature_extraction_panel():
    frame = data.load_bundled("BTC-USD")
    returns = model.to_percent_returns(frame["Close"])
    out = research.extract_features(returns)
    panel = out["panel"]
    assert panel.index.equals(returns.index)
    assert np.isfinite(panel.to_numpy()).all()
    assert (panel["conditional_variance"] > 0).all()
    assert "kalman_level_smoothed" in panel
    assert 0 < out["persistence"] <= 1.0001
    assert out["garch"]["nu"] > 2


def test_feature_extraction_rejects_decimal_returns():
    frame = data.load_bundled("BTC-USD")
    with pytest.raises(ValueError, match="percent"):
        research.extract_features(model.to_percent_returns(frame["Close"]) / 100)


def test_compare_garch_prefers_student_t():
    returns = model.to_percent_returns(data.load_bundled("BTC-USD")["Close"])
    table = research.compare_garch(returns).set_index("specification")
    assert table.loc["GARCH(1,1)-t", "AIC"] < table.loc["GARCH(1,1)-normal", "AIC"]
    assert (table["persistence"] <= 1.0001).all()
    assert table["AIC"].idxmin() == "EGARCH(1,1)-t" and table.loc["EGARCH(1,1)-t", "persistence"] < 0.999
    assert table["AIC"].is_monotonic_increasing
