"""Model lab: the econometrics behind the dashboard, run on live data on demand."""
from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, data, model, research  # noqa: E402
from core.theme import base_layout, masthead, page_setup, plotly, report_failure  # noqa: E402
from core.ui import assistant  # noqa: E402

BTC_PAIR = "BTC price vs BTC volume (coursework)"
GOOG_PAIR = "GOOGL vs GOOG log price (a pair that does cointegrate)"


@st.cache_data(show_spinner=False, max_entries=8)
def equilibrium(pair: str, clean: bool) -> dict:
    """Cointegration, ECM and VAR on the committed data, so every run gives the same numbers."""
    if pair == BTC_PAIR:
        raw = data.load_bundled("BTC-USD")
        if raw is None:
            raise FileNotFoundError("data/BTC_USD.csv is missing")
        f = research.prepare(raw, "BTC-USD", clean=clean)
        y, x = f["Close"], f["Volume"]
        var_data = pd.DataFrame({"ΔClose": f["dClose"], "ΔVolume (bn)": f["dVolume"] / 1e9})
    else:
        raw = {name: data.load_bundled(name) for name in ("GOOGL", "GOOG")}
        if any(v is None for v in raw.values()):
            raise FileNotFoundError("data/GOOGL.csv or data/GOOG.csv is missing")
        logs = pd.concat([np.log(v["Close"]).rename(f"ln {k}") for k, v in raw.items()], axis=1).dropna()
        y, x = logs["ln GOOGL"], logs["ln GOOG"]
        var_data = (100 * logs.diff()).rename(columns=lambda c: f"Δ {c} (%)")
    eg = research.engle_granger(y, x)
    return {"eg": eg,
            "ecm": research.error_correction(y, x, eg["residuals"]) if eg["cointegrated"] else None,
            "var": research.var_model(var_data),
            "window": (str(y.index[0].date()), str(y.index[-1].date()))}


@st.cache_data(show_spinner=False, max_entries=16)
def collinearity(frame: pd.DataFrame, symbol: str) -> dict:
    features, target = research.build_features(frame)
    if len(features) < 250:
        raise research.InsufficientData("Fewer than 250 usable days with volume. Choose another market.")
    return {"n": len(features), "vif": research.vif_table(features), "pca": research.pca_summary(features),
            "remedies": research.remedy_comparison(features, target)}


@st.cache_data(show_spinner=False, max_entries=16)
def features_of(returns_pct: pd.Series) -> dict:
    return {**research.extract_features(returns_pct), "specs": research.compare_garch(returns_pct)}


page_setup("Model lab", "🔬")

masthead("Model lab",
         "The four challenges of the group project, run on demand: non-stationarity, "
         "regime switching, multicollinearity and feature extraction.",
         badge="● econometrics", badge_kind="live")

symbol = st.selectbox("Market", config.SYMBOLS, index=0)
payload = data.load_history(symbol, period="5y")
frame = payload["frame"]
ret = model.to_percent_returns(frame["Close"])

st.caption(f"{payload['note']} · {len(ret):,} daily returns")

t1, t2, t3, t4 = st.tabs(["① Stationarity", "② Regime switching", "③ Multicollinearity", "④ Feature extraction"])

# ---------------------------------------------------------------- stationarity
with t1:
    st.markdown("**ADF** tests the null of a unit root; **KPSS** tests the null of stationarity. "
                "Read them together — agreement is the only unambiguous verdict.")
    if st.button("Run ADF / KPSS on price, log-price and returns"):
        from statsmodels.tsa.stattools import adfuller, kpss

        rows = []
        series = {"Close": frame["Close"], "ln(Close)": np.log(frame["Close"]), "returns %": ret}
        for name, s in series.items():
            s = s.dropna()
            adf = adfuller(s, autolag="AIC")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")           # p-values outside the table are reported as bounds
                kp = kpss(s, regression="c", nlags="auto")
            kp_p = float(kp[1])
            kp_txt = "≥ 0.10" if kp_p >= 0.10 else ("≤ 0.01" if kp_p <= 0.01 else f"{kp_p:.4f}")
            if adf[1] < 0.05 and kp_p >= 0.05:
                verdict = "I(0) stationary"
            elif adf[1] >= 0.05 and kp_p < 0.05:
                verdict = "I(1) unit root"
            else:
                verdict = "conflicting"
            rows.append([name, round(adf[0], 3), f"{adf[1]:.4f}", f"{kp[0]:.3f}", kp_txt, verdict])
        st.dataframe(pd.DataFrame(rows, columns=["Series", "ADF stat", "ADF p", "KPSS stat", "KPSS p", "Verdict"]),
                     hide_index=True, width="stretch")
        st.info("The verdict that matters: returns are stationary, price levels are not. Every model "
                "below is therefore estimated on percent returns.", icon="✅")

    st.divider()
    st.markdown("##### From unit roots to equilibrium: cointegration → ECM → VAR")
    st.caption("Uses the daily data committed to the repository (not the market selected above), "
               "so the results are the same on every run.")
    pair = st.radio("Pair", [BTC_PAIR, GOOG_PAIR], key="eq_pair")
    clean = True
    if pair == BTC_PAIR:
        clean = st.checkbox("Interpolate the isolated volume spike of 2021-02-26", value=True,
                            help="Turn this off to reproduce the figures in the submitted notebook.")
    if st.button("Test cointegration and fit ECM / VAR"):
        with st.spinner("Estimating…"):
            try:
                res = equilibrium(pair, clean)
                eg, ecm, var = res["eg"], res["ecm"], res["var"]
                st.caption(f"{eg['n']:,} daily observations, {res['window'][0]} → {res['window'][1]}")
                st.dataframe(pd.DataFrame(
                    [[o["series"], f"{o['level_p']:.4f}", f"{o['difference_p']:.4f}", o["order"]]
                     for o in eg["orders"]],
                    columns=["Series", "ADF p (level)", "ADF p (difference)", "Integration order"]),
                    hide_index=True, width="stretch")
                c = st.columns(4)
                c[0].metric("Level regression R²", f"{eg['r2']:.3f}")
                c[1].metric("Durbin-Watson", f"{eg['durbin_watson']:.3f}")
                c[2].metric("Cointegration p", f"{eg['p_value']:.4f}", help="Engle-Granger, MacKinnon values")
                c[3].metric("Plain ADF p", f"{eg['naive_adf_p']:.4f}",
                            help="Wrong critical values for regression residuals; shown for comparison")
                if not eg["both_i1"]:
                    st.warning("Engle-Granger needs both series to be I(1). This pair fails that "
                               "precondition, so the level regression is not an equilibrium relationship.")
                elif eg["cointegrated"]:
                    st.success("Both series are I(1) and the residuals are stationary: the pair is cointegrated.")
                else:
                    st.warning("No cointegration: treat the level regression as spurious.")

                st.markdown("**Error-correction model**")
                if ecm is None:
                    st.info("Not fitted. Without cointegration there is no equilibrium gap to correct.")
                else:
                    c = st.columns(4)
                    c[0].metric("Adjustment speed φ", f"{ecm['phi']:.4f}")
                    c[1].metric("p-value of φ", f"{ecm['phi_p']:.2g}")
                    c[2].metric("Half-life of a gap", f"{ecm['half_life_days']:.1f} days"
                                if ecm["corrects"] else "n/a")
                    c[3].metric("R²", f"{ecm['r2']:.3f}")

                st.markdown("**Vector autoregression on the differences**")
                st.dataframe(pd.DataFrame([{k.upper(): v for k, v in var["orders"].items()}]),
                             hide_index=True, width="stretch")
                c = st.columns(4)
                c[0].metric("Lags used (BIC)", var["lags"])
                c[1].metric("Stable", "Yes" if var["stable"] else "No")
                c[2].metric("Residual whiteness p", f"{var['whiteness_p']:.2g}")
                c[3].metric("Granger p", f"{var['granger_p']:.2g}", help=var["granger"])
                notes = [f"Granger test: {var['granger']}."]
                if var["whiteness_p"] < 0.05:
                    notes.append("The residuals are still autocorrelated, so read the coefficients with caution.")
                if var["max_lags"] in var["orders"].values():
                    notes.append(f"At least one criterion chose the maximum of {var['max_lags']} lags.")
                st.caption(" ".join(notes))
            except Exception as exc:
                report_failure("Analysis failed", exc)

# ---------------------------------------------------------------- regime
with t2:
    st.markdown("Two-state Hamilton Markov switching with switching variance, on live percent returns.")
    if st.button("Estimate regime model on live data"):
        with st.spinner("Estimating…"):
            try:
                mk = model.refit_markov(ret)
                st.success(f"Converged on {mk['n_obs']:,} observations (log-likelihood {mk['loglik']:.1f}).")
                rows = pd.DataFrame({
                    "State": ["Turbulent" if i == mk["turbulent"] else "Calm" for i in range(len(mk["mu"]))],
                    "Mean (%/day)": [round(m, 3) for m in mk["mu"]],
                    "Sigma (%/day)": [round(float(np.sqrt(v)), 2) for v in mk["sigma2"]],
                    "Expected duration (days)": [round(d, 1) for d in mk["expected_duration"]],
                })
                st.dataframe(rows, hide_index=True, width="stretch")
                st.caption("Turbulent state = the one with the higher variance. Expected duration is "
                           "1 / (1 − p_ii) from the estimated transition matrix.")
            except Exception as exc:
                report_failure("Estimation failed", exc)

# ---------------------------------------------------------------- multicollinearity
with t3:
    st.markdown("Variance Inflation Factors on lagged returns and volatility proxies — the check "
                "that decides whether the predictors can be used together.")
    if st.button("Compute VIF on lagged features"):
        from sklearn.linear_model import LinearRegression

        d = pd.DataFrame({"r_lag1": ret.shift(1), "r_lag2": ret.shift(2),
                          "abs_r_lag1": ret.abs().shift(1),
                          "vol20": ret.rolling(20).std().shift(1)}).dropna()   # all lagged: no look-ahead
        feats = ["r_lag1", "r_lag2", "abs_r_lag1", "vol20"]
        rows = []
        for f in feats:
            others = [c for c in feats if c != f]
            lr = LinearRegression().fit(d[others], d[f])
            r2 = lr.score(d[others], d[f])
            rows.append([f, round(1.0 / max(1e-9, 1.0 - r2), 2), round(r2, 3)])
        st.dataframe(pd.DataFrame(rows, columns=["Feature", "VIF", "R² vs the others"]),
                     hide_index=True, width="stretch")
        st.caption("VIF above ~10 means the feature is nearly a linear combination of the others — "
                   "drop it, or use PCA / ridge instead of OLS.")

    st.divider()
    st.markdown("##### A larger predictor set, PCA and remedies")
    st.caption("Eleven predictors (moving-average gaps, rolling volatilities, momentum, log volume), "
               "all lagged one day, used to predict the next daily return.")
    if st.button("Run PCA and compare remedies"):
        with st.spinner("Fitting across time-series folds…"):
            try:
                res = collinearity(frame, symbol)
                pca, remedies = res["pca"], res["remedies"]
                c = st.columns(4)
                c[0].metric("Usable days", f"{res['n']:,}")
                c[1].metric("Largest VIF", f"{res['vif']['VIF'].iloc[0]:.1f}")
                c[2].metric("Components for 90%", pca["components_for_90"])
                c[3].metric("Condition no. (standardised)", f"{pca['condition_standardised']:.1f}",
                            help=f"Before standardising: {pca['condition_raw']:,.0f}")
                left, right = st.columns(2)
                left.dataframe(res["vif"].round(2), hide_index=True, width="stretch")
                right.dataframe(pca["loadings"].round(3), width="stretch")
                fig = go.Figure(go.Bar(x=[f"PC{i + 1}" for i in range(len(pca["explained"]))],
                                       y=100 * pca["explained"]))
                fig.update_yaxes(title_text="Variance explained (%)")
                base_layout(fig, height=300, legend=False)
                plotly(fig, key="pca_scree")
                st.dataframe(remedies.rename(columns={
                    "model": "Model", "out_of_sample_mse": "Out-of-sample MSE",
                    "better_than_full_ols_pct": "Better than full OLS (%)"}).round(4),
                    hide_index=True, width="stretch")
                mse = remedies.set_index("model")["out_of_sample_mse"]
                gain = 100 * (1 - mse.drop("Training mean (benchmark)").min() / mse["Training mean (benchmark)"])
                if gain < 1:
                    st.info("No model beats simply predicting the training mean by 1% or more: these "
                            "predictors hold little usable signal for the next day's return.")
                else:
                    st.info(f"The best model improves on the training-mean benchmark by {gain:.1f}% "
                            "out of sample.")
            except research.InsufficientData as exc:
                st.error(str(exc))
            except Exception as exc:
                report_failure("Analysis failed", exc)

# ---------------------------------------------------------------- features / models
with t4:
    st.markdown("GARCH(1,1) with Student-t versus normal innovations on the same window. "
                "Lower AIC/BIC is better; the table is rebuilt from the loaded data each time.")
    if st.button("Compare GARCH specifications"):
        with st.spinner("Fitting two specifications…"):
            try:
                g_t = model.refit_garch(ret, dist="t")
                g_n = model.refit_garch(ret, dist="normal")
                rows = pd.DataFrame([
                    ["GARCH(1,1)-t", round(g_t["aic"], 2), round(g_t["bic"], 2),
                     round(g_t["loglik"], 2), round(g_t["persistence"], 4)],
                    ["GARCH(1,1)-normal", round(g_n["aic"], 2), round(g_n["bic"], 2),
                     round(g_n["loglik"], 2), round(g_n["persistence"], 4)],
                ], columns=["Specification", "AIC", "BIC", "Log-likelihood", "α+β"])
                st.dataframe(rows, hide_index=True, width="stretch")
                best = "GARCH(1,1)-t" if g_t["aic"] < g_n["aic"] else "GARCH(1,1)-normal"
                st.success(f"Lower AIC on this window: **{best}** "
                           f"(ΔAIC = {abs(g_t['aic'] - g_n['aic']):.2f}).")
            except Exception as exc:
                report_failure("Comparison failed", exc)

    st.divider()
    st.markdown("##### The four extracted features")
    st.caption("ARMA(1,0,1) conditional mean, GARCH(1,1)-t conditional variance, squared returns and "
               "a Kalman-smoothed local level, all on percent returns. These are in-sample estimates: "
               "the parameters and the Kalman level use the whole window.")
    if st.button("Extract features"):
        with st.spinner("Estimating…"):
            try:
                res = features_of(ret)
                panel = res["panel"]
                titles = {"conditional_mean": "Conditional mean (ARMA, %)",
                          "conditional_variance": "Conditional variance (GARCH, %²)",
                          "squared_return": "Squared return (%²)",
                          "kalman_level_smoothed": "Kalman level (smoothed, %)"}
                fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                    subplot_titles=list(titles.values()))
                for row, column in enumerate(titles, start=1):
                    fig.add_trace(go.Scatter(x=panel.index, y=panel[column], mode="lines",
                                             line=dict(width=1), name=titles[column]), row=row, col=1)
                base_layout(fig, height=720, legend=False)
                plotly(fig, key="features")
                c = st.columns(3)
                c[0].metric("GARCH α+β", f"{res['persistence']:.4f}")
                c[1].metric("Student-t ν", f"{res['garch']['nu']:.2f}")
                c[2].metric("Kalman signal-to-noise", f"{res['signal_to_noise']:.1e}")
                if res["persistence"] >= 0.9999:
                    st.warning("α+β sits on the optimiser's upper bound of 1, so treat it as a boundary "
                               "solution. Compare the persistence of the other specifications below.")
                st.dataframe(res["specs"].round({"persistence": 4, "log_likelihood": 2, "AIC": 2, "BIC": 2}).rename(columns={
                    "specification": "Specification", "persistence": "Persistence",
                    "log_likelihood": "Log-likelihood",
                    "converged": "Converged"}), hide_index=True, width="stretch")
                st.download_button("Download the feature table (CSV)", panel.to_csv().encode("utf-8"),
                                   file_name=f"features_{symbol}.csv", mime="text/csv", on_click="ignore")
            except research.InsufficientData as exc:
                st.error(str(exc))
            except Exception as exc:
                report_failure("Feature extraction failed", exc)

st.divider()
assistant("lab", {"symbol": symbol, "price": float(frame["Close"].iloc[-1]),
                  "fetched_at": payload["fetched_at"], "data_note": payload["note"],
                  "dev_email": config.DEV_EMAIL}, title="Ask about the econometrics")
