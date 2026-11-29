"""Simulation studio: re-estimate the model on a chosen window, then Monte-Carlo."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, data, model, signals  # noqa: E402
from core.theme import base_layout, masthead, page_setup, report_failure  # noqa: E402
from core.ui import assistant, context_for, fan_chart, plotly  # noqa: E402

page_setup("Simulator", "🎛")

masthead("Simulation studio",
         "Re-estimate the model on any window, stress its parameters, and Monte-Carlo "
         "the outcomes. Everything here runs on the live data you loaded.",
         badge="● simulation", badge_kind="live")

symbol = st.selectbox("Market", config.SYMBOLS, index=0, key="sim_symbol")
payload = data.load_history(symbol, period="5y")
frame = payload["frame"]
returns_full = model.to_percent_returns(frame["Close"])

st.markdown("##### 1 · Training window")
if len(returns_full) < 120:
    st.error(f"Only {len(returns_full)} observations are available for {symbol}; at least 120 are needed.")
    st.stop()
n_train = st.slider(
    "Use the most recent N trading days to estimate the model",
    min_value=120, max_value=int(len(returns_full)),
    value=int(min(500, len(returns_full))),
)
window_ret = returns_full.tail(int(n_train))
st.caption(f"Selected {len(window_ret)} observations: {window_ret.index[0].date()} → {window_ret.index[-1].date()}")
if payload["source"] != "live":
    st.warning(f"**Not live right now.** {payload['note']}", icon="⚠️")

st.markdown("##### 2 · Model parameters")
col = st.columns(3)
refit = col[0].toggle("Re-estimate GARCH on this window", value=False,
                      help="Off = use the parameters from model/model.pkl (fast, reproducible).")
dist = col[1].selectbox("Innovation distribution", ["t", "normal"], index=0, disabled=not refit,
                        help="Applies when GARCH is re-estimated.")
refit_regime = col[2].toggle("Re-estimate regime model", value=False,
                             help="Refitting the Markov model takes a few seconds.")

st.markdown("##### 3 · Stress and horizon")
col = st.columns(4)
shock = col[0].slider("Instant shock to last return (%)", -20.0, 20.0, 0.0, 0.5,
                      help="Applied before forecasting — a one-day stress test of the variance equation.")
horizon = col[1].slider("Horizon (trading days)", 5, 120, 30, 5)
n_paths = col[2].select_slider("Simulated paths", [500, 1000, 2000, 5000], value=2000)
conf = col[3].select_slider("VaR confidence", [0.90, 0.95, 0.99], value=0.95)

if st.button("▶ Run simulation", type="primary"):
    st.session_state["sim_ran"] = True

if not st.session_state.get("sim_ran"):
    st.info("Set a window and horizon, then run the simulation.", icon="🎛")
    st.stop()

with st.spinner("Estimating and simulating…"):
    try:
        bundle, src = model.load_bundle()
        garch = dict(bundle["garch"])
        markov = dict(bundle["markov"])
        notes = []

        if refit:
            garch = model.refit_garch(window_ret, dist=dist)
            notes.append(f"GARCH re-estimated (AIC {garch['aic']:.1f})")
        if refit_regime:
            try:
                markov = model.refit_markov(window_ret)
                notes.append("Markov regime model re-estimated")
            except Exception as exc:
                notes.append(f"Markov refit skipped ({type(exc).__name__})")

        var_path, _ = model.garch_filter(window_ret.values, garch["mu"], garch["omega"],
                                          garch["alpha"], garch["beta"],
                                          float(np.var(window_ret.values)))
        garch["hist_var"] = var_path.tolist()
        bundle = model.bundle_from(garch, markov, float(np.var(window_ret.values)))
        a = model.analyse(window_ret, bundle)
        paths = model.simulate_paths(window_ret, garch, horizon=horizon,
                                     n_paths=n_paths, shock_pct=shock)
        start_price = float(frame["Close"].iloc[-1])
        summary = model.path_summary(paths, start_price, conf=conf)
        ctx = signals.market_context(frame["Close"], a)
        rec = signals.recommend(a, ctx, live=payload["source"] == "live")
    except Exception as exc:
        report_failure("Simulation failed", exc)
        st.stop()

st.success("Simulation complete. " + (" ".join(notes) if notes else "Parameters from model.pkl."))

m = st.columns(5)
m[0].metric("Start price", f"{start_price:,.2f}")
m[1].metric(f"Median after {horizon}d", f"{summary['terminal_median']:,.2f}",
            f"{100 * (summary['terminal_median'] / start_price - 1):+.1f}%", delta_color="off")
m[2].metric("5th percentile", f"{summary['terminal_p05']:,.2f}",
            f"{100 * (summary['terminal_p05'] / start_price - 1):+.1f}%", delta_color="off")
m[3].metric(f"{int(conf * 100)}% horizon VaR", f"{summary['cumvar']:.1f}%",
            "cumulative", delta_color="off")
m[4].metric("P(end below today)", f"{summary['prob_loss']:.0f}%",
            f"{summary['n_paths']:,} paths", delta_color="off")

st.markdown(f"##### Simulated outcomes over {horizon} trading days")
plotly(fan_chart(summary, start_price, horizon), key="fan")
st.caption("The bands come from the GARCH-t recursion with a one-off shock applied to the "
           "last observed return. They describe risk, not a price forecast — the median path "
           "is near-flat because the model has almost no drift.")

tab1, tab2, tab3 = st.tabs(["Fitted parameters", "Volatility term structure", "Simulated paths"])

with tab1:
    g, mk = bundle["garch"], bundle["markov"]
    calm, turb = 1 - int(mk["turbulent"]), int(mk["turbulent"])
    nu = g.get("nu")
    rows = pd.DataFrame([
        ["mu (daily drift, %)", f"{g['mu']:.4f}", "mean of the return equation"],
        ["omega", f"{g['omega']:.4f}", "long-run variance constant"],
        ["alpha", f"{g['alpha']:.4f}", "reaction to yesterday's shock"],
        ["beta", f"{g['beta']:.4f}", "memory of past variance"],
        ["alpha + beta", f"{g['alpha'] + g['beta']:.4f}", "persistence (>0.99 = shocks fade very slowly)"],
        ["nu (t degrees of freedom)", f"{nu:.2f}" if nu else "—", "lower = fatter tails"],
        ["calm-state sigma (%/day)", f"{np.sqrt(mk['sigma2'][calm]):.2f}", "low-variance regime"],
        ["turbulent-state sigma (%/day)", f"{np.sqrt(mk['sigma2'][turb]):.2f}", "high-variance regime"],
        ["expected calm duration (days)", f"{mk['expected_duration'][calm]:.1f}", "average stay once calm"],
        ["expected turbulent duration (days)", f"{mk['expected_duration'][turb]:.1f}", "average stay once turbulent"],
    ], columns=["Parameter", "Value", "Meaning"])
    st.dataframe(rows, hide_index=True, width="stretch")

with tab2:
    shocked = window_ret.to_numpy().copy()
    shocked[-1] += shock                                  # same stress as the simulated paths
    nxt_s = garch["omega"] + garch["alpha"] * (shocked[-1] - garch["mu"]) ** 2 + garch["beta"] * var_path[-1]
    v = model.forecast_variance(nxt_s, garch["omega"], garch["alpha"], garch["beta"], horizon)
    ts = pd.DataFrame({"Day": np.arange(1, horizon + 1), "Forecast volatility (%/day)": np.sqrt(v)})
    fig = go.Figure(go.Scatter(x=ts["Day"], y=ts["Forecast volatility (%/day)"],
                               line=dict(color="#0891b2", width=2.2), fill="tozeroy",
                               fillcolor="rgba(8,145,178,.12)"))
    fig.update_xaxes(title_text="Trading day ahead")
    fig.update_yaxes(title_text="%/day")
    base_layout(fig, height=330, legend=False)
    plotly(fig, key="term")

with tab3:
    sample = summary["price_paths"][: min(120, len(summary["price_paths"]))]
    fig = go.Figure()
    for row in sample:
        fig.add_trace(go.Scatter(x=np.arange(1, horizon + 1), y=row, mode="lines", line=dict(width=0.6, color="rgba(79,70,229,.18)"),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=np.arange(1, horizon + 1), y=summary["median_path"], line=dict(color="#4f46e5", width=2.4),
                             name="Median"))
    fig.update_xaxes(title_text="Trading day ahead")
    fig.update_yaxes(title_text="USD")
    base_layout(fig, height=360)
    plotly(fig, key="paths")

st.divider()
assistant("simulator", {**context_for(a, rec, symbol, {"price": start_price, "fetched_at": payload["fetched_at"]},
                                      payload["note"]),
                        "simulation": {"horizon_days": horizon, "paths": n_paths,
                                       "shock_pct": shock, "cumulative_var_pct": round(summary["cumvar"], 2),
                                       "prob_end_below_start_pct": round(summary["prob_loss"], 1)}},
          title="Ask about this simulation")
