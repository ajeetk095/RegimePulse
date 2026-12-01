"""RegimePulse live dashboard."""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, data, model, signals  # noqa: E402
from core.theme import masthead, page_setup, report_failure  # noqa: E402
from core.ui import assistant, context_for, gauge, plotly, posture_banner, price_regime_chart, source_pill  # noqa: E402

page_setup("app", "📊")

with st.sidebar:
    st.markdown("##### Dashboard controls")
    symbol = st.selectbox("Market", config.SYMBOLS, index=0)
    period = st.select_slider("History window", ["6mo", "1y", "2y", "3y", "5y"], value="2y")
    refresh = st.button("🔄 Refresh live data", width="stretch")
    st.divider()

if refresh:
    st.cache_data.clear()

bundle, model_src = model.load_bundle()
hist_payload = data.load_history(symbol, period=period)
frame = hist_payload["frame"]
quote = data.load_quote(symbol)
returns = model.to_percent_returns(frame["Close"])

try:
    analysis = model.analyse(returns, bundle)
    ctx = signals.market_context(frame["Close"], analysis)
    rec = signals.recommend(analysis, ctx, live=hist_payload["source"] == "live")
except Exception as exc:
    report_failure("The model could not be applied to this window. Try a longer history window", exc)
    st.stop()

label, kind = source_pill(hist_payload["source"])
masthead(
    config.APP_NAME,
    f"{config.TAGLINE} · {symbol} · {analysis['n_obs']} daily observations "
    f"({analysis['window'][0]} → {analysis['window'][1]}).",
    badge=f"● {label}",
    badge_kind=kind,
)
st.markdown(
    "<div style='padding:.8rem 1rem;margin:-.35rem 0 1rem;border-radius:12px;"
    "background:linear-gradient(90deg,#eef2ff,#f0fdfa);border:1px solid #dbe5f4;'>"
    "<strong style='color:#312e81'>Read the regime. Measure the risk.</strong> "
    "<span style='color:#475569'>A clear view of volatility, market states, and downside scenarios.</span></div>",
    unsafe_allow_html=True,
)

metrics = st.columns(5)
metrics[0].metric(symbol, f"{quote['price']:,.2f}",
                  f"{quote['change_24h']:+.2f}% 1 bar" if pd.notna(quote["change_24h"]) else None)
metrics[1].metric("Forecast volatility", f"{analysis['sigma_next']:.2f}%/day",
                  f"{analysis['sigma_next'] - analysis['realised_30d']:+.2f} vs 30d", delta_color="off")
metrics[2].metric("Turbulence score", f"{analysis['score']:.0f}/100",
                  analysis["state"].capitalize(), delta_color="off")
metrics[3].metric("1-day 99% VaR", f"{analysis['var99']:.2f}%",
                  f"normal {analysis['var99_normal']:.2f}%", delta_color="off")
metrics[4].metric("1-day 95% VaR", f"{analysis['var95']:.2f}%",
                  f"normal {analysis['var95_normal']:.2f}%", delta_color="off")

if hist_payload["source"] != "live":
    st.warning(f"**Not live right now.** {hist_payload['note']}", icon="⚠️")

posture_banner(rec["stance"], rec["headline"], rec["risk_budget"], rec["composite"])
left, right = st.columns([1, 2], gap="large")
with left:
    st.markdown("##### Regime state")
    plotly(gauge(analysis["score"], analysis["confidence"]), key="gauge_home")
    st.caption("Filtered probability that today sits in the high-variance state, scaled to 0–100. It is not a price forecast.")
with right:
    st.markdown("##### Why this posture")
    rows = pd.DataFrame(rec["reasons"])
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"label": "Driver", "value": "Reading", "note": "Interpretation"})
    st.caption(f"Composite = 0.45 × regime + 0.35 × volatility percentile + 0.20 × trend risk "
               f"→ {rec['composite']:.0f}/100. Deterministic and auditable; thresholds 42 / 58 / 72.")

st.divider()
st.markdown("##### Price with the model's internal state")
plotly(price_regime_chart(frame, analysis), key="main_chart")
st.caption(f"Model: {model.describe(bundle)} · source: {model_src}")

st.divider()
st.markdown("##### Market context")
context_metrics = st.columns(4)
context_metrics[0].metric("20-day momentum", f"{ctx['mom20']:+.1f}%" if pd.notna(ctx["mom20"]) else "n/a")
context_metrics[1].metric("60-day momentum", f"{ctx['mom60']:+.1f}%" if pd.notna(ctx["mom60"]) else "n/a")
context_metrics[2].metric("From 60-day high", f"{ctx['drawdown60']:+.1f}%")
context_metrics[3].metric("Realised vol (10d)", f"{ctx['realised_10d']:.2f}%/day")

if rec["stress"]:
    st.error("**Stress flag.** A drawdown deeper than 12% combined with an elevated regime probability. Treat sizing with extra care.", icon="🚨")

with st.expander("What the numbers mean (plain language)"):
    st.markdown(f"""
**Forecast volatility — {analysis['sigma_next']:.2f}% per day.** The model's estimate of a typical one-day move, not a directional prediction.

**Turbulence score — {analysis['score']:.0f}/100.** The probability that the market is currently in its high-variance state.

**1-day 99% VaR — {analysis['var99']:.2f}%.** A loss threshold exceeded with probability around 1%; VaR is never a maximum loss.

**Risk posture — {rec['stance']}.** A sizing statement based on risk readings, not a trade recommendation.
""")

st.divider()
assistant("dashboard", context_for(analysis, rec, symbol, quote, hist_payload["note"]),
          title=f"Ask about {symbol} right now")
st.divider()
st.caption(f"{config.APP_NAME} v{config.VERSION} · {config.COURSE} · built by {config.DEV_NAME} · "
           f"[About Developer](mailto:{config.DEV_EMAIL}) · Educational use only — not financial advice.")
