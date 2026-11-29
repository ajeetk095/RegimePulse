"""
BTC Risk Lab — live dashboard.

Applies the project's fitted GARCH(1,1)-t and two-state Markov-switching model to
live daily data and reports a risk posture. Educational project, not advice.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core import config, data, model, signals  # noqa: E402
from core.theme import masthead, page_setup, report_failure  # noqa: E402
from core.ui import assistant, context_for, gauge, plotly, posture_banner, price_regime_chart, source_pill  # noqa: E402

page_setup("Dashboard", "📊")

# ---------------------------------------------------------------- controls
with st.sidebar:
    st.markdown("##### Controls")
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
    a = model.analyse(returns, bundle)
    ctx = signals.market_context(frame["Close"], a)
    rec = signals.recommend(a, ctx, live=hist_payload["source"] == "live")
except Exception as exc:                                    # never a blank page
    report_failure("The model could not be applied to this window. Try a longer history window", exc)
    st.stop()

label, kind = source_pill(hist_payload["source"])
masthead(
    "Live volatility & regime dashboard",
    f"{symbol} · model applied to {a['n_obs']} daily observations "
    f"({a['window'][0]} → {a['window'][1]}) · refresh for the latest bar.",
    badge=f"● {label}",
    badge_kind=kind,
)

# ---------------------------------------------------------------- quotes
c = st.columns(5)
c[0].metric(symbol, f"{quote['price']:,.2f}",
            f"{quote['change_24h']:+.2f}% 1 bar" if pd.notna(quote["change_24h"]) else None)
c[1].metric("Forecast volatility", f"{a['sigma_next']:.2f}%/day",
            f"{a['sigma_next'] - a['realised_30d']:+.2f} vs 30d", delta_color="off")
c[2].metric("Turbulence score", f"{a['score']:.0f}/100",
            a["state"].capitalize(), delta_color="off")
c[3].metric("1-day 99% VaR", f"{a['var99']:.2f}%",
            f"normal {a['var99_normal']:.2f}%", delta_color="off")
c[4].metric("1-day 95% VaR", f"{a['var95']:.2f}%",
            f"normal {a['var95_normal']:.2f}%", delta_color="off")

if hist_payload["source"] != "live":
    st.warning(f"**Not live right now.** {hist_payload['note']}", icon="⚠️")

st.write("")

# ---------------------------------------------------------------- posture
posture_banner(rec["stance"], rec["headline"], rec["risk_budget"], rec["composite"])

left, right = st.columns([1, 2], gap="large")
with left:
    st.markdown("##### Regime state")
    plotly(gauge(a["score"], a["confidence"]), key="gauge_home")
    st.caption("Filtered probability that today sits in the high-variance state, "
               "scaled to 0–100. It is not a price forecast.")
with right:
    st.markdown("##### Why this posture")
    rows = pd.DataFrame(rec["reasons"])
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"label": "Driver", "value": "Reading", "note": "Interpretation"})
    st.caption(f"Composite = 0.45 × regime + 0.35 × volatility percentile + 0.20 × trend risk "
               f"→ {rec['composite']:.0f}/100. Deterministic and auditable; thresholds 42 / 58 / 72.")

st.divider()

# ---------------------------------------------------------------- main chart
st.markdown("##### Price with the model's internal state")
plotly(price_regime_chart(frame, a), key="main_chart")
st.caption(f"Model: {model.describe(bundle)} · source: {model_src}")

# ---------------------------------------------------------------- context strip
st.divider()
st.markdown("##### Market context")
m = st.columns(4)
m[0].metric("20-day momentum", f"{ctx['mom20']:+.1f}%" if pd.notna(ctx["mom20"]) else "n/a")
m[1].metric("60-day momentum", f"{ctx['mom60']:+.1f}%" if pd.notna(ctx["mom60"]) else "n/a")
m[2].metric("From 60-day high", f"{ctx['drawdown60']:+.1f}%")
m[3].metric("Realised vol (10d)", f"{ctx['realised_10d']:.2f}%/day")

if rec["stress"]:
    st.error("**Stress flag.** A drawdown deeper than 12% combined with an elevated regime "
             "probability. Treat sizing with extra care.", icon="🚨")

with st.expander("What the numbers mean (plain language)"):
    st.markdown(
        f"""
**Forecast volatility — {a['sigma_next']:.2f}% per day.** The model's estimate of a typical
one-day move from here. If it says 3%, expect daily swings around 3% — not a fall of 3%.

**Turbulence score — {a['score']:.0f}/100.** The probability, from a two-state Markov model,
that the market is currently in its *high-variance* state. Above 65 is unusually choppy;
below 35 is calm. Mid-range means the two states are fighting and the label is weak.

**1-day 99% VaR — {a['var99']:.2f}%.** On roughly one day in a hundred, the loss should exceed
this. Because the model uses a Student-t distribution (fat tails), it is larger than the
{a['var99_normal']:.2f}% a normal model would give. VaR is a threshold, never a maximum loss.

**Risk posture — {rec['stance']}.** A sizing statement: how much of a normal position the
model's risk reading would justify. It says nothing about direction.
        """)

st.divider()
assistant("dashboard", context_for(a, rec, symbol, quote, hist_payload["note"]),
          title=f"Ask about {symbol} right now")

st.divider()
st.caption(
    f"BTC Risk Lab v{config.VERSION} · {config.COURSE} · built by {config.DEV_NAME} · "
    f"[Contact](mailto:{config.DEV_EMAIL}) · Educational use only — not financial advice."
)
