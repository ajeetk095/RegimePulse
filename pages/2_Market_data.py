"""Market data page: source health, optional providers, headlines, raw bars."""
from __future__ import annotations

import hashlib
import pathlib
import sys

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, data  # noqa: E402
from core.theme import masthead, page_setup  # noqa: E402
from core.ui import assistant  # noqa: E402

PROVIDERS = {
    "FRED (DGS10)": data.fred_series,
    "Alpha Vantage": data.alpha_vantage_daily,
    "FMP": data.fmp_quote,
    "Polygon": data.polygon_daily,
    "EIA": data.eia_brent,
    "OilPriceAPI": data.oilprice_latest,
}


@st.cache_data(ttl=3600, show_spinner=False)
def _probe(label: str, key_fingerprint: str) -> dict:
    """One real call per provider and key every hour, shared by all visitors.

    Hourly keeps even Alpha Vantage's 25 free requests a day from running out.
    """
    return PROVIDERS[label]()


def probe_provider(label: str) -> dict:
    name = config.PROVIDER_KEYS[label.split(" (")[0]]
    # a changed key gets a fresh call; the key itself is never part of the cache arguments
    return _probe(label, hashlib.sha256((config.secret(name) or "").encode()).hexdigest()[:12])


@st.cache_data(ttl=600, show_spinner=False)
def headlines() -> dict:
    return data.news_headlines()


page_setup("Market data", "🛰")

masthead("Market data",
         "Where every number on this site comes from. Yahoo Finance is the primary feed; the "
         "optional providers add macro and cross-asset context when their keys are configured.",
         badge="● source health", badge_kind="live")

symbol = st.selectbox("Market", config.SYMBOLS, index=0)
period = st.select_slider("History", ["6mo", "1y", "2y", "3y", "5y"], value="2y")
payload = data.load_history(symbol, period=period)
frame = payload["frame"]

st.markdown("##### Primary feed")
a, b, c = st.columns(3)
a.metric("Rows", f"{len(frame):,}")
b.metric("First bar", str(frame.index[0].date()))
c.metric("Last bar", str(frame.index[-1].date()))
kind_map = {"live": ("success", "Live from Yahoo Finance"),
            "cache": ("warning", "Served from local cache — Yahoo unreachable"),
            "bundled": ("warning", "Served from the committed dataset"),
            "synthetic": ("error", "Synthetic demo data")}
level, text = kind_map.get(payload["source"], ("info", payload["source"]))
getattr(st, level)(f"**{text}.** {payload['note']}")

with st.expander("Raw daily bars", expanded=False):
    st.dataframe(frame.tail(30).iloc[::-1], width="stretch")
    st.caption("auto_adjust=False is pinned deliberately, so prices match the original study.")

st.divider()
st.markdown("##### Optional providers")
st.caption("Configure any of these in `.streamlit/secrets.toml`. Missing keys are reported, never fatal.")
status = data.provider_status()
st.dataframe(status, hide_index=True, width="stretch",
             column_config={"Configured": st.column_config.CheckboxColumn("Key present")})

configured = status[status["Configured"]]["Provider"].tolist()
if not configured:
    st.info("No optional provider keys are configured yet — the core app runs entirely on Yahoo "
            "Finance without any key.", icon="🔑")

probe = st.columns(4)
for i, label in enumerate(list(PROVIDERS)[:4]):
    if probe[i % 4].button(f"Test {label}", width="stretch"):
        with st.spinner("Calling provider…"):
            res = probe_provider(label)
        if res.get("ok"):
            st.success(f"{label}: connected. Latest value {res.get('last')}")
        else:
            st.warning(f"{label}: {res.get('reason')}")

if st.button("Test EIA + OilPriceAPI"):
    for label in ("EIA", "OilPriceAPI"):
        res = probe_provider(label)
        (st.success if res.get("ok") else st.warning)(
            f"{label}: " + (f"latest {res.get('last')}" if res.get("ok") else str(res.get("reason"))))

st.caption("Provider test results are cached for one hour to protect API quotas.")

st.divider()
st.markdown("##### Headlines")
news = headlines()
if news.get("ok"):
    for item in news["items"]:
        st.markdown(f"- [{item['title']}]({item['link']}) — *{item['publisher']}*")
else:
    st.caption("Headlines are unavailable right now (Yahoo search endpoint did not respond).")

st.divider()
ctx = {"symbol": symbol, "price": float(frame["Close"].iloc[-1]),
       "fetched_at": payload["fetched_at"], "data_note": payload["note"],
       "dev_email": config.DEV_EMAIL}
assistant("market", ctx, title="Ask about the data")
