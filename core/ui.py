"""Shared page widgets — charts, tables and the per-page AI assistant."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import chat, limits
from .config import DEV_EMAIL, chat_settings
from .theme import AMBER, CYAN, GREEN, INDIGO, RED, base_layout, plotly, posture_banner, source_pill  # noqa: F401


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #
def gauge(score: float, confidence: float) -> go.Figure:
    colour = GREEN if score < 35 else (AMBER if score < 65 else RED)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(score),
        number={"suffix": "/100", "font": {"size": 30, "color": colour}},
        title={"text": f"Turbulence score<br><span style='font-size:11px;color:#5b6577'>"
                       f"state confidence {confidence:.0f}%</span>", "font": {"size": 12}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1",
                     "tickfont": {"size": 10}},
            "bar": {"color": colour, "thickness": 0.28},
            "bgcolor": "white", "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#ecfdf5"},
                {"range": [35, 65], "color": "#fffbeb"},
                {"range": [65, 100], "color": "#fef2f2"},
            ],
            "threshold": {"line": {"color": "#0f172a", "width": 2}, "thickness": 0.75, "value": 65},
        },
    ))
    fig.update_layout(template="plotly_white", height=248, margin=dict(l=18, r=18, t=48, b=6),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif"))
    return fig


def price_regime_chart(hist: pd.DataFrame, a: dict) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.68, 0.32],
                        subplot_titles=("Price (close)", "Model state: P(turbulent) and conditional volatility"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Close"], name="Close",
                             line=dict(color=INDIGO, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=a["p_turb"].index, y=a["p_turb"].values * 100, name="P(turbulent) %",
                             line=dict(color=RED, width=1.4), fill="tozeroy",
                             fillcolor="rgba(220,38,38,.12)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=a["cond_vol"].index, y=a["cond_vol"].values, name="GARCH vol (%/day)",
                             line=dict(color=CYAN, width=1.4, dash="dot")), row=2, col=1)
    fig.update_yaxes(title_text="USD", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    base_layout(fig, height=470)
    for ann in fig.layout.annotations:
        ann.font.size = 11
        ann.font.color = "#5b6577"
        ann.x = 0
        ann.xanchor = "left"
    return fig


def fan_chart(summary: dict, start_price: float, horizon: int) -> go.Figure:
    x = np.arange(1, horizon + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=summary["q95"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=summary["q05"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(79,70,229,.10)", name="5–95% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=summary["q75"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=summary["q25"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(79,70,229,.22)", name="25–75% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=summary["median_path"], name="Median path",
                             line=dict(color=INDIGO, width=2.4)))
    fig.add_hline(y=start_price, line=dict(color="#94a3b8", width=1, dash="dash"),
                  annotation_text="today", annotation_position="bottom right")
    fig.update_xaxes(title_text="Trading day ahead")
    fig.update_yaxes(title_text="Simulated price (USD)")
    base_layout(fig, height=420)
    return fig

# --------------------------------------------------------------------------- #
# the assistant
# --------------------------------------------------------------------------- #
def _reply(messages: list[dict], context: dict) -> dict:
    """Answer the latest question, counting hosted-model calls against the rate limit."""
    limited = None
    if chat_settings().get("enabled"):
        wait = limits.acquire("chat", st.session_state)
        if wait:
            limited = (f"AI request limit reached — answered by the built-in explainer. "
                       f"Try again in {limits.human_wait(wait)}.")
    return chat.ask(messages, context, limited=limited)


def assistant(page_key: str, context: dict, title: str = "Ask the analyst") -> None:
    """Per-page assistant: talks about exactly what is on this page."""
    state_key = f"chat_{page_key}"
    if state_key not in st.session_state:
        st.session_state[state_key] = []
    msgs = st.session_state[state_key]

    with st.container(border=True):
        head = st.columns([3, 1])
        with head[0]:
            st.markdown(f"**💬 {title}**")
            st.caption("Answers use the live numbers on this page. No investment advice — risk only.")
        with head[1]:
            cfg = chat_settings()
            st.caption(f"Engine: {cfg['provider'] if cfg.get('enabled') else 'built-in explainer'}")
            if msgs and st.button("Clear", key=f"clr_{page_key}"):
                st.session_state[state_key] = []
                st.rerun()

        suggestions = chat.SUGGESTIONS.get(page_key, ["What am I looking at?"])
        if not msgs:
            st.markdown("<div class='small'>Try one of these:</div>", unsafe_allow_html=True)
            cols = st.columns(min(2, len(suggestions)))
            for i, s in enumerate(suggestions):
                if cols[i % len(cols)].button(s, key=f"sg_{page_key}_{i}"):
                    msgs.append({"role": "user", "content": s})
                    reply = _reply(msgs, context)
                    msgs.append({"role": "assistant", "content": reply["answer"], "meta": _meta(reply)})
                    st.rerun()

        history = st.container()                          # stays above the input box
        prompt = st.chat_input("Ask about this page — e.g. 'explain this in simple terms'",
                               key=f"in_{page_key}",
                               max_chars=chat.MAX_QUESTION_CHARS)
        if prompt:
            msgs.append({"role": "user", "content": prompt})
            with st.spinner("Reading the page…"):
                reply = _reply(msgs, context)
            msgs.append({"role": "assistant", "content": reply["answer"], "meta": _meta(reply)})

        with history:
            for m in msgs:
                with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "📊"):
                    st.markdown(m["content"])
                    if m.get("meta"):
                        st.caption(m["meta"])


def _meta(reply: dict) -> str:
    if reply.get("online"):
        return f"Answered by {reply['provider']} · {reply['model']}"
    return reply.get("note", "Answered by the built-in explainer.")


def context_for(a: dict, rec: dict, symbol: str, quote: dict, data_note: str) -> dict:
    """Compact JSON-able snapshot handed to the model as ground truth."""
    return {
        "symbol": symbol,
        "price": round(float(quote.get("price", float("nan"))), 2),
        "change_24h_pct": round(float(quote.get("change_24h", float("nan"))), 3),
        "fetched_at": quote.get("fetched_at"),
        "data_note": data_note,
        "dev_email": DEV_EMAIL,
        "analysis": {
            "turbulence_score_0_100": round(a["score"], 1),
            "state_confidence_pct": round(a["confidence"], 1),
            "state": a["state"],
            "forecast_vol_next_day_pct": round(a["sigma_next"], 3),
            "realised_vol_30d_pct": round(a["realised_30d"], 3),
            "vol_percentile_in_window": round(a.get("vol_pctile_window", 0), 1),
            "var95_pct": round(a["var95"], 3),
            "var99_pct": round(a["var99"], 3),
            "var99_normal_pct": round(a["var99_normal"], 3),
            "window": a["window"],
            "observations": a["n_obs"],
        },
        "recommendation": {
            "stance": rec["stance"],
            "composite_0_100": round(rec["composite"], 1),
            "risk_budget_pct": rec["risk_budget"],
            "drivers": {k: round(v, 1) for k, v in rec["drivers"].items()},
        },
    }
