"""Visual system: one stylesheet, one palette, one set of components."""
from __future__ import annotations

import logging

import streamlit as st

from .config import APP_NAME, COURSE, DEV_EMAIL, DEV_GITHUB, DEV_LINKEDIN, VERSION

INK = "#0f172a"
MUTED = "#5b6577"
LINE = "#e5e9f0"
INDIGO = "#4f46e5"
CYAN = "#0891b2"
GREEN = "#0f9d58"
AMBER = "#c2740a"
RED = "#dc2626"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }}
.stApp {{ background: #ffffff; }}
.block-container {{ padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1240px; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}

h1 {{ font-size: 1.9rem !important; font-weight: 800 !important; letter-spacing: -.02em; color: {INK}; }}
h2 {{ font-size: 1.28rem !important; font-weight: 700 !important; letter-spacing: -.01em; color: {INK}; margin-top: 1.1rem !important; }}
h3 {{ font-size: 1.05rem !important; font-weight: 700 !important; color: {INK}; }}
p, li, span, label {{ color: {INK}; }}
hr {{ border-color: {LINE}; }}

/* ---------- masthead ---------- */
.masthead {{ display:flex; align-items:flex-start; justify-content:space-between; gap:1rem;
  padding-bottom:.85rem; border-bottom:1px solid {LINE}; margin-bottom:1.25rem; }}
.masthead .eyebrow {{ font-size:.72rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; color:{INDIGO}; }}
.masthead h1 {{ margin:.15rem 0 .3rem 0 !important; }}
.masthead p {{ margin:0; color:{MUTED}; font-size:.92rem; max-width:70ch; }}
.pill {{ display:inline-flex; align-items:center; gap:.4rem; padding:.32rem .7rem; border-radius:999px;
  font-size:.75rem; font-weight:600; white-space:nowrap; border:1px solid; }}
.pill-live {{ color:#06613a; background:#e9f8f0; border-color:#b7e6cd; }}
.pill-stale {{ color:#8a5a05; background:#fdf4e3; border-color:#f0dcb0; }}
.pill-off {{ color:#7a1f1f; background:#fdeaea; border-color:#f3c6c6; }}

/* ---------- cards ---------- */
.card {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:1.1rem 1.25rem; height:100%;
  box-shadow:0 1px 2px rgba(15,23,42,.04); }}
.card-tint {{ background:linear-gradient(180deg,#fbfcfe,#f7f9fc); }}
.card h3 {{ margin:0 0 .45rem 0 !important; }}
.card p {{ margin:0; color:{MUTED}; font-size:.9rem; line-height:1.55; }}
.kicker {{ font-size:.7rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:{MUTED}; }}

/* ---------- metrics ---------- */
div[data-testid="stMetric"] {{ background:#fff; border:1px solid {LINE}; border-radius:14px;
  padding:.85rem 1rem; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
div[data-testid="stMetricLabel"] p {{ font-size:.78rem !important; font-weight:600; color:{MUTED} !important;
  text-transform:uppercase; letter-spacing:.04em; }}
div[data-testid="stMetricValue"] {{ font-size:1.45rem; font-weight:700; color:{INK}; }}

/* ---------- posture banner ---------- */
.posture {{ border-radius:16px; padding:1.25rem 1.45rem; margin:.4rem 0 1rem 0; border:1px solid; }}
.posture .label {{ font-size:.72rem; font-weight:700; letter-spacing:.11em; text-transform:uppercase; opacity:.8; }}
.posture .value {{ font-size:1.75rem; font-weight:800; letter-spacing:-.02em; margin:.1rem 0 .35rem 0; }}
.posture .text {{ font-size:.94rem; line-height:1.55; margin:0; }}
.posture div, .posture p, .posture b {{ color:inherit; }}

/* ---------- tabs, buttons ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap:.35rem; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height:2.4rem; padding:0 .85rem; font-weight:600; font-size:.9rem; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius:10px; font-weight:600; border:1px solid {LINE}; background:#fff; color:{INK}; }}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
  border-color:{INDIGO}; color:{INDIGO}; }}
.stButton button p, .stDownloadButton button p, .stFormSubmitButton button p {{ color:inherit; }}
button[data-testid^="stBaseButton-primary"] {{ background:{INDIGO} !important; color:#fff !important; border-color:{INDIGO} !important; }}
button[data-testid^="stBaseButton-primary"] p {{ color:#fff !important; }}
div[data-testid="stLinkButton"] a {{ border-radius:10px; font-weight:600; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background:#f8fafc; border-right:1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top:1.4rem; }}
.side-note {{ font-size:.78rem; color:{MUTED}; line-height:1.5; }}

/* ---------- chat ---------- */
div[data-testid="stChatMessage"] {{ background:#f8fafc; border:1px solid {LINE}; border-radius:12px; padding:.75rem .9rem; }}
.chat-head {{ display:flex; align-items:center; gap:.5rem; font-size:.8rem; color:{MUTED}; font-weight:600; }}

/* ---------- misc ---------- */
.small {{ font-size:.82rem; color:{MUTED}; line-height:1.55; }}
.tag {{ display:inline-block; padding:.16rem .5rem; border-radius:6px; background:#eef2ff; color:#3730a3;
  font-size:.72rem; font-weight:600; margin-right:.35rem; }}
.stAlert {{ border-radius:12px; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:12px; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_setup(title: str, icon: str = "📊") -> None:
    st.set_page_config(page_title=f"{title} · {APP_NAME}", page_icon=icon, layout="wide",
                       initial_sidebar_state="auto")     # collapsed on phones
    inject()
    sidebar()


def sidebar() -> None:
    from .config import DEV_NAME

    with st.sidebar:
        st.markdown(
            f"<div class='kicker'>Financial econometrics</div>"
            f"<div style='font-size:1.12rem;font-weight:800;color:{INK};margin:.15rem 0 .1rem 0'>{APP_NAME}</div>"
            f"<div class='side-note'>v{VERSION} · Group 8665</div>",
            unsafe_allow_html=True)
        st.divider()
        st.markdown(f"<div class='side-note'><b>Author</b><br>{DEV_NAME}</div>", unsafe_allow_html=True)
        st.markdown(f"[Email](mailto:{DEV_EMAIL}) · [LinkedIn]({DEV_LINKEDIN}) · [GitHub]({DEV_GITHUB})")
        st.divider()
        st.markdown(
            "<div class='side-note'><b>Scope.</b> This tool forecasts <i>risk</i>, not price "
            "direction. It is an academic project, not investment advice.</div>",
            unsafe_allow_html=True)
        st.caption(COURSE)


def report_failure(what: str, exc: Exception) -> None:
    """Log the traceback on the server; show visitors only what failed and the error type."""
    logging.getLogger("btc_risk_lab").error("%s", what, exc_info=exc)
    st.error(f"{what} ({type(exc).__name__}). Details are in the server log.")


def masthead(title: str, subtitle: str, badge: str = "", badge_kind: str = "live") -> None:
    if badge:
        pill = f"<span class='pill pill-{badge_kind}'>{badge}</span>"
    else:
        pill = ""
    st.markdown(
        f"<div class='masthead'><div><div class='eyebrow'>{COURSE}</div>"
        f"<h1>{title}</h1><p>{subtitle}</p></div><div>{pill}</div></div>",
        unsafe_allow_html=True)


def card(title: str, body: str, tint: bool = False) -> None:
    cls = "card card-tint" if tint else "card"
    st.markdown(f"<div class='{cls}'><h3>{title}</h3><p>{body}</p></div>", unsafe_allow_html=True)


def posture_banner(stance: str, headline: str, budget: int, composite: float) -> None:
    tone = {"Defensive": ("#fef2f2", "#fecaca", "#991b1b"),
            "Cautious": ("#fffbeb", "#fde68a", "#92400e"),
            "Balanced": ("#eff6ff", "#bfdbfe", "#1e40af"),
            "Constructive": ("#ecfdf5", "#a7f3d0", "#065f46")}[stance]
    st.markdown(
        f"<div class='posture' style='background:{tone[0]};border-color:{tone[1]};color:{tone[2]}'>"
        f"<div class='label'>Current risk posture · composite {composite:.0f}/100</div>"
        f"<div class='value'>{stance}</div>"
        f"<p class='text'>{headline} Risk budget guidance: <b>{budget}%</b> of a normal position size. "
        f"This is a risk-sizing statement, not a trade recommendation.</p></div>",
        unsafe_allow_html=True)


def source_pill(source: str) -> tuple[str, str]:
    """Map a data-layer source string to (human label, CSS pill kind)."""
    return {
        "live": ("Live data", "live"),
        "cache": ("Cached data", "stale"),
        "bundled": ("Bundled dataset", "stale"),
        "synthetic": ("Synthetic demo", "off"),
    }.get(source, ("Unknown source", "off"))


def plotly(fig, key: str | None = None) -> None:
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def base_layout(fig, height: int = 380, legend: bool = True) -> None:
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=8, r=8, t=34, b=8),
        font=dict(family="Inter, sans-serif", size=12, color=INK),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        showlegend=legend,
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter"),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, ticks="outside", tickcolor=LINE)
    fig.update_yaxes(gridcolor="#f1f5f9", zeroline=False, linecolor=LINE)
