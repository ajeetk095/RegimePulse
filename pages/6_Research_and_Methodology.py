"""Research, methodology, project brief and original coursework resources."""
from __future__ import annotations

import pathlib
import sys

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402
from core.theme import masthead, page_setup  # noqa: E402
from core.ui import assistant  # noqa: E402

page_setup("Research & Methodology", "🔬")
masthead(
    "Research & Methodology",
    "The project goal, modelling choices, original coursework, and the practical limits behind BTC Risk Lab.",
    badge="● Research notes",
    badge_kind="live",
)

st.markdown("##### Project goal")
st.markdown(
    "Build an interactive, reproducible risk-analysis dashboard that applies a fitted **GARCH(1,1) "
    "with Student-t innovations** and a **two-state Markov-switching model** to daily market returns. "
    "The app communicates changing volatility, regime uncertainty, Value-at-Risk, and scenario risk "
    "in plain language. It is designed to measure risk—not predict price direction or provide investment advice."
)

st.markdown("##### Project brief · what the research investigates")
challenge_tabs = st.tabs(
    ["01 · Equilibrium", "02 · Regimes", "03 · Predictors", "04 · Features"]
)
with challenge_tabs[0]:
    st.markdown(
        "**Non-stationarity and long-run relationships.** Use ADF/KPSS tests to assess integration, "
        "Engle–Granger cointegration where appropriate, and ECM/VAR analysis to study adjustment and dynamics."
    )
with challenge_tabs[1]:
    st.markdown(
        "**Changing market conditions.** Fit a two-state Markov-switching model to percent returns; "
        "the filtered state probability is causal and the higher-variance state is labelled turbulent."
    )
with challenge_tabs[2]:
    st.markdown(
        "**Multicollinearity.** Examine lagged predictors using VIF, then compare PCA and ridge-based "
        "approaches rather than assuming correlated inputs add stable predictive information."
    )
with challenge_tabs[3]:
    st.markdown(
        "**Feature extraction.** Explore ARMA mean, GARCH conditional variance, squared returns, "
        "and a Kalman-smoothed level. Smoothed features use future observations and are not causal predictors."
    )

st.markdown("##### How the dashboard models risk")
with st.expander("GARCH(1,1)-t · volatility clustering", expanded=True):
    st.markdown(
        r"""Returns are expressed in percent. Conditional variance evolves as

$$r_t = \mu + \sigma_t z_t, \qquad z_t \sim t_\nu\;\text{(unit variance)}$$

$$\sigma_t^2 = \omega + \alpha(r_{t-1}-\mu)^2 + \beta\sigma_{t-1}^2.$$

A Student-t distribution allows heavier tails than a Gaussian model. Forecasts are conditional risk estimates, not price targets."""
    )
with st.expander("Two-state Markov switching · calm and turbulent probabilities"):
    st.markdown(
        "A Hamilton filter estimates the probability of each variance state using information available "
        "up to that observation. The state with the larger fitted variance is called turbulent. State labels "
        "are probabilistic, not a claim that markets have only two stable regimes."
    )
with st.expander("VaR and risk posture · translating estimates into context"):
    st.markdown(
        "The app reports one-day 95% and 99% VaR using the fitted Student-t tails, alongside a normal "
        "benchmark. VaR is a loss threshold, not a worst-case loss. The posture combines regime risk, "
        "a volatility percentile, and trend risk with fixed design weights; these thresholds are heuristics, "
        "not calibrated investment recommendations."
    )

st.markdown("##### Original work & project files")
asset_files = [
    (
        "Original project report",
        "Project Report 2.pdf",
        "The submitted project report, included in the repository assets.",
    ),
    (
        "Coursework brief / supporting report",
        "MScFE_610_Financial_Econometrics Set D GWP2.pdf",
        "The Financial Econometrics Group Work Project 2 source document.",
    ),
    (
        "Submitted Jupyter notebook",
        "MScFE_610_Financial_Econometrics_GWP2_Code_(8665).ipynb",
        "Original notebook with saved outputs. It is preserved as submitted and is not imported by the app.",
    ),
]
cols = st.columns(3, gap="medium")
for col, (title, filename, description) in zip(cols, asset_files, strict=True):
    with col:
        st.markdown(f"**{title}**")
        st.caption(description)
        asset_path = config.ASSETS_DIR / filename
        if asset_path.is_file():
            st.download_button(
                f"⬇️ Download {title.lower()}",
                data=asset_path.read_bytes(),
                file_name=filename,
                mime=(
                    "application/pdf"
                    if asset_path.suffix.lower() == ".pdf"
                    else "application/x-ipynb+json"
                ),
                key=f"download_{asset_path.stem}",
                width="stretch",
            )
        else:
            st.warning(f"Resource not found: `{filename}`")

st.markdown("##### Reproducibility & interpretation")
st.markdown(
    "The app's live dashboard uses the versioned fitted model and reports whether market data is live, "
    "cached, bundled, or synthetic. Coursework analyses and the notebook-to-app differences are documented "
    "in the project research notes. The submitted notebook is a historical record; the app's implementation "
    "has revised modelling choices where appropriate."
)
st.link_button(
    "Read the research notes",
    "https://github.com/ajeetk095/RegimePulse/blob/main/docs/RESEARCH.md",
)
st.link_button(
    "Read model specification & limitations",
    "https://github.com/ajeetk095/RegimePulse/blob/main/docs/MODEL.md",
)

st.warning(
    "**Important limitations:** model parameters were fitted on one asset and historical sample; "
    "GARCH persistence is at the optimiser boundary; expected Markov-state durations are short; "
    "and applying the fitted model to other assets is not validated. Results are educational research, "
    "not financial advice.",
    icon="⚠️",
)

st.divider()
assistant(
    "about",
    {"project": config.APP_NAME, "course": config.COURSE},
    title="Explore the methodology",
)
