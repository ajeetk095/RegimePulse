"""About page: the maths, the fitted numbers, and the honest limitations."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, model  # noqa: E402
from core.theme import masthead, page_setup  # noqa: E402
from core.ui import assistant  # noqa: E402

page_setup("About", "📘")

masthead("About this project",
         "What the model is, what it was fitted on, and — more importantly — what it cannot do.",
         badge="● methodology", badge_kind="live")

bundle, src = model.load_bundle()
g, m = bundle["garch"], bundle["markov"]

st.markdown("##### The two components")
st.markdown(
    f"""
**1 · GARCH(1,1) with Student-t innovations.** Conditional variance for daily percent returns:

$$\\sigma^2_t = \\omega + \\alpha (r_{{t-1}} - \\mu)^2 + \\beta \\sigma^2_{{t-1}}$$

Fitted on {bundle['n_obs']:,} observations ({bundle['window'][0]} → {bundle['window'][1]}):
μ = {g['mu']:.4f}, ω = {g['omega']:.4f}, α = {g['alpha']:.4f}, β = {g['beta']:.4f},
ν = {g.get('nu') or float('nan'):.2f}. Persistence α+β = {g['alpha'] + g['beta']:.4f}.

**2 · Two-state Hamilton Markov switching.** Switching variance across a calm and a turbulent
state, filtered with the Hamilton recursion so the probability is causal (it uses only
information available at time t):

$$P(S_t = k \\mid r_1, \\ldots, r_t)$$

Calm state σ = {float(np.sqrt(m['sigma2'][1 - int(m['turbulent'])])):.2f}%/day,
turbulent state σ = {float(np.sqrt(m['sigma2'][int(m['turbulent'])])):.2f}%/day.
Expected durations {m['expected_duration'][1 - int(m['turbulent'])]:.1f} and
{m['expected_duration'][int(m['turbulent'])]:.1f} days — short, so treat the label as a mixture
indicator rather than a structural break.
    """
)
st.caption(f"Parameter source: {src}")

st.write("")
st.markdown("##### How the posture is computed")
st.markdown(
    """
<div class="card card-tint"><p>
composite = 0.45 × regime probability + 0.35 × volatility percentile + 0.20 × trend risk<br>
≥ 72 → <b>Defensive</b> (25% risk budget) · ≥ 58 → <b>Cautious</b> (45%) ·
≥ 42 → <b>Balanced</b> (65%) · otherwise <b>Constructive</b> (85%)<br>
Trend risk = 50 − 2.5 × 20-day momentum − 1.5 × drawdown from the 60-day high, clipped to 0–100.
</p></div>
    """,
    unsafe_allow_html=True)

st.write("")
st.markdown("##### Honest limitations")
st.markdown(
    """
- **Risk only.** Nothing here forecasts price direction. The median simulated path is near-flat
  because the estimated drift is small and not significant at the 5% level.
- **One asset, one sample.** Parameters were estimated on daily BTC-USD from 2020-01 to 2025-02.
  Applying them to other markets is a transfer assumption, not a validated result.
- **Persistence at the boundary.** α + β = 1.000 means the variance process is close to
  non-stationary; long-horizon forecasts should be read as indicative only.
- **Free data.** Yahoo Finance can be delayed, revised or briefly unavailable. Every page states
  which source it actually used, and never labels cached data as live.
- **Regime labels are short-lived.** With expected durations of a few days, the two states
  behave more like a fat-tail mixture than structural regimes.
    """
)

st.write("")
st.markdown("##### Team")
for member in config.TEAM:
    st.markdown(f"- {member}")
st.caption(config.COURSE)

st.divider()
assistant("about", {"model_source": src, "description": model.describe(bundle),
                    "dev_email": config.DEV_EMAIL}, title="Ask about the model")
