"""Live recommendation engine.

Deterministic, auditable rules on top of the model output — no black box, no
price-direction forecast. The output is a *risk posture*, not a trade.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

STANCES = ("Constructive", "Balanced", "Cautious", "Defensive")


def _clip(x, lo=0.0, hi=100.0):
    return float(min(hi, max(lo, x)))


def market_context(prices: pd.Series, a: dict) -> dict:
    """Momentum / drawdown / realised-vol context from the loaded price window."""
    p = pd.Series(prices).astype(float).dropna()
    last = float(p.iloc[-1])
    mom20 = float(100.0 * (last / p.iloc[-21] - 1.0)) if len(p) > 21 else float("nan")
    mom60 = float(100.0 * (last / p.iloc[-61] - 1.0)) if len(p) > 61 else float("nan")
    high60 = float(p.tail(60).max())
    drawdown = float(100.0 * (last / high60 - 1.0)) if high60 > 0 else 0.0
    return {
        "last_price": last,
        "mom20": mom20,
        "mom60": mom60,
        "drawdown60": drawdown,
        "realised_10d": float(a["returns"].tail(10).std()),
        "stress": bool(drawdown < -12 and a["score"] > 55),
    }


def recommend(a: dict, ctx: dict, live: bool = True) -> dict:
    """Blend regime probability, volatility percentile and trend into a posture."""
    regime = _clip(a["score"])
    volp = _clip(a["vol_pctile_window"] if a.get("vol_pctile_window") is not None else a["vol_pctile"])
    # trend stress: negative momentum and a drawdown both add risk weight
    trend_risk = 50.0
    if np.isfinite(ctx.get("mom20", np.nan)):
        trend_risk = _clip(50.0 - 2.5 * ctx["mom20"] - 1.5 * ctx["drawdown60"])

    composite = _clip(0.45 * regime + 0.35 * volp + 0.20 * trend_risk)

    if composite >= 72:
        stance, risk_budget = "Defensive", 25
    elif composite >= 58:
        stance, risk_budget = "Cautious", 45
    elif composite >= 42:
        stance, risk_budget = "Balanced", 65
    else:
        stance, risk_budget = "Constructive", 85

    expected_shortfall = a["var99"] * 1.35           # t(3) tail is fat: 99% VaR -> ES ballpark
    reasons = [
        dict(label="Regime probability",
             value=f"{regime:.0f}/100",
             note=("elevated chance the market sits in the high-variance state"
                   if regime >= 55 else "most weight on the calm, low-variance state")),
        dict(label="Forecast volatility",
             value=f"{a['sigma_next']:.2f}%/day",
             note=f"higher than {volp:.0f}% of the days in the window you loaded"),
        dict(label="Trend / drawdown",
             value=f"{ctx.get('mom20', float('nan')):+.1f}% 20d",
             note=f"{ctx.get('drawdown60', 0.0):+.1f}% from the 60-day high"),
        dict(label="1-day 99% VaR",
             value=f"{a['var99']:.2f}%",
             note=f"normal-model equivalent would be {a['var99_normal']:.2f}%"),
    ]
    headline = {
        "Defensive": "Risk is elevated — the model is in its high-variance state with a high volatility forecast.",
        "Cautious": "Risk is above normal — volatility is picking up even if price is holding.",
        "Balanced": "Mixed picture — regime and volatility disagree, so sizing matters more than direction.",
        "Constructive": "Conditions are calm by this model's standards, with low forecast volatility.",
    }[stance]

    return {
        "stance": stance,
        "composite": composite,
        "risk_budget": risk_budget,
        "headline": headline,
        "reasons": reasons,
        "var95": a["var95"],
        "var99": a["var99"],
        "expected_shortfall": expected_shortfall,
        "stress": bool(ctx.get("stress")),
        "as_of": dt.datetime.now().strftime("%d %b %Y, %H:%M:%S"),
        "live": bool(live),
        "drivers": {"regime": regime, "vol_pctile": volp, "trend_risk": trend_risk},
    }


def to_frame(rec: dict) -> pd.DataFrame:
    return pd.DataFrame(rec["reasons"])[["label", "value", "note"]]
