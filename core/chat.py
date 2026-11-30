"""Per-page AI assistant.

Primary path: any OpenAI-compatible chat endpoint — OpenRouter or NVIDIA NIM,
both selected at runtime from `st.secrets`. Fallback path: a local, deterministic
explainer that answers the most common questions from the page's own metrics, so
the assistant is never dead when a key is missing.
"""
from __future__ import annotations

import json
import logging
import re

import requests

from .config import chat_settings

TIMEOUT = 45
MAX_QUESTION_CHARS = 1000
log = logging.getLogger(__name__)

# shown to the visitor; the provider's own wording only goes to the server log
HTTP_HINTS = {
    401: "the API key was rejected",
    402: "the account or key is out of credits",
    403: "the request was refused",
    404: "the model is not available",
    429: "rate limit reached, try again later",
}


class ProviderError(RuntimeError):
    """A failure whose message is safe to show on the page."""


SYSTEM_PROMPT = """You are the in-app analyst of BTC Risk Lab, a financial-econometrics
dashboard built by Ajeet Kumar for the MScFE 610 Group Work Project 2 (Group 8665).

How you talk
- Warm, human, concise. Two to six short sentences or a tight bullet list.
- Plain language first, then the technical term in brackets.
- Never lecture. Answer the question that was asked, then one useful follow-up insight.

What you know
- The page context JSON you receive contains the live numbers currently on screen.
  Treat those numbers as authoritative. Quote them; never invent a number that is
  not in the context, and never guess what the live price is.
- The model is a GARCH(1,1) with Student-t innovations for volatility plus a
  two-state Hamilton Markov-switching model for the volatility regime. It forecasts
  RISK, not price direction.

Hard limits
- No investment advice, no buy/sell/hold calls, no price targets, no promises of
  returns. If asked, say plainly that the tool measures risk only, and redirect to
  the risk posture panel.
- If you do not know something (e.g. a value not in the context), say so and point
  to the page or panel where it lives.
- Keep any explanation of a technical term accurate: VaR is a threshold exceeded
  (1 - confidence) of the time, not a maximum loss; regime probability is not a
  forecast of price.
"""

# order matters: the first topic with a matching keyword wins
LOCAL_TOPICS = [
    (("contact", "email", "reach", "author", "developer", "message"), "contact"),
    (("percent",), "percent"),
    (("filtered", "smoothed"), "filtering"),
    (("simulat", "monte", "scenario", "stress", "horizon var", "fan chart"), "simulation"),
    (("volatil", "sigma", "garch", "forecast vol"), "volatility"),
    ((r"var\b", "value at risk", "drawdown", "loss", "expected shortfall"), "var"),
    (("regime", "markov", "turbulen", r"state\b", "probabilit"), "regime"),
    (("recommend", "posture", "stance", "signal", "should i", "what do i do"), "stance"),
    (("data", "source", "yahoo", r"live\b", "refresh", "stale", r"apis?\b", "provider"), "data"),
    (("model", "parameter", "alpha", "beta", r"nu\b", "persistence", r"fit"), "model"),
]
_NEEDS_ANALYSIS = {"volatility", "var", "regime", "stance"}


def _fmt(v, digits=2, suffix=""):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if x != x else f"{x:,.{digits}f}{suffix}"


def _pick(d: dict, *keys):
    """First present key: accepts both model.analyse() output and ui.context_for()."""
    return next((d[k] for k in keys if d.get(k) is not None), None)


def local_answer(question: str, ctx: dict) -> str:
    """Deterministic fallback: keyword routing over the page's own metrics."""
    q = (question or "").lower()
    a = ctx.get("analysis") or {}
    rec = ctx.get("recommendation") or {}
    topic = next((t for keys, t in LOCAL_TOPICS if any(re.search(r"\b" + k, q) for k in keys)), "overview")

    sigma = _fmt(_pick(a, "sigma_next", "forecast_vol_next_day_pct"), 2, "%")
    score = _fmt(_pick(a, "score", "turbulence_score_0_100"), 0)
    var99 = _fmt(_pick(a, "var99", "var99_pct"), 2, "%")

    if topic in _NEEDS_ANALYSIS and not a:
        return ("This page does not carry live model readings, so I can't quote a number here. Open the "
                "Dashboard or the Simulator and ask again for volatility, VaR, regime or posture figures.")
    if topic == "volatility":
        return (f"Right now the model expects about {sigma} of daily movement (one standard deviation) for "
                f"{ctx.get('symbol', 'the asset')}. That is higher than "
                f"{_fmt(_pick(a, 'vol_pctile_window', 'vol_percentile_in_window'), 0, '%')} of the days in the "
                f"window you loaded, versus {_fmt(_pick(a, 'realised_30d', 'realised_vol_30d_pct'), 2, '%')} "
                "actually realised over the last 30 days. Volatility is the model's risk dial — it says how "
                "wide tomorrow could be, not which way it goes.")
    if topic == "var":
        return (f"On a one-day horizon the 95% Value-at-Risk is {_fmt(_pick(a, 'var95', 'var95_pct'), 2, '%')} "
                f"and the 99% is {var99}. Read that as: in roughly 1 day out of 100 the loss should exceed "
                f"{var99}. A normal-distribution model would have said "
                f"{_fmt(_pick(a, 'var99_normal', 'var99_normal_pct'), 2, '%')} instead — the gap is the fat tail.")
    if topic == "regime":
        return (f"The turbulence score is {score} out of 100, with "
                f"{_fmt(_pick(a, 'confidence', 'state_confidence_pct'), 0, '%')} confidence in the current state. "
                "That is the filtered probability of sitting in the model's high-variance state. A mid-range "
                "score means the two states are fighting — trust the volatility forecast more than the label.")
    if topic == "stance":
        return (f"The current posture is {rec.get('stance', 'n/a')} with a risk budget of "
                f"{_pick(rec, 'risk_budget', 'risk_budget_pct') or 'n/a'}%, built from regime probability, the "
                "volatility percentile and trend. It is a risk-sizing statement, not a trade recommendation — "
                "this app never calls direction.")
    if topic == "data":
        return (f"Data source: {ctx.get('data_note', 'see the Market data page.')} "
                f"Last successful update {ctx.get('fetched_at', 'n/a')}.")
    if topic == "model":
        return ("The fitted model is GARCH(1,1) with Student-t innovations (fat tails) plus a two-state "
                "Markov-switching model on daily percent returns. Parameters were estimated once and are then "
                "filtered on live data, which is why the page updates instantly without refitting.")
    if topic == "simulation":
        return ("The Simulator page uses the stored parameters, or re-estimates them on the window you pick, "
                "then Monte-Carlo simulates thousands of paths so you can see a fan of outcomes and a horizon VaR.")
    if topic == "percent":
        return ("GARCH is fitted on percent returns because decimal returns are so small that the optimiser "
                "scales badly and can converge to the wrong parameters (arch warns with DataScaleWarning).")
    if topic == "filtering":
        return ("Filtered probabilities use only data up to each day, so they are usable live. Smoothed "
                "probabilities use the whole sample, including the future, so they are for hindsight analysis.")
    if topic == "contact":
        return (f"You can reach the developer through the Contact page, or by email at "
                f"{ctx.get('dev_email', 'the address on that page')}. Include the page, market and what you saw.")
    if not a:
        return ("I am the built-in explainer. Ask me about volatility, VaR, the regime model, the data "
                "sources, how the simulation works, or how to contact the developer.")
    return (f"{ctx.get('symbol', 'The asset')} is at {_fmt(ctx.get('price'), 2)} with a turbulence score of "
            f"{score}/100 and forecast volatility of {sigma} per day. The current posture is "
            f"{rec.get('stance', 'n/a')}. Ask me about volatility, VaR, the regime model, the data sources, "
            "or how the simulation works.")


def ask(messages: list[dict], page_context: dict | None = None, limited: str | None = None) -> dict:
    """Send a conversation to the configured provider. Returns {answer, provider, model, online}.

    Pass `limited` (a short explanation) to skip the hosted model, for example when a rate
    limit has been reached; the built-in explainer then answers and shows that note.
    """
    cfg = chat_settings()
    ctx = page_context or {}
    question = messages[-1]["content"] if messages else ""

    if not cfg.get("enabled"):
        return {"answer": local_answer(question, ctx), "provider": "Built-in explainer",
                "model": "offline rules", "online": False,
                "note": "No AI key configured — answering from the built-in explainer."}

    if limited:
        return {"answer": local_answer(question, ctx), "provider": "Built-in explainer",
                "model": "offline rules", "online": False, "note": limited}

    payload = {
        "model": cfg["model"],
        "temperature": 0.4,
        "max_tokens": 1500,          # reasoning models spend part of this before answering
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": "Page context (authoritative, JSON):\n"
                                          + json.dumps(ctx, default=str)[:6000]},
            *[{"role": m["role"], "content": m["content"]} for m in messages[-10:]],
        ],
    }
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    if cfg["provider"] == "OpenRouter":
        headers |= {"HTTP-Referer": "https://github.com/ajeetk095", "X-Title": "BTC Risk Lab"}

    try:
        r = requests.post(cfg["url"], headers=headers, json=payload, timeout=TIMEOUT)
        if r.status_code >= 400:
            log.warning("AI provider %s, model %s, HTTP %s: %s", cfg["provider"], cfg["model"], r.status_code,
                        r.text.replace(cfg["key"], "***")[:300])
            hint = HTTP_HINTS.get(r.status_code, "the provider returned an error")
            raise ProviderError(f"HTTP {r.status_code}: {hint}")
        j = r.json()
        text = ((j.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        if not text:
            raise ProviderError("the model sent an empty reply")
        # a router such as openrouter/free reports which model actually answered
        return {"answer": text, "provider": cfg["provider"], "model": j.get("model") or cfg["model"],
                "online": True}
    except Exception as exc:
        reason = str(exc) if isinstance(exc, ProviderError) else type(exc).__name__
        log.warning("AI provider %s failed: %s", cfg["provider"], reason)
        return {"answer": local_answer(question, ctx), "provider": "Built-in explainer",
                "model": "offline rules", "online": False,
                "note": f"{cfg['provider']} unavailable ({reason}) — answered locally."}


SUGGESTIONS = {
    "dashboard": ["Explain the turbulence score like I'm not an economist",
                  "What does today's VaR actually mean?",
                  "Why is volatility forecast higher than realised?",
                  "How should I read the risk posture?"],
    "simulator": ["What does this fan chart show?",
                  "Why did persistence change when I moved the window?",
                  "Explain the horizon VaR number"],
    "market": ["Which data providers are live right now?",
               "What happens if Yahoo is down?"],
    "lab": ["Why must returns be in percent, not decimals?",
            "What is the difference between filtered and smoothed probabilities?"],
    "contact": ["What information should I include in my message?"],
    "about": ["What are the model's main limitations?", "Explain the two model components simply"],
}
