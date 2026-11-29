"""Data layer: Yahoo Finance first, then optional paid/free API providers.

Design contract
---------------
* Nothing here ever raises to the UI. Every function returns a payload that
  states its own `source` ("live" / "cache" / "bundled" / "synthetic") and a
  human-readable `note`, so a page can never silently present stale data as live.
* Keys are read from `st.secrets` / environment only. A missing key is a normal,
  reportable state — not an error.
* Every network call is cached (short TTL for quotes, longer for history).
"""
from __future__ import annotations

import datetime as dt
import logging
import pathlib
import re
import zlib

import numpy as np
import pandas as pd
import requests
import streamlit as st

from .config import DATA_DIR, PROVIDER_KEYS, secret

CACHE_DIR = DATA_DIR / "cache"
UA = {"User-Agent": "Mozilla/5.0 (compatible; BTC-Risk-Lab/3.0; educational)"}
TIMEOUT = 12
log = logging.getLogger(__name__)
BUNDLED = {"BTC-USD": "BTC_USD.csv", "ETH-USD": "ETH_USD.csv", "GOOG": "GOOG.csv", "GOOGL": "GOOGL.csv"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _now() -> str:
    return dt.datetime.now().strftime("%d %b %Y, %H:%M:%S")


def _ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a yfinance frame: flat columns, tz-naive index, float OHLCV."""
    if df is None or len(df) == 0:
        raise ValueError("empty frame")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Close" not in keep:
        raise ValueError("no Close column")
    out = df[keep].astype(float).dropna(subset=["Close"])
    if out.empty:
        raise ValueError("no usable Close values")
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.rename("Date")
    return out[~out.index.duplicated(keep="last")].sort_index()


def _cache_path(symbol: str) -> pathlib.Path:
    return CACHE_DIR / f"{symbol.replace('=', '_').replace('/', '_')}.csv"


def _read_cache(symbol: str) -> pd.DataFrame | None:
    p = _cache_path(symbol)
    if p.exists():
        try:
            return _ohlcv(pd.read_csv(p, index_col=0, parse_dates=True))
        except Exception:
            return None
    return None


def _write_cache(symbol: str, df: pd.DataFrame) -> None:
    """Merge into the cache, so a short quote request never overwrites long history."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        old = _read_cache(symbol)
        if old is not None:
            df = pd.concat([old, df])
            df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_csv(_cache_path(symbol))
    except Exception:
        pass


def _trim(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Cut a fallback frame to the requested period, counted back from its last bar."""
    m = re.fullmatch(r"(\d+)(mo|y)", period or "")
    if not m:
        return df
    n, unit = int(m.group(1)), m.group(2)
    offset = pd.DateOffset(months=n) if unit == "mo" else pd.DateOffset(years=n)
    return df[df.index > df.index[-1] - offset]


def _bundled(symbol: str) -> pd.DataFrame | None:
    name = BUNDLED.get(symbol)
    if not name:
        return None
    p = DATA_DIR / name
    if not p.exists():
        return None
    try:
        return _ohlcv(pd.read_csv(p, index_col=0, parse_dates=True))
    except Exception:
        return None


def _synthetic(symbol: str, n: int = 900) -> pd.DataFrame:
    """Deterministic regime-switching path. Clearly labelled — never used silently."""
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))  # stable across restarts
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    vol = np.where(rng.random(n) < 0.15, 0.045, 0.018)
    ret = rng.normal(0.0006, vol)
    close = 100.0 * np.cumprod(1 + ret)
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.002, n)),
        "High": close * (1 + np.abs(rng.normal(0, 0.008, n))),
        "Low": close * (1 - np.abs(rng.normal(0, 0.008, n))),
        "Close": close,
        "Volume": rng.integers(8e5, 4e6, n).astype(float),
    }, index=idx)


def load_bundled(symbol: str) -> pd.DataFrame | None:
    """The dataset committed to the repository (no network, reproducible), or None."""
    return _bundled(symbol)


# --------------------------------------------------------------------------- #
# history
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def load_history(symbol: str = "BTC-USD", period: str = "3y", interval: str = "1d") -> dict:
    """Daily OHLCV for `symbol`. Never raises: falls back cache -> bundled -> synthetic."""
    min_rows = 15 if period.endswith("mo") else 30       # stocks trade ~21 days a month
    try:
        import yfinance as yf

        raw = yf.download(symbol, period=period, interval=interval, progress=False,
                          auto_adjust=False, threads=False)
        df = _ohlcv(raw)
        if len(df) < min_rows:
            raise ValueError("too few rows")
        _write_cache(symbol, df)
        return {"frame": df, "source": "live", "symbol": symbol, "fetched_at": _now(),
                "note": f"Live daily bars from Yahoo Finance ({df.index[0].date()} → {df.index[-1].date()})."}
    except Exception as exc:
        log.warning("live history for %s unavailable (%s); using a fallback", symbol, type(exc).__name__)
        cached = _read_cache(symbol)
        if cached is not None and len(_trim(cached, period)) >= min_rows:
            cached = _trim(cached, period)
            return {"frame": cached, "source": "cache", "symbol": symbol, "fetched_at": _now(),
                    "note": (f"Yahoo Finance unreachable ({type(exc).__name__}). Showing the last "
                             f"successfully cached bars (ending {cached.index[-1].date()}).")}
        bun = _bundled(symbol)
        if bun is not None and len(_trim(bun, period)) >= min_rows:
            bun = _trim(bun, period)
            return {"frame": bun, "source": "bundled", "symbol": symbol, "fetched_at": _now(),
                    "note": (f"Yahoo Finance unreachable and no cache present. Showing the repository's "
                             f"committed dataset (ending {bun.index[-1].date()}).")}
        syn = _synthetic(symbol)
        return {"frame": syn, "source": "synthetic", "symbol": symbol, "fetched_at": _now(),
                "note": "No live, cached or bundled data available — SYNTHETIC demo path, not a real market."}


def load_quote(symbol: str = "BTC-USD") -> dict:
    """Latest daily close plus the change against the previous bar."""
    h = load_history(symbol, period="3mo")
    close = h["frame"]["Close"].dropna()
    last = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) > 1 else float("nan")
    change = 100.0 * (last / prev - 1.0) if prev else float("nan")
    return {"symbol": symbol, "price": last, "change_24h": change,
            "source": h["source"], "as_of": str(close.index[-1].date()),
            "fetched_at": h["fetched_at"], "note": h["note"]}


# --------------------------------------------------------------------------- #
# optional providers
# --------------------------------------------------------------------------- #
def _get(url: str, params: dict | None = None) -> dict:
    r = requests.get(url, params=params or {}, headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _reason(exc: Exception) -> str:
    """Error text safe to show on screen.

    Keys reach error messages in request URLs and in some providers' own replies (Alpha
    Vantage quotes the key in its rate-limit notice), so strip both.
    """
    text = re.sub(r"(?i)(api_?key|token)=[^&\s]+", r"\1=***", str(exc))
    for name in PROVIDER_KEYS.values():
        value = secret(name)
        if value and len(value) >= 4:
            text = text.replace(value, "***")
    return f"{type(exc).__name__}: {text}"


def fred_series(series_id: str = "DGS10", limit: int = 120) -> dict:
    """FRED (St. Louis Fed) macro series — needs FRED_API_KEY."""
    key = secret("FRED_API_KEY")
    if not key:
        return {"ok": False, "provider": "FRED", "reason": "FRED_API_KEY not configured", "data": None}
    try:
        j = _get("https://api.stlouisfed.org/fred/series/observations",
                 {"series_id": series_id, "api_key": key, "file_type": "json",
                  "sort_order": "desc", "limit": limit})
        rows = [(o["date"], o["value"]) for o in j.get("observations", []) if o["value"] not in (".", "")]
        s = pd.Series({pd.Timestamp(d): float(v) for d, v in rows}).sort_index()
        return {"ok": True, "provider": "FRED", "label": series_id, "data": s,
                "last": float(s.iloc[-1]) if len(s) else None}
    except Exception as exc:
        return {"ok": False, "provider": "FRED", "reason": _reason(exc), "data": None}


def alpha_vantage_daily(symbol: str = "IBM") -> dict:
    """Alpha Vantage daily series — needs ALPHAVANTAGE_API_KEY (25 req/day free)."""
    key = secret("ALPHAVANTAGE_API_KEY")
    if not key:
        return {"ok": False, "provider": "Alpha Vantage", "reason": "ALPHAVANTAGE_API_KEY not configured", "data": None}
    try:
        j = _get("https://www.alphavantage.co/query",
                 {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact", "apikey": key})
        ts = j.get("Time Series (Daily)") or {}
        if not ts:
            raise ValueError(j.get("Note") or j.get("Information") or "no series returned")
        s = pd.Series({pd.Timestamp(d): float(v["4. close"]) for d, v in ts.items()}).sort_index()
        return {"ok": True, "provider": "Alpha Vantage", "label": symbol, "data": s,
                "last": float(s.iloc[-1])}
    except Exception as exc:
        return {"ok": False, "provider": "Alpha Vantage", "reason": _reason(exc), "data": None}


def fmp_quote(symbol: str = "BTCUSD") -> dict:
    """Financial Modeling Prep quote — needs FMP_API_KEY."""
    key = secret("FMP_API_KEY")
    if not key:
        return {"ok": False, "provider": "FMP", "reason": "FMP_API_KEY not configured", "data": None}
    try:
        j = _get("https://financialmodelingprep.com/stable/quote", {"symbol": symbol, "apikey": key})
        row = j[0] if isinstance(j, list) and j else None
        if not row:
            raise ValueError("no quote returned")
        change = row.get("changePercentage", row.get("changesPercentage"))
        return {"ok": True, "provider": "FMP", "label": symbol,
                "data": {"price": row.get("price"), "change_pct": change},
                "last": row.get("price")}
    except Exception as exc:
        return {"ok": False, "provider": "FMP", "reason": _reason(exc), "data": None}


def polygon_daily(symbol: str = "X:BTCUSD", days: int = 60) -> dict:
    """Polygon.io aggregates — needs POLYGON_API_KEY."""
    key = secret("POLYGON_API_KEY")
    if not key:
        return {"ok": False, "provider": "Polygon", "reason": "POLYGON_API_KEY not configured", "data": None}
    try:
        end = dt.date.today()
        start = end - dt.timedelta(days=days * 2)
        j = _get(f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/day/{start}/{end}",
                 {"adjusted": "true", "sort": "asc", "apiKey": key})
        res = j.get("results") or []
        if not res:
            raise ValueError("no aggregates returned")
        s = pd.Series({pd.Timestamp(r["t"], unit="ms").normalize(): float(r["c"]) for r in res}).sort_index()
        return {"ok": True, "provider": "Polygon", "label": symbol, "data": s, "last": float(s.iloc[-1])}
    except Exception as exc:
        return {"ok": False, "provider": "Polygon", "reason": _reason(exc), "data": None}


def eia_brent() -> dict:
    """EIA weekly Europe Brent spot (series RBRTE) — needs EIA_API_KEY."""
    key = secret("EIA_API_KEY")
    if not key:
        return {"ok": False, "provider": "EIA", "reason": "EIA_API_KEY not configured", "data": None}
    try:
        j = _get("https://api.eia.gov/v2/petroleum/pri/spt/data/",
                 {"api_key": key, "frequency": "weekly", "data[0]": "value",
                  "facets[series][]": "RBRTE", "sort[0][column]": "period",
                  "sort[0][direction]": "desc", "length": 60})
        rows = j.get("response", {}).get("data", [])
        if not rows:
            raise ValueError("no EIA rows returned")
        s = pd.Series({pd.Timestamp(r["period"]): float(r["value"]) for r in rows}).sort_index()
        return {"ok": True, "provider": "EIA", "label": "Brent spot", "data": s, "last": float(s.iloc[-1])}
    except Exception as exc:
        return {"ok": False, "provider": "EIA", "reason": _reason(exc), "data": None}


def oilprice_latest() -> dict:
    """OilPriceAPI latest barrel price — needs OILPRICEAPI_API_KEY."""
    key = secret("OILPRICEAPI_API_KEY")
    if not key:
        return {"ok": False, "provider": "OilPriceAPI", "reason": "OILPRICEAPI_API_KEY not configured", "data": None}
    try:
        r = requests.get("https://api.oilpriceapi.com/v1/prices/latest",
                         headers={**UA, "Authorization": f"Token {key}"},
                         params={"by_code": "BRENT_CRUDE_USD"}, timeout=TIMEOUT)
        r.raise_for_status()
        j = r.json()
        price = float(j["data"]["price"])
        return {"ok": True, "provider": "OilPriceAPI", "label": "Brent crude", "data": {"price": price}, "last": price}
    except Exception as exc:
        return {"ok": False, "provider": "OilPriceAPI", "reason": _reason(exc), "data": None}


def provider_status() -> pd.DataFrame:
    """Configuration state of every optional provider — for the Data Sources page."""
    rows = []
    for name, env in PROVIDER_KEYS.items():
        rows.append({"Provider": name, "Secret": env, "Configured": bool(secret(env)),
                     "Role": {
                         "FRED": "Macro context (rates, CPI, liquidity)",
                         "EIA": "Energy prices — cross-asset context",
                         "Alpha Vantage": "Cross-check daily equities / FX",
                         "FMP": "Quotes and fundamentals",
                         "Polygon": "Alternative aggregates",
                         "OilPriceAPI": "Real-time crude benchmarks",
                     }.get(name, "")})
    for name, env, role in [("OpenRouter", "OPENROUTER_API_KEY", "AI assistant (primary)"),
                            ("NVIDIA NIM", "NVIDIA_NIM_API_KEY", "AI assistant (secondary)"),
                            ("Gmail SMTP", "GMAIL_APP_PASSWORD", "Contact form delivery")]:
        rows.append({"Provider": name, "Secret": env, "Configured": bool(secret(env)), "Role": role})
    return pd.DataFrame(rows)


def news_headlines(limit: int = 6) -> dict:
    """Optional free headlines via Yahoo Finance search (no key required)."""
    try:
        j = _get("https://query1.finance.yahoo.com/v1/finance/search",
                 {"q": "bitcoin", "newsCount": limit, "quotesCount": 0})
        items = [{"title": n.get("title", ""), "publisher": n.get("publisher", ""),
                  "link": n.get("link", ""), "time": n.get("providerPublishTime")}
                 for n in (j.get("news") or [])][:limit]
        if not items:
            raise ValueError("no headlines")
        return {"ok": True, "items": items}
    except Exception as exc:
        return {"ok": False, "items": [], "reason": f"{type(exc).__name__}"}
