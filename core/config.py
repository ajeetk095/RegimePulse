"""Single source of truth for branding, paths and configuration.

Secrets are NEVER hardcoded. They are read from `.streamlit/secrets.toml`
(preferred, already git-ignored) or from environment variables.

Expected keys (all optional — the app degrades gracefully without them):

    FRED_API_KEY
    EIA_API_KEY
    ALPHAVANTAGE_API_KEY
    FMP_API_KEY
    POLYGON_API_KEY
    OILPRICEAPI_API_KEY
    OPENROUTER_API_KEY
    NVIDIA_NIM_API_KEY
    GMAIL_ADDRESS
    GMAIL_APP_PASSWORD
    CONTACT_TO
"""
from __future__ import annotations

import os
import pathlib

import streamlit as st

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
ASSETS_DIR = ROOT / "assets"

# --------------------------------------------------------------------------- #
# branding
# --------------------------------------------------------------------------- #
APP_NAME = "BTC Risk Lab"
TAGLINE = "Live volatility and regime intelligence on top of a fitted GARCH-t / Markov-switching model."
COURSE = "MScFE 610 Financial Econometrics · Group Work Project 2 · Group 8665"
VERSION = "3.1.0"

DEV_NAME = "Ajeet Kumar"
DEV_EMAIL = "ajeetk095@gmail.com"
DEV_LINKEDIN = "https://www.linkedin.com/in/ajeetk095"
DEV_GITHUB = "https://github.com/ajeetk095"
DEV_MAILTO = f"mailto:{DEV_EMAIL}"
TEAM = ["Kow Kai Sheng", "Ajeet Kumar", "Faith Nyaboe Momanyi"]

DEFAULT_SYMBOL = "BTC-USD"
SYMBOLS = ["BTC-USD", "ETH-USD", "SOL-USD", "SPY", "QQQ", "GLD", "GC=F", "CL=F"]

# --------------------------------------------------------------------------- #
# secrets
# --------------------------------------------------------------------------- #
PROVIDER_KEYS = {
    "FRED": "FRED_API_KEY",
    "EIA": "EIA_API_KEY",
    "Alpha Vantage": "ALPHAVANTAGE_API_KEY",
    "FMP": "FMP_API_KEY",
    "Polygon": "POLYGON_API_KEY",
    "OilPriceAPI": "OILPRICEAPI_API_KEY",
}


def secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from st.secrets, then the environment. Never raises."""
    try:
        if name in st.secrets:
            raw = st.secrets[name]
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
            if raw is not None and not isinstance(raw, str):
                return str(raw).strip()
    except Exception:
        pass  # no secrets.toml / not inside a Streamlit runtime
    raw = os.getenv(name)
    if raw and raw.strip():
        return raw.strip()
    return default


def has(name: str) -> bool:
    return secret(name) is not None


def chat_settings() -> dict:
    """Resolve the AI provider configuration (OpenRouter first, then NVIDIA NIM)."""
    openrouter = secret("OPENROUTER_API_KEY")
    nim = secret("NVIDIA_NIM_API_KEY")
    preferred = (secret("AI_PROVIDER", "auto") or "auto").lower()

    def pick(provider: str) -> dict:
        if provider == "openrouter":
            return {
                "provider": "OpenRouter",
                "url": "https://openrouter.ai/api/v1/chat/completions",
                "key": openrouter,
                "model": secret("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
            }
        return {
            "provider": "NVIDIA NIM",
            "url": "https://integrate.api.nvidia.com/v1/chat/completions",
            "key": nim,
            "model": secret("NVIDIA_NIM_MODEL", "meta/llama-3.1-70b-instruct"),
        }

    order = []
    if preferred in ("openrouter", "nvidia", "nim"):
        order = ["openrouter"] if preferred == "openrouter" else ["nvidia"]
        order += [p for p in ("openrouter", "nvidia") if p not in order]
    else:
        order = ["openrouter", "nvidia"]

    for provider in order:
        cfg = pick(provider)
        if cfg["key"]:
            return {**cfg, "enabled": True}
    return {**pick("openrouter"), "enabled": False}


def mail_settings() -> dict:
    addr = secret("GMAIL_ADDRESS") or secret("SMTP_USER")
    pwd = secret("GMAIL_APP_PASSWORD") or secret("SMTP_PASSWORD")
    return {
        "address": addr,
        "password": pwd,
        "to": secret("CONTACT_TO", DEV_EMAIL) or DEV_EMAIL,
        "host": secret("SMTP_HOST", "smtp.gmail.com") or "smtp.gmail.com",
        "port": int(secret("SMTP_PORT", "465") or 465),
        "enabled": bool(addr and pwd),
    }
