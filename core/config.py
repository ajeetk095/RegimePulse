"""Single source of truth for RegimePulse branding and configuration."""
from __future__ import annotations

import os
import pathlib

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
ASSETS_DIR = ROOT / "assets"

APP_NAME = "RegimePulse"
TAGLINE = "Read the regime. Measure the risk."
COURSE = "MScFE 610 Financial Econometrics · Group Work Project 2 · Group 8665"
VERSION = "3.1.0"

DEV_NAME = "Ajeet Kumar"
DEV_EMAIL = "ajeetk095@gmail.com"
DEV_LINKEDIN = "https://www.linkedin.com/in/ajeetk095"
DEV_GITHUB = "https://github.com/ajeetk095"
DEV_MAILTO = f"mailto:{DEV_EMAIL}"
DEV_IMAGE = ASSETS_DIR / "ajeet_img.png"
TEAM = ["Kow Kai Sheng", "Ajeet Kumar", "Faith Nyaboe Momanyi"]

DEFAULT_SYMBOL = "BTC-USD"
SYMBOLS = ["BTC-USD", "ETH-USD", "SOL-USD", "SPY", "QQQ", "GLD", "GC=F", "CL=F"]

PROVIDER_KEYS = {
    "FRED": "FRED_API_KEY", "EIA": "EIA_API_KEY",
    "Alpha Vantage": "ALPHAVANTAGE_API_KEY", "FMP": "FMP_API_KEY",
    "Polygon": "POLYGON_API_KEY", "OilPriceAPI": "OILPRICEAPI_API_KEY",
}


def secret(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            raw = st.secrets[name]
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
            if raw is not None and not isinstance(raw, str):
                return str(raw).strip()
    except Exception:
        pass
    raw = os.getenv(name)
    return raw.strip() if raw and raw.strip() else default


def has(name: str) -> bool:
    return secret(name) is not None


def chat_settings() -> dict:
    openrouter = secret("OPENROUTER_API_KEY")
    nim = secret("NVIDIA_NIM_API_KEY")
    preferred = (secret("AI_PROVIDER", "auto") or "auto").lower()

    def pick(provider: str) -> dict:
        if provider == "openrouter":
            return {"provider": "OpenRouter", "url": "https://openrouter.ai/api/v1/chat/completions",
                    "key": openrouter, "model": secret("OPENROUTER_MODEL", "openrouter/free")}
        return {"provider": "NVIDIA NIM", "url": "https://integrate.api.nvidia.com/v1/chat/completions",
                "key": nim, "model": secret("NVIDIA_NIM_MODEL", "meta/llama-3.1-70b-instruct")}

    if preferred in ("openrouter", "nvidia", "nim"):
        order = ["openrouter"] if preferred == "openrouter" else ["nvidia"]
        order += [provider for provider in ("openrouter", "nvidia") if provider not in order]
    else:
        order = ["openrouter", "nvidia"]
    for provider in order:
        cfg = pick(provider)
        if cfg["key"]:
            return {**cfg, "enabled": True}
    return {**pick("openrouter"), "enabled": False}


def mail_settings() -> dict:
    address = secret("GMAIL_ADDRESS") or secret("SMTP_USER")
    password = secret("GMAIL_APP_PASSWORD") or secret("SMTP_PASSWORD")
    return {"address": address, "password": password,
            "to": secret("CONTACT_TO", DEV_EMAIL) or DEV_EMAIL,
            "host": secret("SMTP_HOST", "smtp.gmail.com") or "smtp.gmail.com",
            "port": int(secret("SMTP_PORT", "465") or 465), "enabled": bool(address and password)}
