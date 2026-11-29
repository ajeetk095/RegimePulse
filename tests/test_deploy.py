"""Public-deployment safeguards: rate limits, input validation and configuration."""
from __future__ import annotations

import pathlib
import tomllib

import pytest

from core import chat, data, limits, mail

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_limits():
    limits.reset()
    yield
    limits.reset()


def test_sliding_window_frees_up_after_the_window():
    now = [0.0]
    window = limits.SlidingWindow(2, 60, clock=lambda: now[0])
    for _ in range(2):
        assert window.retry_after() == 0
        window.record()
    assert window.retry_after() == pytest.approx(60)
    now[0] = 59
    assert window.retry_after() == pytest.approx(1)
    now[0] = 60
    assert window.retry_after() == 0


def test_session_limit_then_wait():
    session: dict = {}
    per_session = limits.RULES["contact"][0]
    assert all(limits.acquire("contact", session) == 0 for _ in range(per_session))
    assert limits.acquire("contact", session) > 0
    assert limits.acquire("contact", {}) == 0            # another visitor is unaffected


def test_shared_limit_caps_new_sessions(monkeypatch):
    monkeypatch.setenv("CHAT_HOURLY_LIMIT", "3")
    assert [limits.acquire("chat", {}) for _ in range(3)] == [0, 0, 0]
    assert limits.acquire("chat", {}) > 0


def test_zero_limit_switches_the_action_off(monkeypatch):
    monkeypatch.setenv("CHAT_HOURLY_LIMIT", "0")
    assert limits.acquire("chat", {}) > 0


def test_bad_limit_setting_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("CHAT_HOURLY_LIMIT", "lots")
    assert limits.acquire("chat", {}) == 0


def test_limited_chat_never_calls_the_provider(monkeypatch):
    monkeypatch.setattr(chat, "chat_settings", lambda: {"enabled": True, "provider": "X", "url": "u",
                                                        "key": "k", "model": "m"})

    def forbidden(*_a, **_k):
        raise AssertionError("the hosted model must not be called")

    monkeypatch.setattr(chat.requests, "post", forbidden)
    reply = chat.ask([{"role": "user", "content": "what is VaR?"}], {}, limited="limit reached")
    assert reply["online"] is False and reply["note"] == "limit reached" and reply["answer"]


@pytest.mark.parametrize("name,email,message,ok", [
    ("A", "a@b.com", "hi", True),
    ("  ", "a@b.com", "hi", False),
    ("A", "not-an-email", "hi", False),
    ("A", "a@b.com", "   ", False),
])
def test_mail_validation(name, email, message, ok):
    assert (mail.validate(name, email, message) is None) is ok


def test_production_config_hides_tracebacks():
    config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"
    assert config["server"].get("enableXsrfProtection", True) is True


def test_secrets_are_not_committable():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {".streamlit/secrets.toml", ".env", "data/inbox.jsonl"} <= set(ignored)
    template = tomllib.loads((ROOT / ".streamlit/secrets.toml.example").read_text(encoding="utf-8"))
    secret_like = {k: v for k, v in template.items() if k.endswith(("_KEY", "_PASSWORD"))}
    assert secret_like and not any(secret_like.values()), "the template must not contain real keys"


def test_provider_reply_that_quotes_the_key_is_redacted(monkeypatch):
    key = "SECRETKEY123456"
    monkeypatch.setattr(data, "secret", lambda name, default=None: key if name == "ALPHAVANTAGE_API_KEY" else None)
    monkeypatch.setattr(data, "_get", lambda *_a, **_k: {
        "Information": f"We have detected your API key as {key} and the daily limit is 25 requests."})
    result = data.alpha_vantage_daily()
    assert result["ok"] is False
    assert key not in result["reason"] and "***" in result["reason"]
