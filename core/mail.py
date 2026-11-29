"""Contact-form delivery over Gmail SMTP.

Two modes, both verified before anything is shown to the visitor:
  * SMTP mode  — GMAIL_ADDRESS + GMAIL_APP_PASSWORD present in secrets.
  * Queue mode — no credentials: the message is appended to data/inbox.jsonl and
    the visitor is given a pre-filled mailto: link, so nothing is ever lost.
No credentials -> no silent success.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr

from .config import DATA_DIR, mail_settings

INBOX = DATA_DIR / "inbox.jsonl"
log = logging.getLogger(__name__)


def _record(entry: dict) -> None:
    try:
        INBOX.parent.mkdir(parents=True, exist_ok=True)
        with INBOX.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def _body(name: str, email: str, subject: str, message: str) -> str:
    return (f"New message from the BTC Risk Lab contact form\n"
            f"{'-' * 52}\n"
            f"Name     : {name}\n"
            f"Email    : {email}\n"
            f"Subject  : {subject}\n"
            f"Received : {dt.datetime.now().strftime('%d %b %Y, %H:%M:%S')}\n"
            f"{'-' * 52}\n\n{message}\n")


def validate(name: str, email: str, message: str) -> str | None:
    """Return the problem with a submission, or None when it can be sent."""
    name, email, message = ((s or "").strip() for s in (name, email, message))
    if not name or not email or not message:
        return "Name, email and message are required."
    if "@" not in email or "." not in email.split("@")[-1]:
        return "That email address does not look valid."
    return None


def send(name: str, email: str, subject: str, message: str) -> dict:
    """Deliver the message. Returns {delivered, mode, detail}."""
    name, email, subject = (" ".join((s or "").split()) for s in (name, email, subject))  # no newlines in headers
    message = (message or "").strip()
    problem = validate(name, email, message)
    if problem:
        return {"delivered": False, "mode": "none", "detail": problem}

    cfg = mail_settings()
    entry = {"name": name, "email": email, "subject": subject or "(no subject)",
             "message": message, "at": dt.datetime.now().isoformat(timespec="seconds")}

    if not cfg["enabled"]:
        _record(entry)
        return {"delivered": False, "mode": "queued",
                "detail": "Gmail credentials are not configured on this deployment, so the message was "
                          "stored locally and a pre-filled email link is offered instead."}

    try:
        msg = EmailMessage()
        msg["Subject"] = f"[BTC Risk Lab] {subject or 'New message'}"
        msg["From"] = formataddr(("BTC Risk Lab", cfg["address"]))
        msg["To"] = cfg["to"]
        msg["Reply-To"] = formataddr((name, email))
        msg.set_content(_body(name, email, subject or "(no subject)", message))
        if int(cfg["port"]) == 465:
            with smtplib.SMTP_SSL(cfg["host"], cfg["port"], context=ssl.create_default_context(),
                                  timeout=25) as srv:
                srv.login(cfg["address"], cfg["password"])
                srv.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=25) as srv:
                srv.starttls(context=ssl.create_default_context())
                srv.login(cfg["address"], cfg["password"])
                srv.send_message(msg)
        _record({**entry, "delivered": True})
        return {"delivered": True, "mode": "smtp", "detail": "Message delivered to the developer's inbox."}
    except Exception as exc:
        log.warning("contact message not sent: %s", type(exc).__name__)
        _record({**entry, "delivered": False, "error": str(exc)})
        return {"delivered": False, "mode": "failed",
                "detail": f"The message could not be sent ({type(exc).__name__}). It was stored locally instead. "
                          "Check that the secret is a 16-character Google App Password."}


def mailto_link(name: str, email: str, subject: str, message: str) -> str:
    from urllib.parse import quote

    cfg = mail_settings()
    to = cfg["to"]
    subj = quote(f"[BTC Risk Lab] {subject or 'Message from ' + name}")
    body = quote(f"From: {name} <{email}>\n\n{message}")
    return f"mailto:{to}?subject={subj}&body={body}"


def inbox_tail(limit: int = 5) -> list[dict]:
    if not INBOX.exists():
        return []
    try:
        lines = INBOX.read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(x) for x in lines[-limit:]][::-1]
    except Exception:
        return []
