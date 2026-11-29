"""Contact page: Gmail SMTP form with a queue + mailto fallback."""
from __future__ import annotations

import pathlib
import sys

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, limits, mail  # noqa: E402
from core.theme import masthead, page_setup  # noqa: E402
from core.ui import assistant  # noqa: E402

page_setup("Contact", "✉️")

masthead("Contact",
         "Questions about the model, the code or the project? Send a message — it goes straight "
         "to the author's inbox, or is stored locally if email is not configured.",
         badge="● get in touch", badge_kind="live")

cfg = config.mail_settings()
left, right = st.columns([3, 2], gap="large")

with left:
    with st.form("contact", clear_on_submit=False):
        name = st.text_input("Your name", max_chars=100)
        email = st.text_input("Your email", max_chars=254)
        subject = st.text_input("Subject", placeholder="e.g. question about the GARCH specification",
                                max_chars=150)
        message = st.text_area("Message", height=180, max_chars=5000)
        submitted = st.form_submit_button("Send message", type="primary")
    st.caption("Your name, email and message are used only to reply to you.")

    if submitted:
        problem = mail.validate(name, email, message)
        wait = 0 if problem else limits.acquire("contact", st.session_state)
        if problem:
            st.error(problem)
        elif wait:
            st.warning(f"Too many messages just now. Please try again in {limits.human_wait(wait)}, "
                       f"or email {config.DEV_EMAIL} directly.")
        elif (res := mail.send(name, email, subject, message))["delivered"]:
            st.success(res["detail"])
        elif res["mode"] == "queued":
            st.warning(res["detail"])
            st.markdown(f"[Open this message in your email client]({mail.mailto_link(name, email, subject, message)})")
        else:
            st.error(res["detail"])

with right:
    st.markdown("##### Direct channels")
    st.markdown(f"- **Email** — [{config.DEV_EMAIL}](mailto:{config.DEV_EMAIL})")
    st.markdown(f"- **LinkedIn** — [ajeetk095]({config.DEV_LINKEDIN})")
    st.markdown(f"- **GitHub** — [ajeetk095]({config.DEV_GITHUB})")
    st.divider()
    if cfg["enabled"]:
        st.success("Gmail SMTP is configured — messages are delivered immediately.", icon="✅")
    else:
        st.info("Gmail SMTP is not configured on this deployment. Messages are stored locally and "
                "you are offered a pre-filled email link instead.", icon="ℹ️")
        with st.expander("How to enable direct delivery"):
            st.markdown(
                """
1. Turn on 2-Step Verification on the Google account.
2. Visit **myaccount.google.com/apppasswords** and create a 16-character App Password.
3. Put it in `.streamlit/secrets.toml` (never commit that file — it is git-ignored):
""")
            st.code('GMAIL_ADDRESS      = "you@gmail.com"\n'
                    'GMAIL_APP_PASSWORD = "abcd efgh ijkl mnop"\n'
                    'CONTACT_TO         = "you@gmail.com"', language="toml")

# Stored messages contain visitors' names and emails: show them only when the owner opts in.
show_inbox = (config.secret("SHOW_INBOX", "") or "").lower() in ("1", "true", "yes")
queued = mail.inbox_tail(5) if show_inbox else []
if queued:
    st.divider()
    with st.expander(f"Locally stored messages ({len(queued)})"):
        for q in queued:
            st.text(f"{q.get('subject', '(no subject)')} — {q.get('name')} <{q.get('email')}> · {q.get('at')}")
            st.text(q.get("message", "")[:300])

st.divider()
assistant("contact", {"dev_email": config.DEV_EMAIL, "smtp_enabled": cfg["enabled"]},
          title="Ask before you write")
