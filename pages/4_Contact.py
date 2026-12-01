"""Developer profile and contact page."""
from __future__ import annotations

import base64
import pathlib
import sys

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import config, limits, mail  # noqa: E402
from core.theme import masthead, page_setup  # noqa: E402
from core.ui import assistant  # noqa: E402

page_setup("About Developer", "👋")
masthead(
    "About Developer",
    "Quantitative finance, thoughtful engineering, and practical risk tools — built to make complex ideas useful.",
    badge="● Open to work · Available immediately",
    badge_kind="live",
)

photo_markup = "<div style='font-size:6rem;text-align:center'>👋</div>"
if config.DEV_IMAGE.is_file():
    encoded_photo = base64.b64encode(config.DEV_IMAGE.read_bytes()).decode("ascii")
    photo_markup = (
        "<img alt='Ajeet Kumar' src='data:image/png;base64,"
        f"{encoded_photo}"
        "' style='width:176px;height:176px;object-fit:cover;border-radius:50%;"
        "border:5px solid white;box-shadow:0 10px 28px rgba(15,23,42,.16);'/>'"
    ).rstrip("'")

profile_left, profile_right = st.columns([1, 4], gap="large", vertical_alignment="center")
with profile_left:
    st.markdown(
        f"<div style='text-align:center'>{photo_markup}</div>",
        unsafe_allow_html=True,
    )
with profile_right:
    st.markdown(
        """
<div style="padding:1.2rem 1.5rem;border-radius:18px;background:linear-gradient(120deg,#eef2ff,#f0fdfa);border:1px solid #dbe5f4">
<div style="font-size:.72rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:#4f46e5">Quantitative finance · Financial engineering · Applied ML</div>
<div style="font-size:1.45rem;font-weight:800;line-height:1.3;margin:.45rem 0;color:#0f172a">I turn market uncertainty into measurable risk — and quantitative ideas into working systems.</div>
<div style="font-size:.98rem;line-height:1.65;color:#475569;max-width:85ch">
I'm Ajeet Kumar, a quantitative-finance professional in Bangalore. I hold an M.Sc. in Financial Engineering from WorldQuant University (88%), an M.Tech in Computer Science from NSUT (CGPA 7.92), and a B.Tech in Information Technology. I build with Python, C++, and SQL, combining portfolio theory, Monte Carlo methods, time-series risk models, and machine learning.
</div></div>
""",
        unsafe_allow_html=True,
    )

st.markdown("##### From research to real-world systems")
col1, col2, col3 = st.columns(3, gap="medium")
with col1:
    st.markdown(
        "**📈 Quantitative research**\n\nPortfolio optimization, Fama–French factor analysis, covariance denoising, GARCH and Markov-switching risk modelling."
    )
with col2:
    st.markdown(
        "**🧠 Engineering & applied ML**\n\nBuilt AI-driven computer-vision defect-detection systems at Amul GCMMF and Algo8.ai."
    )
with col3:
    st.markdown(
        "**🏆 Recognition**\n\n1st Place, Algo8 ML Hackathon at IIT Kanpur; felicitated by the President of India for academic excellence."
    )

st.success(
    "**Open to full-time opportunities in quantitative research and financial engineering · Available immediately.**"
)

left, right = st.columns([3, 2], gap="large")
fields = ("contact_name", "contact_email", "contact_subject", "contact_message")
with left:
    st.markdown("##### Let’s talk")
    sent = st.session_state.pop("_contact_sent", None)
    if sent:
        for field in fields:
            st.session_state[field] = ""

    with st.form("contact", clear_on_submit=False):
        name = st.text_input("Your name", max_chars=100, key="contact_name")
        email = st.text_input("Your email", max_chars=254, key="contact_email")
        subject = st.text_input(
            "Subject",
            placeholder="e.g. Quant research opportunity",
            max_chars=150,
            key="contact_subject",
        )
        message = st.text_area("Message", height=150, max_chars=5000, key="contact_message")
        submitted = st.form_submit_button("✉️ Send a message", type="primary")
    st.caption("Your details are used only to respond to your message.")

    if sent:
        st.success(sent)
    if submitted:
        problem = mail.validate(name, email, message)
        wait = 0 if problem else limits.acquire("contact", st.session_state)
        if problem:
            st.error(problem)
        elif wait:
            st.warning(
                f"Too many messages just now. Please try again in {limits.human_wait(wait)}, "
                f"or email {config.DEV_EMAIL} directly."
            )
        elif (result := mail.send(name, email, subject, message))["delivered"]:
            st.session_state["_contact_sent"] = result["detail"]
            st.rerun()
        elif result["mode"] == "queued":
            st.warning(result["detail"])
            st.markdown(
                f"[Open this message in your email client]"
                f"({mail.mailto_link(name, email, subject, message)})"
            )
        else:
            st.error(result["detail"])

with right:
    st.markdown("##### Find me online")
    st.markdown(f"- **Email** · [{config.DEV_EMAIL}](mailto:{config.DEV_EMAIL})")
    st.markdown(f"- **LinkedIn** · [Connect with Ajeet]({config.DEV_LINKEDIN})")
    st.markdown(f"- **GitHub** · [Explore my work]({config.DEV_GITHUB})")
    st.link_button(
        "Hire me · Start a conversation",
        f"mailto:{config.DEV_EMAIL}?subject=Quantitative%20Finance%20Opportunity",
        type="primary",
        width="stretch",
    )
    if not config.mail_settings()["enabled"]:
        st.info(
            "Direct delivery is not configured on this deployment. Use email or the pre-filled "
            "email option after submitting.",
            icon="ℹ️",
        )

show_inbox = (config.secret("SHOW_INBOX", "") or "").lower() in ("1", "true", "yes")
queued = mail.inbox_tail(5) if show_inbox else []
if queued:
    st.divider()
    with st.expander(f"Locally stored messages ({len(queued)})"):
        for item in queued:
            st.text(
                f"{item.get('subject', '(no subject)')} — {item.get('name')} "
                f"<{item.get('email')}> · {item.get('at')}"
            )
            st.text(item.get("message", "")[:300])

st.divider()
assistant(
    "contact",
    {"dev_email": config.DEV_EMAIL, "smtp_enabled": config.mail_settings()["enabled"]},
    title="Ask before you reach out",
)
