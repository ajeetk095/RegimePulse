"""RegimePulse entry point with explicit sidebar page order and labels."""
import streamlit as st

from core import config

st.set_page_config(page_title=config.APP_NAME, page_icon="📊", layout="wide", initial_sidebar_state="auto")

pages = [
    st.Page("pages/0_Dashboard.py", title="app", icon="📊", default=True),
    st.Page("pages/1_Simulator.py", title="Simulator", icon="🎲"),
    st.Page("pages/2_Market_data.py", title="Market data", icon="🌐"),
    st.Page("pages/3_Model_lab.py", title="Model lab", icon="🧪"),
    st.Page("pages/5_About.py", title="Learn", icon="📘"),
    st.Page("pages/6_Research_and_Methodology.py", title="Research and Methodology", icon="🔬"),
    st.Page("pages/4_Contact.py", title="About Developer", icon="👋"),
]

st.navigation(pages, position="sidebar").run()
