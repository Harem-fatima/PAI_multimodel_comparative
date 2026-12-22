"""Start with:  python -m streamlit run frontend/app.py"""
import streamlit as st

import ui

st.set_page_config(page_title="Multi-Model Classification & Comparative Analysis", page_icon="☕", layout="wide")
ui.setup_look()
st.html("<script>" + ui.sound_script() + "</script>", unsafe_allow_javascript=True)

pages = [
    st.Page("views/home.py", title="Home", default=True),
    st.Page("views/intrusion.py", title="Intrusion", url_path="intrusion"),
    st.Page("views/phishing.py", title="Phishing", url_path="phishing"),
    st.Page("views/android.py", title="Malware", url_path="malware"),
    st.Page("views/comparison.py", title="Comparison", url_path="comparison"),
    st.Page("views/about.py", title="About", url_path="about"),
]
page = st.navigation(pages, position="top")

with st.container(key="page_" + (page.url_path or "home")):
    page.run()
