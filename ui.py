"""Small helpers used by all pages."""
import base64
import json
import os
import sys

import streamlit as st

FRONTEND = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.join(os.path.dirname(FRONTEND), "backend")
sys.path.insert(0, BACKEND)

import service  # noqa: E402  (the backend)

TITLES = {
    "intrusion": "Network Intrusion Detection",
    "phishing": "Web Phishing Detection",
    "android": "Mobile Malware Detection",
}
COLORS = ["#765747", "#A88CA8", "#B9A5C9", "#E8C9C5", "#4B352F"]
FAMILIES = {
    "Logistic Regression": ["LR (scaled)", "LR (unscaled)"],
    "K-Nearest Neighbors (KNN)": ["KNN k=3 Manhattan", "KNN k=3 Euclidean", "KNN k=11 Manhattan",
                                  "KNN k=11 Euclidean", "KNN k=3 (unscaled)"],
    "Decision Tree": ["Tree (depth 5)", "Tree (full depth)"],
    "Random Forest": ["Random Forest"],
}


@st.cache_resource(show_spinner="Warming up the models...")
def get_bundle(name):
    return service.load(name)


def read(*parts):
    with open(os.path.join(FRONTEND, *parts), encoding="utf-8") as f:
        return f.read()


def image(name):
    with open(os.path.join(FRONTEND, "assets", "images", name + ".svg"), "rb") as f:
        return "data:image/svg+xml;base64," + base64.b64encode(f.read()).decode()


@st.cache_data
def sound_script():
    files = {}
    for name in ["click", "card", "nav", "success", "error", "music"]:
        with open(os.path.join(FRONTEND, "assets", "sounds", name + ".wav"), "rb") as f:
            files[name] = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()
    return read("assets", "sounds", "sound.js").replace("SOUND_DATA", json.dumps(files))


@st.cache_data
def font_css():
    css = ""
    for family, filename in [("Nunito", "Nunito"), ("Fredoka", "Fredoka"),
                             ("Pixelify Sans", "PixelifySans")]:
        with open(os.path.join(FRONTEND, "assets", "fonts", filename + ".ttf"), "rb") as f:
            data = base64.b64encode(f.read()).decode()
        css += ("@font-face{font-family:'%s';font-weight:300 900;"
                "src:url(data:font/ttf;base64,%s) format('truetype')}" % (family, data))
    return css


def setup_look():
    css = font_css() + read("styles", "style.css") + read("assets", "animations", "floating.css")
    st.html("<style>" + css + "</style>")

    places = [("cup", "left:2%;top:18%;width:80px"), ("star", "right:4%;top:14%;width:40px"),
              ("book", "right:2%;top:62%;width:80px"), ("cloud", "left:1%;top:66%;width:105px"),
              ("star", "left:7%;top:45%;width:24px"), ("cloud", "right:8%;top:35%;width:80px")]
    images = ""
    for i, (name, style) in enumerate(places):
        images += '<img alt="" src="%s" style="%s;animation-delay:-%ds">' % (image(name), style, i * 2)
    st.markdown('<div class="floaters" aria-hidden="true">' + images + "</div>", unsafe_allow_html=True)


def tiles(items):
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        column.markdown('<div class="tile">%s<b>%s</b></div>' % (label, value), unsafe_allow_html=True)


def note(text):
    st.markdown('<div class="note">' + text + "</div>", unsafe_allow_html=True)


def show_chart(figure, height=360, key=None):
    figure.update_layout(height=height, margin=dict(l=10, r=10, t=45, b=10),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(family="Nunito, sans-serif", color="#4B352F"))
    figure.update_yaxes(automargin=True)
    figure.update_xaxes(automargin=True)
    st.plotly_chart(figure, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False})
