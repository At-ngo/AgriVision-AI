"""AgriVision-AI frontend, connected to the FastAPI inference service."""

from pathlib import Path
import sys

# Keep imports stable whether Streamlit is invoked from the repo or UI folder.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from components import footer, init_state, load_style, sidebar

st.set_page_config(
    page_title="AgriVision-AI · Phân tích ảnh nông nghiệp",
    page_icon=":material/eco:", layout="wide", initial_sidebar_state="auto",
    menu_items={"About": "AgriVision-AI · UI → FastAPI → AI Core · SGU 2026."},
)
init_state()
load_style()

pages = [
    st.Page("views/analysis.py", title="Phân tích ảnh", icon=":material/document_scanner:", default=True),
    st.Page("views/history.py", title="Lịch sử phân tích", icon=":material/history:"),
    st.Page("views/experiments.py", title="Mô hình & thực nghiệm", icon=":material/hub:"),
]
navigation = st.navigation(pages, position="hidden")
sidebar(pages, navigation)
navigation.run()
footer()
