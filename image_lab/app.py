from pathlib import Path

from PIL import Image
import streamlit as st

import data
import ui

st.set_page_config(page_title="Pixio", page_icon=Image.open(Path(__file__).parent / "static" / "favicon.png"), layout="wide", initial_sidebar_state="expanded")

# Landing page is the entry point; its buttons link to /?view=workbench
if st.query_params.get("view") != "workbench":
    ui.landing_page()
    st.stop()

ui.inject_css()
data.init_state()
ui.global_header()
ui.sidebar()
view = ui.compute_view()
ui.header(view)
ui.banner()
ui.open_wizard_if_requested()

tab = st.session_state.get("tab") or "Workbench"
if tab == "Workbench":
    ui.workbench(view)
elif tab == "All results":
    ui.results_tab()
elif tab == "Evaluate":
    ui.evaluate_tab()
else:
    ui.about_tab()
ui.footer()
