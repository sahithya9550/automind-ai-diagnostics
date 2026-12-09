import streamlit as st

st.set_page_config(page_title="AutoMind | Car Decision Studio", layout="wide")
st.navigation([
    st.Page("deal_planner.py", title="Car Deal Advisor", default=True),
    st.Page("telemetry_page.py", title="Vehicle Diagnostics Lab"),
]).run()
