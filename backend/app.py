from pathlib import Path

import streamlit as st
import os
import plotly.express as px

from telemetry_simulator import generate_vehicle_telemetry
from anomaly_detector import detect_anomalies


st.set_page_config(page_title="AutoMind", layout="wide")
stylesheet = Path(__file__).with_name("portfolio.css").read_text()
st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)
st.markdown('<section class="pf-hero"><div><strong>AutoMind</strong><h1>See the fault in the signal</h1><p>Simulate vehicle telemetry and trace what Isolation Forest flags.</p></div><span class="pf-art radar" aria-hidden="true"></span></section>', unsafe_allow_html=True)

st.sidebar.header("Simulation Settings")
vehicle_id = st.sidebar.selectbox(
    "Select Vehicle",
    ["TESLA-101", "GM-204", "FORD-309", "RIVIAN-404"]
)
days = st.sidebar.slider("Telemetry Days", 7, 60, 30)
inject_fault = st.sidebar.checkbox("Enable Fault Injection", value=True)

if "df" not in st.session_state:
    st.session_state.df = None

if st.sidebar.button("Load Telemetry") or st.session_state.df is None:
    st.session_state.pop("anomaly_result", None)
    st.session_state.vehicle_id = vehicle_id
    st.session_state.df = generate_vehicle_telemetry(
        vehicle_id=vehicle_id,
        days=days,
        inject_fault=inject_fault
    )

if st.session_state.df is not None:
    df = st.session_state.df
    if "anomaly_result" not in st.session_state:
        st.session_state.anomaly_result = detect_anomalies(df)
    result = st.session_state.anomaly_result

    st.subheader("Latest Vehicle Telemetry")
    readings, anomalies, rate = st.columns(3)
    readings.metric("Readings", f"{len(df):,}")
    anomalies.metric("Detected anomalies", result["anomaly_count"])
    rate.metric("Anomaly rate", f"{result['anomaly_rate_pct']}%")
    st.dataframe(df.tail(20), width="stretch")

    col1, col2 = st.columns(2)

    with col1:
        fig_temp = px.line(
            df.tail(300),
            x="timestamp",
            y="engine_temp_c",
            title="Engine Temperature Over Time"
        )
        st.plotly_chart(fig_temp, width="stretch")

    with col2:
        fig_battery = px.line(
            df.tail(300),
            x="timestamp",
            y="battery_voltage",
            title="Battery Voltage Over Time"
        )
        st.plotly_chart(fig_battery, width="stretch")

    st.subheader("Anomaly Summary")
    st.write("**Alerts:**")
    if result["alerts"]:
        st.dataframe(result["alerts"], hide_index=True, width="stretch")
    else:
        st.info("No threshold alerts in the latest reading.")
    st.caption(f"Isolation Forest analyzed the latest {result['analysis_rows']:,} readings. Scores rank unusual readings within this simulation.")
    with st.expander("Review and export flagged readings"):
        events = result["events"]
        st.dataframe(events, hide_index=True, width="stretch")
        st.download_button(
            "Download anomaly event log", events.to_csv(index=False),
            "automind-anomalies.csv", "text/csv",
        )

    if os.getenv("AUTOMIND_DEMO") == "1":
        st.caption("This public demo runs the telemetry simulator and anomaly detector on synthetic data.")
        st.stop()

    st.subheader("AI Diagnostic Chat")
    user_question = st.text_input(
        "Ask AutoMind",
        placeholder="Why is my engine overheating?"
    )

    if user_question:
        if "agent" not in st.session_state:
            from diagnostic_agent import build_diagnostic_agent

            try:
                st.session_state.agent = build_diagnostic_agent()
            except ValueError:
                st.info("Set OPENAI_API_KEY to enable diagnostic chat.")
                st.stop()
        diagnostic_input = f"""
Vehicle ID: {st.session_state.vehicle_id}
Latest Readings: {result['latest_readings']}
Alerts: {result['alerts']}
Anomaly Count: {result['anomaly_count']}
Anomaly Rate: {result['anomaly_rate_pct']}%

User Question: {user_question}
"""
        response = st.session_state.agent.invoke(
            {
                "input": diagnostic_input,
                "chat_history": [],
            }
        )
        st.write("### Diagnostic Report")
        st.write(response["output"])
else:
    st.info("Click 'Load Telemetry' from the left panel to begin.")