import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("TRAFFIC_API_URL", "http://127.0.0.1:8000").rstrip("/")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Smart Traffic Intelligence", page_icon="🚦", layout="wide")
st.title("🚦 Smart Traffic Intelligence")
st.caption("Next-hour traffic-volume forecasting · UCI Metro Interstate dataset")

try:
    health = requests.get(f"{API_URL}/health", timeout=4).json()
except requests.RequestException:
    st.error("Cannot reach the API. Start the FastAPI backend and check TRAFFIC_API_URL.")
    st.stop()

if health.get("model_ready"):
    st.success("API online · trained model ready")
    try:
        metrics = requests.get(f"{API_URL}/metrics", timeout=4).json()
        model_results = metrics.get("models", {})
        if model_results:
            st.subheader("Chronological test-set model comparison")
            comparison = pd.DataFrame(model_results).T
            st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)
            st.caption(f"Selected model: {metrics.get('best_model')} · Train/test: "
                       f"{metrics.get('train_rows')} / {metrics.get('test_rows')} rows")
    except requests.RequestException:
        st.warning("Model is ready, but evaluation metrics could not be loaded.")
else:
    st.warning("API online · train the model before requesting a forecast.")

st.info(
    "Enter observed traffic counts for the current hour and historical reference hours. "
    "The model predicts the following hour; it does not provide live traffic readings."
)

with st.form("prediction"):
    st.subheader("Next-hour forecast inputs")
    c1, c2, c3 = st.columns(3)
    forecast_hour = c1.slider("Forecast hour", 0, 23, 9)
    forecast_day = c2.selectbox("Forecast day", range(7), format_func=lambda x: DAYS[x])
    forecast_month = c3.selectbox("Forecast month", range(1, 13), index=5)
    c4, c5, c6, c7 = st.columns(4)
    current = c4.number_input("Traffic in current hour", 0, 100000, 4500)
    lag1 = c5.number_input("Traffic 1 hour ago", 0, 100000, 4200)
    lag24 = c6.number_input("Traffic 24 hours ago", 0, 100000, 3900)
    lag168 = c7.number_input("Traffic 7 days ago", 0, 100000, 4100)
    submitted = st.form_submit_button("Predict next-hour traffic", type="primary")

if submitted:
    payload = {
        "forecast_hour": forecast_hour,
        "forecast_day_of_week": forecast_day,
        "forecast_month": forecast_month,
        "traffic_current": current,
        "traffic_1h_ago": lag1,
        "traffic_24h_ago": lag24,
        "traffic_168h_ago": lag168,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        if response.status_code == 503:
            st.warning(response.json().get("detail", "Model not trained."))
        else:
            response.raise_for_status()
            result = response.json()
            a, b, c = st.columns(3)
            a.metric("Predicted next-hour volume", f'{result["predicted_traffic_volume"]:,.0f}')
            b.metric("Historical-volume band", result["congestion_level"])
            c.metric("Model", result["model_name"])
    except requests.RequestException as exc:
        st.error(f"Prediction request failed: {exc}")

st.caption(
    "Dataset: UCI Metro Interstate Traffic Volume (I-94, USA). "
    "These historical observations are not representative of Kerala roads."
)
