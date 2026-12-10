import os
import requests
import streamlit as st

API_URL = os.getenv("TRAFFIC_API_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="Smart Traffic Intelligence", page_icon="🚦", layout="wide")
st.title("🚦 Smart Traffic Intelligence")
st.caption("Machine-learning traffic forecasting and congestion monitoring")

try:
    health = requests.get(f"{API_URL}/health", timeout=4).json()
    if health.get("model_ready"):
        st.success("Prediction API online · trained model ready")
    else:
        st.warning("API online · model not trained yet. Train a model with your traffic CSV.")
except requests.RequestException:
    st.error("Cannot reach the API. Start the FastAPI backend and check TRAFFIC_API_URL.")
    st.stop()

with st.form("prediction"):
    st.subheader("Forecast a road segment")
    c1, c2, c3 = st.columns(3)
    hour = c1.slider("Hour of day", 0, 23, 8)
    day = c2.selectbox("Day of week", list(range(7)), format_func=lambda x: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x])
    doy = c3.number_input("Day of year", 1, 366, 180)
    c4, c5, c6, c7 = st.columns(4)
    temperature = c4.number_input("Temperature (°C)", -20.0, 60.0, 28.0)
    rain = c5.number_input("Rainfall (mm)", 0.0, 500.0, 0.0)
    current = c6.number_input("Current vehicle count", 0, 100000, 450)
    capacity = c7.number_input("Road capacity", 1, 100000, 800)
    submitted = st.form_submit_button("Generate forecast", type="primary")

if submitted:
    payload = {"hour": hour, "day_of_week": day, "day_of_year": int(doy),
               "temperature": temperature, "rainfall_mm": rain,
               "vehicle_count": current, "road_capacity": capacity}
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        if response.status_code == 503:
            st.warning(response.json().get("detail", "Model not trained."))
        else:
            response.raise_for_status()
            result = response.json()
            a, b, c = st.columns(3)
            a.metric("Predicted vehicles", f'{result["predicted_vehicle_count"]:,.0f}')
            b.metric("Congestion", result["congestion_level"])
            c.metric("Model", result["model_name"])
    except requests.RequestException as exc:
        st.error(f"Prediction request failed: {exc}")

st.info("This dashboard does not fabricate live traffic readings. Forecasts are available only after training with a real, appropriately prepared traffic dataset.")
