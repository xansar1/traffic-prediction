import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("TRAFFIC_API_URL", "http://127.0.0.1:8000").rstrip("/")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Smart Traffic Intelligence", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stMetric"] {background: #111827; padding: 18px 20px; border-radius: 14px; border: 1px solid #263244;}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color: #f8fafc;}
section[data-testid="stSidebar"] {background: #101827;}
h1, h2, h3 {letter-spacing: -0.025em;}
</style>
""", unsafe_allow_html=True)

st.title("🚦 Smart Traffic Intelligence")
st.caption("TRAFFIC OPERATIONS CENTER  /  NEXT-HOUR FORECASTING  /  HISTORICAL ANALYTICS")

try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
except requests.RequestException:
    st.error("Cannot reach the API. Start FastAPI and verify TRAFFIC_API_URL.")
    st.stop()

try:
    metrics = requests.get(f"{API_URL}/metrics", timeout=8).json()
    analytics = requests.get(f"{API_URL}/analytics", timeout=8).json()
except requests.RequestException:
    st.error("API is online, but analytics could not be loaded.")
    st.stop()
except ValueError:
    st.error("The API returned invalid analytics data. Retrain the model.")
    st.stop()

summary = analytics["summary"]
status_col, source_col = st.columns([1, 2])
with status_col:
    if health.get("model_ready"):
        st.success("MODEL ONLINE  ·  READY")
    else:
        st.warning("MODEL NOT TRAINED")
with source_col:
    st.info("Historical source: UCI Metro Interstate Traffic Volume · I-94 westbound, USA")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Mean traffic volume", f'{summary["mean_volume"]:,.0f}', "vehicles / observation")
k2.metric("Peak observed volume", f'{summary["peak_volume"]:,}', "vehicles / observation")
k3.metric("Historical observations", f'{summary["observations"]:,}')
k4.metric("Latest observation", summary["period_end"])
st.caption(f'Historical coverage: {summary["period_start"]} to {summary["period_end"]}. Blank intervals in the source timeline are preserved as gaps in the weekly chart.')

st.divider()
overview_tab, forecast_tab, model_tab, live_tab = st.tabs(
    ["📊 Historical analytics", "🔮 Next-hour forecast", "🧠 Model performance", "📡 Live data"]
)

with overview_tab:
    st.subheader("Traffic patterns")
    hcol, dcol = st.columns(2)
    hourly = pd.DataFrame(analytics["hourly"])
    weekday = pd.DataFrame(analytics["weekday"])
    with hcol:
        fig = px.line(hourly, x="hour", y="mean_volume", markers=True,
                      title="Average traffic by hour of day",
                      labels={"hour": "Hour of day", "mean_volume": "Average vehicles"})
        fig.update_layout(xaxis=dict(dtick=2), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with dcol:
        weekday["day_name"] = weekday["day"].map(lambda x: DAYS[int(x)])
        fig = px.bar(weekday, x="day_name", y="mean_volume",
                     title="Average traffic by weekday",
                     labels={"day_name": "Day", "mean_volume": "Average vehicles"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Weekly traffic trend")
    weekly = pd.DataFrame(analytics["weekly"])
    weekly["week"] = pd.to_datetime(weekly["week"])
    fig = px.line(weekly, x="week", y="mean_volume", markers=False,
                  title="Weekly average traffic volume",
                  labels={"week": "Week", "mean_volume": "Average vehicles"})
    fig.update_traces(connectgaps=False, line={"width": 2})
    fig.update_layout(
        hovermode="x unified",
        yaxis_title="Average vehicles",
        xaxis_title="Week",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Explore daily historical data"):
        daily = pd.DataFrame(analytics["daily"])
        daily["date"] = pd.to_datetime(daily["date"])
        st.line_chart(daily.set_index("date")["mean_volume"], use_container_width=True)
        st.download_button("Download daily aggregates CSV", daily.to_csv(index=False),
                           "traffic_daily_aggregates.csv", "text/csv")

with forecast_tab:
    st.subheader("Next-hour traffic forecast")
    st.caption("Enter observed counts from the same monitored road. Forecast is for the following hour.")
    with st.form("prediction"):
        c1, c2, c3 = st.columns(3)
        forecast_hour = c1.slider("Forecast hour", 0, 23, 9)
        forecast_day = c2.selectbox("Forecast day", range(7), format_func=lambda x: DAYS[x])
        forecast_month = c3.selectbox("Forecast month", range(1, 13), index=5)
        c4, c5, c6, c7 = st.columns(4)
        current = c4.number_input("Traffic in current hour", 0, 100000, 4500)
        lag1 = c5.number_input("Traffic 1 hour ago", 0, 100000, 4200)
        lag24 = c6.number_input("Traffic 24 hours ago", 0, 100000, 3900)
        lag168 = c7.number_input("Traffic 7 days ago", 0, 100000, 4100)
        submitted = st.form_submit_button("Predict next-hour traffic", type="primary", use_container_width=True)
    if submitted:
        payload = {
            "forecast_hour": forecast_hour, "forecast_day_of_week": forecast_day,
            "forecast_month": forecast_month, "traffic_current": current,
            "traffic_1h_ago": lag1, "traffic_24h_ago": lag24, "traffic_168h_ago": lag168,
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
                c.metric("Selected model", result["model_name"])
        except requests.RequestException as exc:
            st.error(f"Prediction request failed: {exc}")

with model_tab:
    st.subheader("Chronological holdout evaluation")
    st.caption(f'Best model: {metrics["best_model"]} · Train/test: {metrics["train_rows"]:,} / {metrics["test_rows"]:,}')
    comparison = pd.DataFrame(metrics["models"]).T.reset_index(names="model")
    st.dataframe(comparison.style.format({"mae": "{:.2f}", "rmse": "{:.2f}", "r2": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    fig = px.bar(comparison, x="model", y="mae", color="model",
                 title="Mean absolute error — lower is better",
                 labels={"model": "Model", "mae": "MAE (vehicles)"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("R² is a fit metric, not an accuracy percentage. Results are from a chronological historical holdout.")

with live_tab:
    st.subheader("Live traffic events · Road511")
    st.caption("Separate operational feed. Incidents and construction are not measured vehicle counts.")
    try:
        live_response = requests.get(f"{API_URL}/live/events", timeout=15)
        if live_response.status_code == 503:
            st.warning(live_response.json().get("detail", "Live feed is not configured."))
            st.code("export ROAD511_API_KEY='your_api_key'\nexport ROAD511_JURISDICTION='MN'")
        else:
            live_response.raise_for_status()
            live_payload = live_response.json()
            events = live_payload.get("data", [])
            st.success(f"Road511 connected · jurisdiction {live_payload.get('jurisdiction')} · {len(events)} active events returned")
            if events:
                event_frame = pd.json_normalize(events)
                preferred = [col for col in ["type", "severity", "title", "description", "road", "affected_roads", "start_time", "last_updated"] if col in event_frame.columns]
                st.dataframe(event_frame[preferred] if preferred else event_frame, use_container_width=True, hide_index=True)
            else:
                st.info("No active events were returned for this jurisdiction.")
            st.caption("Road511 Free plan documents a 15-minute data delay. Paid tiers document real-time delivery.")
    except requests.RequestException as exc:
        st.error(f"Could not retrieve the Road511 feed: {exc}")
    except ValueError:
        st.error("Road511 returned an unexpected response.")
    st.markdown("[Road511 API documentation](https://road511.com/reference.html) · [Official MnDOT traffic data products](https://www.dot.state.mn.us/traffic/data/data-products.html)")

st.caption(
    "Dataset: UCI Metro Interstate Traffic Volume (I-94, USA). "
    "Historical model output is not live traffic and is not representative of Kerala roads."
)
