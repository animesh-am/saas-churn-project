import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.title("SaaS Customer Churn Predictor")

with st.form("churn_form"):
    plan = st.selectbox("Plan", ["starter", "growth", "enterprise"])
    country = st.selectbox("Country", ["US","IN","UK","DE","BR","CA","AU"])
    org_size = st.selectbox("Org Size", ["solo","small","medium","large"])

    monthly_price = st.number_input("Monthly Price", 0.0, 1000.0, 30.0)
    total_events = st.number_input("Total Events", 0, 10000, 200)
    events_last_7d = st.number_input("Events (last 7 days)", 0, 500, 5)
    events_last_30d = st.number_input("Events (last 30 days)", 0, 2000, 20)
    events_last_90d = st.number_input("Events (last 90 days)", 0, 5000, 80)
    days_since_last_event = st.number_input("Days Since Last Event", 0, 365, 5)
    avg_session_length = st.number_input("Avg Session Length (min)", 0.0, 300.0, 15.0)
    payment_failures_90d = st.number_input("Payment Failures (90d)", 0, 10, 0)
    days_since_last_payment = st.number_input("Days Since Last Payment", 0, 365, 30)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    payload = {
        "plan": plan,
        "country": country,
        "org_size": org_size,
        "monthly_price": monthly_price,
        "total_events": total_events,
        "events_last_7d": events_last_7d,
        "events_last_30d": events_last_30d,
        "events_last_90d": events_last_90d,
        "days_since_last_event": days_since_last_event,
        "avg_session_length": avg_session_length,
        "payment_failures_90d": payment_failures_90d,
        "days_since_last_payment": days_since_last_payment,
    }

    response = requests.post(API_URL, json=payload).json()
    st.metric("Churn Probability", f"{response['churn_probability']:.2%}")
