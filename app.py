
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("equipment_model.pkl")

st.set_page_config(
    page_title="Equipment Fault Prediction",
    page_icon="⚙️",
    layout="centered"
)

st.title("⚙️ Military Equipment Fault Prediction")

st.write(
    "Machine Learning Based Predictive Maintenance Demo"
)

st.info(
    "Educational prototype using simulated sensor data."
)

st.subheader("Enter Sensor Details")

temperature = st.number_input(
    "Temperature",
    min_value=0.0,
    max_value=150.0,
    value=45.0
)

vibration = st.number_input(
    "Vibration",
    min_value=0.0,
    max_value=15.0,
    value=2.0
)

pressure = st.number_input(
    "Pressure",
    min_value=0.0,
    max_value=150.0,
    value=50.0
)

operating_hours = st.number_input(
    "Operating Hours",
    min_value=0.0,
    max_value=10000.0,
    value=1000.0
)

if st.button("Predict Equipment Status"):

    sample = pd.DataFrame([{
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure,
        "operating_hours": operating_hours
    }])

    result = model.predict(sample)

    if result[0] == 0:
        st.success("Status: NORMAL")
    else:
        st.warning("Status: NEEDS INSPECTION")

    st.write("Entered Sensor Values:")
    st.dataframe(sample)

st.caption("Academic ML Project | Simulated Dataset")
