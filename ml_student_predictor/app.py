import os
import streamlit as st
import joblib

import numpy as np

st.set_page_config(page_title="Student Predictor", layout="centered")

st.title("🎓 Student Marks & Result Predictor")

# Load models safely (works on Streamlit Cloud)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

lin_model = joblib.load(os.path.join(BASE_DIR, "linear_model.pkl"))
log_model = joblib.load(os.path.join(BASE_DIR, "logistic_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))


st.subheader("Enter Student Details")

hours = st.number_input("Study Hours", min_value=0.0, max_value=24.0, step=0.5)
sleep = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, step=0.5)

if st.button("Predict"):
    input_data = np.array([[hours, sleep]])
    input_scaled = scaler.transform(input_data)

    marks = lin_model.predict(input_scaled)[0]
    result = log_model.predict(input_scaled)[0]

    st.subheader(f"Predicted Marks: {marks:.2f}")

    if result == 1:
        st.success("Result: PASS")
    else:
        st.error("Result: FAIL")

