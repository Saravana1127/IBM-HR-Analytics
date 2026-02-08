import streamlit as st
import joblib
import numpy as np
import os

# -----------------------------
# FIXED ABSOLUTE MODEL PATH
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "best_attrition_model.pkl")

model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="HR Attrition Predictor")

st.title("🏢 HR Employee Attrition Prediction")

st.write("Enter employee details to predict attrition risk")

age = st.slider("Age", 18, 60, 30)
monthly_income = st.number_input("Monthly Income", 1000, 200000, 30000)
distance = st.slider("Distance From Home", 1, 30, 5)
job_level = st.slider("Job Level", 1, 5, 2)
work_life_balance = st.slider("Work Life Balance (1–4)", 1, 4, 3)
overtime = st.selectbox("OverTime", ["Yes", "No"])
overtime = 1 if overtime == "Yes" else 0

if st.button("Predict Attrition"):
    input_data = np.array([[age, distance, monthly_income, job_level, work_life_balance, overtime]])

    padded = np.pad(
        input_data,
        ((0, 0), (0, model.n_features_in_ - input_data.shape[1])),
        constant_values=0
    )

    prediction = model.predict(padded)[0]
    probability = model.predict_proba(padded)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Attrition ({probability*100:.2f}%)")
    else:
        st.success(f"✅ Low Risk of Attrition ({probability*100:.2f}%)")
