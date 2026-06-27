import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("../models/heart_model.pkl")

# Page title
st.title("❤️ CardioNet - Heart Disease Prediction")
st.write("Enter patient details below and click Predict.")

# Input fields
age = st.number_input("Age", min_value=20, max_value=100, value=50)

sex = st.selectbox(
    "Gender",
    options=[0, 1],
    format_func=lambda x: "Female" if x == 0 else "Male"
)

cp = st.slider("Chest Pain Type (0-3)", 0, 3, 0)

trestbps = st.number_input(
    "Resting Blood Pressure",
    min_value=80,
    max_value=250,
    value=120
)

chol = st.number_input(
    "Cholesterol",
    min_value=100,
    max_value=600,
    value=200
)

fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    options=[0, 1]
)

restecg = st.slider("Rest ECG Result (0-2)", 0, 2, 0)

thalach = st.number_input(
    "Maximum Heart Rate",
    min_value=60,
    max_value=220,
    value=150
)

exang = st.selectbox(
    "Exercise Induced Angina",
    options=[0, 1]
)

oldpeak = st.number_input(
    "ST Depression",
    min_value=0.0,
    max_value=10.0,
    value=1.0
)

slope = st.slider("Slope", 0, 2, 1)

ca = st.slider("Number of Major Vessels", 0, 4, 0)

thal = st.slider("Thal", 0, 3, 2)

# Prediction button
if st.button("Predict"):

    patient = pd.DataFrame(
        [[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]],
        columns=[
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
            "ca",
            "thal"
        ]
    )

    prediction = model.predict(patient)
    probability = model.predict_proba(patient)

    risk_percentage = probability[0][1] * 100

    if prediction[0] == 1:
        st.error(
            f"⚠️ High Risk of Heart Disease Detected\n"
            f"Risk Probability: {risk_percentage:.2f}%"
        )
    else:
        st.success(
            f"✅ Low Risk of Heart Disease\n"
            f"Risk Probability: {risk_percentage:.2f}%"
        )