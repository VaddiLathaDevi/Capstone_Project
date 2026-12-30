import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load('diabetes_model.pkl')

st.title("Diabetes Prediction App")
st.write("Enter patient details to estimate diabetes probability.")

pregnancies = st.number_input("Pregnancies", min_value=0, value=0)
glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
bp = st.number_input("Blood Pressure", min_value=0.0, value=70.0)
skin = st.number_input("Skin Thickness", min_value=0.0, value=20.0)
insulin = st.number_input("Insulin", min_value=0.0, value=80.0)
bmi = st.number_input("BMI", min_value=0.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.5)
age = st.number_input("Age", min_value=1, value=30)

if st.button("Predict"):
    data = pd.DataFrame([{
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': bp,
        'SkinThickness': skin,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }])

    zero_cols = [
        'Glucose', 'BloodPressure',
        'SkinThickness', 'Insulin', 'BMI'
    ]
    data[zero_cols] = data[zero_cols].replace(0, np.nan)

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.write(f"Estimated diabetes probability: {probability:.2%}")

    if prediction == 1:
        st.warning("Model predicts diabetes (class 1).")
    else:
        st.success("Model predicts no diabetes (class 0).")

    st.caption("Educational prediction only. Not a medical diagnosis.")