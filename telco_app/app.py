import streamlit as st
import pandas as pd
import numpy as np
import joblib

# CONFIG
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# MODELOS
logistic_model = joblib.load("modelos/logistic_model.pkl")
knn_model = joblib.load("modelos/knn_model.pkl")
scaler = joblib.load("modelos/scaler_telco.pkl")

columnas = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
       'gender_Male', 'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes',
       'MultipleLines_No phone service', 'MultipleLines_Yes',
       'InternetService_Fiber optic', 'InternetService_No',
       'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
       'OnlineBackup_No internet service', 'OnlineBackup_Yes',
       'DeviceProtection_No internet service', 'DeviceProtection_Yes',
       'TechSupport_No internet service', 'TechSupport_Yes',
       'StreamingTV_No internet service', 'StreamingTV_Yes',
       'StreamingMovies_No internet service', 'StreamingMovies_Yes',
       'Contract_One year', 'Contract_Two year', 
       'PaperlessBilling_Yes',
       'PaymentMethod_Credit card (automatic)',
       'PaymentMethod_Electronic check',
       'PaymentMethod_Mailed check']

# TÍTULO
st.markdown("## 📊 Telco Customer Churn Prediction")
st.markdown("Sistema inteligente para predecir si un cliente abandonará la empresa")

modelo = st.sidebar.selectbox("Modelo a utilizar:", ["Regresión Logística", "KNN"])

# FORMULARIO
st.markdown("### 🧾 Datos del Cliente")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.slider("Meses de permanencia", 0, 72, 12)
    monthly_charges = st.slider("Cargos mensuales", 0, 200, 70)
    total_charges = st.slider("Cargos totales", 0, 10000, 2000)

with col2:
    senior = st.selectbox("Adulto mayor", ["No", "Sí"])
    partner = st.selectbox("Tiene pareja", ["No", "Sí"])
    dependents = st.selectbox("Tiene dependientes", ["No", "Sí"])

with col3:
    internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contrato", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Método de pago", [
        "Credit card (automatic)", 
        "Electronic check", 
        "Mailed check"
    ])

# CONVERTIR
df = pd.DataFrame(0, index=[0], columns=columnas)

df["SeniorCitizen"] = 1 if senior == "Sí" else 0
df["tenure"] = tenure
df["MonthlyCharges"] = monthly_charges
df["TotalCharges"] = total_charges
df["Partner_Yes"] = 1 if partner == "Sí" else 0
df["Dependents_Yes"] = 1 if dependents == "Sí" else 0

if internet == "Fiber optic":
    df["InternetService_Fiber optic"] = 1
elif internet == "No":
    df["InternetService_No"] = 1

if contract == "One year":
    df["Contract_One year"] = 1
elif contract == "Two year":
    df["Contract_Two year"] = 1

if payment == "Credit card (automatic)":
    df["PaymentMethod_Credit card (automatic)"] = 1
elif payment == "Electronic check":
    df["PaymentMethod_Electronic check"] = 1
else:
    df["PaymentMethod_Mailed check"] = 1

# ESCALAR
data_scaled = scaler.transform(df)

if st.button("🔍 Predecir abandono"):

    if modelo == "Regresión Logística":
        pred = logistic_model.predict(data_scaled)[0]
        prob = logistic_model.predict_proba(data_scaled)[0][1]
    else:
        pred = knn_model.predict(data_scaled)[0]
        prob = None

    st.markdown("---")

    if pred == 1:
        st.error("❌ El cliente ABANDONARÁ la empresa (Churn = Sí)")
    else:
        st.success("✅ El cliente PERMANECERÁ en la empresa (Churn = No)")

    if prob:
        st.metric("Probabilidad de abandono", f"{prob*100:.2f}%")

    st.markdown("---")

    st.subheader("💡 Recomendación:")
    if pred == 1:
        st.write("Ofrecer descuentos, beneficios adicionales y contacto personalizado.")
    else:
        st.write("Mantener beneficios, ofrecer promociones de fidelización.")
