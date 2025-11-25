# Telco Customer Churn Prediction App

Aplicación web desarrollada en Streamlit para predecir la deserción (Churn) de clientes de telecomunicaciones usando Machine Learning.

## Descripción 
Este proyecto utiliza el dataset **Telco Customer Churn** para entrenar dos modelos supervisados de clasificación:

- Regresión Logística
- K-Nearest Neighbors (KNN)

El objetivo es predecir si un cliente abandonará la empresa (Churn = Yes) o permanecerá (Churn = No).

Los modelos fueron entrenados, evaluados e implementados en una aplicación web funcional desarrollada con Streamlit.

## Estructura del repositorio
telco_app/
├── app.py
├── requirements.txt
├── modelos/
│ ├── logistic_model.pkl
│ ├── knn_model.pkl
│ └── scaler_telco.pkl


## Tecnologías utilizadas

- Python 3.13
- Streamlit
- Pandas
- Numpy
- Scikit-learn
- Joblib

## ¿Cómo ejecutar la aplicación?

1. Clonar o descargar este repositorio
2. Abrir una terminal dentro de la carpeta `telco_app`
3. Instalar las dependencias:

pip install -r requirements.txt
4. Ejecutar la aplicación:
streamlit run app.py
5. Abrir en el navegador:
http://localhost:8501


## Funcionalidades de la app

- Predicción de Churn mediante **Regresión Logística**
- Predicción de Churn mediante **KNN**
- Visualización de la probabilidad de abandono
- Interfaz amigable para ingresar datos del cliente

## Autores

Dani Bolaños Gomez y johan David Daza




