import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import joblib
from sklearn.decomposition import PCA

st.set_page_config(page_title="Segmentación Bancaria", layout="wide")

st.title("🏦 Dashboard de Segmentación Bancaria")

st.markdown("Segmentación de clientes usando Machine Learning")

# --- Cargar datos ---
df = pd.read_csv("../data/bank_clustered.csv")

# --- Cargar scaler para PCA ---
scaler = joblib.load("../model/scaler.pkl")

features = ["age", "balance", "campaign", "previous"]

X_scaled = scaler.transform(df[features])

# --- PCA ---
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df["pca1"] = X_pca[:, 0]
df["pca2"] = X_pca[:, 1]

# --- Layout ---
col1, col2 = st.columns(2)

# =========================
# 📊 GRAFICA PCA
# =========================
with col1:
    st.subheader("📊 Visualización de Clusters (PCA)")

    fig = px.scatter(
        df,
        x="pca1",
        y="pca2",
        color=df["cluster"].astype(str),
        title="Clusters de clientes",
        opacity=0.6
    )

    st.plotly_chart(fig, use_container_width=True)

# =========================
# 📊 DISTRIBUCIÓN
# =========================
with col2:
    st.subheader("📊 Distribución de clusters")

    fig2 = px.histogram(df, x="cluster", color="cluster")
    st.plotly_chart(fig2, use_container_width=True)

# =========================
# 🔍 SIMULADOR
# =========================
st.subheader("🔍 Simulador de cliente")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Edad", 18, 90, 30)
    balance = st.slider("Balance", -5000, 50000, 1000)

with col2:
    campaign = st.slider("Número de contactos", 1, 50, 2)
    previous = st.slider("Contactos previos", 0, 20, 0)

# =========================
# 🎯 PREDICCIÓN + VISUALIZACIÓN
# =========================
if st.button("Segmentar cliente"):

    url = "http://127.0.0.1:8000/predict"

    data = {
        "age": age,
        "balance": balance,
        "campaign": campaign,
        "previous": previous
    }

    try:
        response = requests.post(url, json=data)

        if response.status_code == 200:
            cluster = response.json()["cluster"]

            st.success(f"Cluster asignado: {cluster}")

            # --- Interpretación ---
            if cluster == 0:
                st.info("🔴 Cliente saturado de campañas")
            elif cluster == 1:
                st.info("💰 Cliente de alto valor")
            elif cluster == 2:
                st.info("🔵 Cliente conservador")
            elif cluster == 3:
                st.info("🟢 Cliente joven promedio")
            elif cluster == 4:
                st.info("📞 Cliente altamente interactivo")

            # =========================
            # 📍 MOSTRAR CLIENTE EN PCA
            # =========================

            import numpy as np

            user_data = np.array([[age, balance, campaign, previous]])
            user_scaled = scaler.transform(user_data)
            user_pca = pca.transform(user_scaled)

            df_user = pd.DataFrame({
                "pca1": [user_pca[0][0]],
                "pca2": [user_pca[0][1]],
                "cluster": [str(cluster)]
            })

            fig = px.scatter(
                df,
                x="pca1",
                y="pca2",
                color=df["cluster"].astype(str),
                opacity=0.5
            )

            fig.add_scatter(
                x=df_user["pca1"],
                y=df_user["pca2"],
                mode="markers",
                marker=dict(size=20, color="black"),
                name="Cliente nuevo"
            )

            st.subheader("📍 Ubicación del cliente en clusters")
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.error("Error en la API")

    except Exception as e:
        st.error(f"No se pudo conectar con la API: {e}")