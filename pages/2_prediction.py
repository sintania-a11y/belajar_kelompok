import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ======= Konfigurasi Halaman =======
st.set_page_config(
    page_title="Prediksi Pengeluaran Pelanggan",
    page_icon="💡",
    layout="wide"
)

st.title("💡 Prediksi Pengeluaran Tahunan Pelanggan E-Commerce")
st.write("Masukkan data pelanggan untuk mendapatkan estimasi Yearly Amount Spent.")

# ======= Load Model dan Scaler =======
BASE_DIR = Path(__file__).resolve().parent.parent

@st.cache_resource
def load_model_and_scaler():
    model = joblib.load(BASE_DIR / "model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    return model, scaler

model, scaler = load_model_and_scaler()

# ======= Form Input =======
st.subheader("Input Data Pelanggan")

col1, col2 = st.columns(2)

with col1:
    avg_session = st.number_input(
        "Avg. Session Length",
        min_value=0.0,
        value=33.0
    )

    time_app = st.number_input(
        "Time on App",
        min_value=0.0,
        value=12.0
    )

with col2:
    time_website = st.number_input(
        "Time on Website",
        min_value=0.1,
        value=37.0
    )

    membership = st.number_input(
        "Length of Membership",
        min_value=0.0,
        value=4.0
    )

# ======= Prediksi =======
if st.button("Prediksi"):
    input_data = pd.DataFrame({
        "Avg. Session Length": [avg_session],
        "Time on App": [time_app],
        "Time on Website": [time_website],
        "Length of Membership": [membership]
    })

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    st.success(f"Prediksi Yearly Amount Spent: ${prediction[0]:.2f}")
    st.write("Data yang digunakan untuk prediksi:")
    st.dataframe(input_data)