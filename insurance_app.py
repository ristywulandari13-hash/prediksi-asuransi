import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Prediksi Biaya Asuransi", page_icon="🏥", layout="centered")

# 1. Memuat model dengan caching dan penanganan error file tidak ditemukan
@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

st.title("🏥 Prediksi Biaya Asuransi Medis")
st.write("Masukkan profil tertanggung untuk memprediksi estimasi biaya asuransi medis tahunan.")

# Informasi singkat tentang model (Poin 3c)
with st.expander("ℹ️ Informasi Model & Metrik Evaluasi", expanded=False):
    st.markdown("""
    - **Dataset:** Medical Cost Personal Dataset (`insurance.csv`, 1.338 data, 6 fitur)
    - **Algoritma:** Gradient Boosting Regressor + ColumnTransformer (`StandardScaler` & `OneHotEncoder`)
    - **Metrik Evaluasi Data Uji:**
      - **MAE:** `$2,404.90`
      - **RMSE:** `$4,328.15`
      - **R² Score:** `0.8793`
    """)

# Coba muat file model
try:
    model = load_model("model_insurance_pipeline.pkl")
except FileNotFoundError:
    st.error("❌ Error: File model 'model_insurance_pipeline.pkl' tidak ditemukan di direktori aplikasi.")
    st.stop()
except Exception as e:
    st.error(f"❌ Terjadi kesalahan saat memuat model: {e}")
    st.stop()

# 2. Form 6 Input (Kombinasi Numerik & Kategorikal: selectbox dan radio)
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (Tahun)", min_value=0, max_value=120, value=25, step=1)
    bmi = st.number_input("Indeks Massa Tubuh (BMI)", min_value=0.0, max_value=80.0, value=22.0, step=0.1)
    children = st.number_input("Jumlah Anak / Tanggungan", min_value=0, max_value=15, value=0, step=1)

with col2:
    sex = st.radio("Jenis Kelamin", options=["female", "male"], horizontal=True)
    smoker = st.radio("Status Perokok", options=["no", "yes"], horizontal=True)
    region = st.selectbox(
        "Wilayah Tempat Tinggal",
        options=["southeast", "southwest", "northwest", "northeast"]
    )

# 3. Tombol Prediksi, Validasi Input, & Penanganan Error Prediksi
if st.button("Prediksi Biaya Asuransi", type="primary"):
    # Validasi logis input
    if age < 18 or age > 100:
        st.error("❌ Input tidak valid: Usia tertanggung asuransi harus berada di antara 18 hingga 100 tahun.")
    elif bmi < 10.0 or bmi > 65.0:
        st.error("❌ Input tidak valid: Nilai BMI harus berada di antara 10.0 hingga 65.0.")
    else:
        if bmi >= 30.0:
            st.warning("⚠️ Peringatan: Nilai BMI berada pada kategori obesitas (≥ 30.0) yang berpotensi meningkatkan premi.")
        if smoker == "yes":
            st.warning("⚠️ Peringatan: Status perokok aktif meningkatkan risiko kesehatan dan estimasi biaya secara signifikan.")

        try:
            input_df = pd.DataFrame([{
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker,
                "region": region
            }])

            prediksi = float(model.predict(input_df)[0])

            st.subheader("Hasil Prediksi")
            st.metric(label="Estimasi Biaya Asuransi Tahunan", value=f"${prediksi:,.2f}")

            if prediksi < 10000:
                st.success("Kategori Biaya: **Rendah** (Di bawah rata-rata dataset)")
            elif prediksi <= 25000:
                st.info("Kategori Biaya: **Menengah** (Sekitar rata-rata dataset)")
            else:
                st.warning("Kategori Biaya: **Tinggi** (Jauh di atas rata-rata dataset)")

            # Visualisasi perbandingan dengan rata-rata biaya dataset
            st.write("**Perbandingan Estimasi Biaya vs Rata-Rata Dataset ($13,270.42)**")
            chart_df = pd.DataFrame({
                "Kategori": ["Estimasi Anda", "Rata-rata Dataset"],
                "Biaya (USD)": [round(prediksi, 2), 13270.42]
            }).set_index("Kategori")
            st.bar_chart(chart_df)

        except Exception as e:
            st.error(f"❌ Kegagalan saat melakukan prediksi: {e}")