# 🏥 Aplikasi Prediksi Biaya Asuransi Medis

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi estimasi biaya asuransi kesehatan tahunan berdasarkan profil individu menggunakan model *Machine Learning* regresi.

## 📊 Keterangan Model & Dataset
- **Dataset:** Medical Cost Personal Dataset (`insurance.csv`) dengan 1.338 baris data dan 6 atribut input (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) serta target `charges`.
- **Preprocessing:** `ColumnTransformer` yang menggabungkan `StandardScaler` untuk fitur numerik dan `OneHotEncoder` untuk fitur kategorikal dalam satu `Pipeline`.
- **Algoritma:** `GradientBoostingRegressor(random_state=42)`
- **Performa Evaluasi (Data Uji 20%):**
  - **MAE:** `$2,404.90`
  - **RMSE:** `$4,328.15`
  - **R² Score:** `0.8793`

## 🚀 Cara Menjalankan Secara Lokal
1. Kloning repositori ini dan masuk ke direktori proyek:
   ```bash
   git clone [https://github.com/ristywulandari13-hash/prediksi-asuransi.git](https://github.com/ristywulandari13-hash/prediksi-asuransi.git)
   cd prediksi-asuransi