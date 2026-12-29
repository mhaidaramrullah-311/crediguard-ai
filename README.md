# 🛡️ CrediGuard AI — Credit Card Default Risk Prediction

Aplikasi web berbasis *Artificial Intelligence* untuk memprediksi risiko gagal bayar (*default*) nasabah kartu kredit pada bulan berikutnya menggunakan perbandingan dua model: **Feedforward Neural Network (FNN)** dan **XGBoost Classifier**.

🌐 **Tautan Demo Langsung:** [Buka Aplikasi CrediGuard AI di Streamlit Cloud](https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/)
## 6. Tautan Demo Langsung

Aplikasi dapat diakses secara publik melalui Streamlit Community Cloud pada tautan berikut:
* **Live App:** [https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/](https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/)

## 1. Deskripsi Proyek

### Latar Belakang
Risiko kredit macet (*credit card default*) merupakan salah satu tantangan terbesar di sektor perbankan dan ekonomi. Evaluasi profil nasabah secara manual memakan waktu dan berisiko meloloskan nasabah dengan potensi gagal bayar tinggi.

### Tujuan Pengembangan
* Membangun sistem prediksi risiko gagal bayar kartu kredit berbasis *Machine Learning* dan *Deep Learning*.
* Membandingkan kinerja model **Feedforward Neural Network (FNN)** (sebelum dan sesudah *fine-tuning*) dengan **XGBoost Classifier** pada data tabular berskala besar.
* Menyediakan antarmuka web interaktif menggunakan **Streamlit** yang dapat digunakan analis kredit untuk melakukan simulasi profil nasabah secara *real-time*.

### Informasi Dataset
* **Nama Dataset:** *Default of Credit Card Clients Dataset* (`UCI_Credit_Card.csv`)
* **Sumber Dataset:**
  * Kaggle: [Default of Credit Card Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
  * Sumber Asli: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
* **Ukuran Data:** 30.000 baris dan 25 kolom awal (23 fitur setelah menghapus kolom `ID` dan memisahkan target `default`).
* **Distribusi Target:** 77,88% Lancar (`0`) dan 22,12% Gagal Bayar (`1`).
* **Preprocessing:** Pembersihan kode kategori anomali pada `EDUCATION` (`0, 5, 6 → 4`) dan `MARRIAGE` (`0 → 3`), *Stratified Train-Test Split* 80:20 (24.000 latih / 6.000 uji), serta standarisasi fitur dengan `StandardScaler` (`scaler.pkl`).

---

## 2. Struktur Proyek

```text
crediguard-ai/
├── assets/                     # Grafik EDA, kurva training FNN, Confusion Matrix, ROC & Feature Importance
├── data/
│   └── UCI_Credit_Card.csv     # Dataset utama (30.000 baris)
├── models/
│   ├── fnn_model.keras         # Model Deep Learning FNN Tuned
│   ├── xgb_model.pkl           # Model XGBoost Tuned
│   ├── scaler.pkl              # StandardScaler terlatih
│   ├── feature_names.pkl       # Daftar urutan 23 fitur input
│   └── model_metrics.json      # Ringkasan metrik evaluasi & feature importance
├── notebooks/
│   └── training_model.ipynb    # Notebook EDA, preprocessing, training, & evaluasi
├── src/
│   └── app.py                  # Kode aplikasi web Streamlit
├── pyproject.toml              # Konfigurasi dependensi PDM
├── requirements.txt            # Daftar dependensi untuk Streamlit Cloud
└── README.md                   # Dokumentasi proyek