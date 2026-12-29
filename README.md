# 🛡️ CrediGuard AI
### Prediksi Risiko Gagal Bayar Kartu Kredit Berbasis Deep Learning (FNN) & Gradient Boosting (XGBoost)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189AB4)](https://xgboost.readthedocs.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PDM](https://img.shields.io/badge/PDM-Package%20Manager-purple)](https://pdm-project.org/)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20ROC--AUC-0.7756-brightgreen" alt="Best ROC-AUC">
  <img src="https://img.shields.io/badge/Best%20F1--Score-0.5311-blue" alt="Best F1-Score">
  <img src="https://img.shields.io/badge/Models-3%20Konfigurasi-purple" alt="Three Models">
  <img src="https://img.shields.io/badge/Dataset-30.000%20Nasabah-8B5CF6" alt="30,000 records">
</div>

<div align="center">
  <h3>Deteksi dini risiko kredit untuk keputusan finansial yang lebih terukur.</h3>
  <p>Analisis · Prediksi · Mitigasi Risiko</p>
</div>

---

## 📋 Daftar Isi

- [Ringkasan Proyek](#-ringkasan-proyek)
- [Dataset](#-dataset)
- [Preprocessing Data](#-preprocessing-data)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Analisis Kesalahan dan Fitur](#-analisis-kesalahan-dan-fitur)
- [Fitur Utama Aplikasi](#-fitur-utama-aplikasi)
- [Instalasi](#-instalasi)
- [Cara Penggunaan](#-cara-penggunaan)
- [Demo Langsung](#-demo-langsung)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)
- [Referensi](#-referensi)
- [Pengembang dan Kontak](#-pengembang-dan-kontak)
- [Ringkasan Statistik](#-ringkasan-statistik)

---

## 🎯 Ringkasan Proyek

**CrediGuard AI** adalah aplikasi web interaktif berbasis *Machine Learning* dan *Deep Learning* yang dirancang untuk memprediksi probabilitas gagal bayar (*credit card default*) nasabah pada bulan berikutnya. Proyek ini membandingkan kinerja model jaringan saraf tiruan (**Feedforward Neural Network — Baseline & Tuned**) dengan model *ensemble* berbasis pohon keputusan (**XGBoost Tuned**) pada data tabular finansial yang tidak seimbang (*imbalanced data*).

Dalam industri perbankan, kegagalan mendeteksi nasabah berisiko (*False Negative*) menimbulkan kerugian finansial langsung berupa hilangnya pokok pinjaman. CrediGuard AI membantu analis kredit mengevaluasi profil nasabah secara cepat, membandingkan prediksi dua model secara *real-time*, serta menyesuaikan ambang batas (*decision threshold*) sesuai tingkat toleransi risiko bisnis.

### 🎓 Konteks Akademik

- **Pengembang:** M. Haidar Amrullah
- **NIM:** 202510370110311
- **Mata Kuliah:** Machine Learning
- **Institusi:** Universitas Muhammadiyah Malang
- **Jenis Proyek:** Ujian Akhir Praktikum (UAP)
- **Tema:** Keuangan & Manajemen Risiko (*FinTech*)
- **Tipe Data:** Tabular

### 🌟 Sorotan Proyek

- Perbandingan menyeluruh 3 konfigurasi model: **FNN Baseline**, **FNN Tuned (Keras/TensorFlow)**, dan **XGBoost Tuned**.
- Dataset riil perbankan berjumlah **30.000 nasabah** dengan **23 fitur** demografi, batas kredit, riwayat pembayaran, tagihan, dan nominal cicilan.
- Penanganan ketidakseimbangan kelas (*imbalanced data* 77,88% vs. 22,12%) menggunakan *stratified split* dan pembobotan kelas (*class weighting*).
- Model terbaik (**XGBoost Tuned**) meraih **ROC-AUC 0,7756**, **F1-Score 0,5311**, dan **Recall 49,59%** pada kelas Gagal Bayar.
- Antarmuka web interaktif berbasis **Streamlit** dengan preset profil demo, pengatur *threshold* dinamis, dan visualisasi evaluasi terintegrasi.
- Manajemen lingkungan modern dan reproduktif menggunakan **Python 3.12** dan **PDM**.

> **Catatan:** CrediGuard AI adalah prototipe sistem pendukung keputusan (*decision support system*) untuk keperluan akademik dan simulasi analisis risiko, bukan pengganti kebijakan *underwriting* resmi lembaga keuangan.

---

## 📊 Dataset

### Informasi Dataset

| Atribut | Deskripsi |
|---|---|
| Nama Dataset | Default of Credit Card Clients (UCI Credit Card Default) |
| Sumber | UCI Machine Learning Repository / Kaggle |
| Jumlah Sampel | 30.000 baris nasabah |
| Jumlah Fitur Input | 23 fitur (demografi, limit kredit, riwayat 6 bulan) |
| Variabel Target | `default.payment.next.month` (`0` = Lancar, `1` = Gagal Bayar) |
| Distribusi Kelas | Tidak Seimbang (*Imbalanced* — 77,88% vs. 22,12%) |
| Pembagian Data | *Stratified Split* 80% Latih (24.000) / 20% Uji (6.000) |

### Distribusi Kelas dan Pembagian Data

| Kategori Target | Data Latih (80%) | Data Uji (20%) | Total | Proporsi |
|---|---:|---:|---:|---:|
| `0` — Lancar (*No Default*) | 18.691 | 4.673 | 23.364 | 77,88% |
| `1` — Gagal Bayar (*Default*) | 5.309 | 1.327 | 6.636 | 22,12% |
| **Total** | **24.000** | **6.000** | **30.000** | **100,00%** |

### 📈 Visualisasi Proporsi Data

```text
Pembagian Dataset:
Training (80%)   ████████████████████████████████  24.000
Testing  (20%)   ████████                           6.000

Distribusi Target:
Lancar      (0)  ███████████████████████████████   77,88% (23.364)
Gagal Bayar (1)  █████████                         22,12% (6.636)
```

### ⚖️ Implikasi Ketidakseimbangan Kelas

Karena proporsi kelas **Lancar** jauh lebih dominan (hampir 4:1 terhadap kelas **Gagal Bayar**), metrik **Accuracy** saja dapat menyesatkan (*accuracy paradox*). Oleh karena itu, evaluasi utama difokuskan pada **Recall (kelas Gagal Bayar)**, **F1-Score**, dan **ROC-AUC** untuk mengukur kemampuan model menangkap nasabah berisiko tinggi secara akurat.

---

## ⚙️ Preprocessing Data

Seluruh model menggunakan tahapan *preprocessing* dan himpunan data uji yang identik agar perbandingan performa berlangsung adil dan reproduktif.

```text
UCI Credit Card Default Dataset (30.000 baris, 23 fitur)
    ↓
Exploratory Data Analysis (EDA) & Pemeriksaan Anomali
    ↓
Pembersihan Kategori Anomali (EDUCATION & MARRIAGE)
    ↓
Stratified Train-Test Split (80% Latih / 20% Uji, stratify=y)
    ↓
StandardScaler (fit_transform hanya pada X_train → transform pada X_test)
    ↓
Penyimpanan Artefak (scaler.pkl & feature_names.pkl)
    ↓
Pelatihan Model & Evaluasi pada Data Uji (6.000 sampel)
```

### Rincian Tahapan Preprocessing

1. **Penghapusan Kolom Non-Prediktif:** Menghapus kolom `ID` yang tidak memiliki nilai prediktif.
2. **Pembersihan Kategori Anomali:**
   - Pada fitur `EDUCATION`, kode tidak terdokumentasi (`0`, `5`, `6`) digabungkan ke kategori `4` (*Lainnya*).
   - Pada fitur `MARRIAGE`, kode anomali (`0`) digabungkan ke kategori `3` (*Lainnya*).
3. **Pencegahan *Data Leakage*:** Pembagian *stratified split* dilakukan terlebih dahulu sebelum penskalaan. `StandardScaler` hanya di-*fit* pada `X_train` (24.000 data) dan digunakan untuk mentransformasi `X_test` (6.000 data) agar statistik data uji tidak bocor ke proses pelatihan.
4. **Konsistensi Urutan Fitur saat Produksi:** Daftar urutan kolom fitur disimpan ke `models/feature_names.pkl` dan objek penskala ke `models/scaler.pkl`, sehingga input pengguna dari aplikasi Streamlit dijamin selalu selaras dengan format saat pelatihan.

---

## 🏗️ Arsitektur Model

### 1️⃣ FNN Baseline (Feedforward Neural Network)

Model jaringan saraf tiruan dasar yang dilatih menggunakan *Keras/TensorFlow* tanpa teknik regularisasi intensif maupun penyesuaian bobot kelas (*class weight*). Model ini berfungsi sebagai tolok ukur (*baseline*) untuk melihat dampak *accuracy paradox* pada data tidak seimbang.

- **Fungsi Aktivasi Output:** Sigmoid (klasifikasi biner)
- **Fungsi Loss:** Binary Crossentropy
- **Hasil Utama:** Akurasi tinggi (**81,78%**), tetapi *Recall* kelas Gagal Bayar sangat rendah (**34,74%**), sehingga sebagian besar nasabah gagal bayar lolos tak terdeteksi.

---

### 2️⃣ FNN Tuned (Deep Learning — Keras/TensorFlow)

Versi perbaikan dari FNN yang dirancang untuk mengatasi *overfitting* dan meningkatkan sensitivitas deteksi terhadap kelas minoritas (Gagal Bayar).

```text
Input (23 Fitur Terstandarisasi)
    ↓
Dense Layers (Aktivasi ReLU + Regularisasi L2)
    ↓
BatchNormalization → Dropout (0.3 & 0.2)
    ↓
Output Layer: Dense(1, Sigmoid) → Probabilitas Gagal Bayar [0, 1]
```

**Strategi Tuning & Anti-Overfitting:**
- **BatchNormalization** untuk menstabilkan distribusi aktivasi antar *layer*.
- **Dropout (0,3 dan 0,2)** serta **Regularisasi L2** untuk mencegah ketergantungan berlebih pada neuron tertentu.
- **Class Weighting (`{0: 1.0, 1: 2.0}`)** untuk memberi penalti lebih besar saat model gagal mendeteksi kelas Gagal Bayar.
- **EarlyStopping (`restore_best_weights=True`)** untuk menghentikan pelatihan otomatis sebelum *validation loss* meningkat.
- **Dampak Tuning:** *Recall* melonjak **+12,28%** (dari **34,74%** menjadi **47,02%**) dan *F1-Score* meningkat dari **0,4576** menjadi **0,5168**.

---

### 3️⃣ XGBoost Tuned (Extreme Gradient Boosting) — Model Terbaik

Algoritma *gradient boosted decision trees* yang sangat efektif menangkap interaksi non-linear antar fitur tabular seperti hubungan antara keterlambatan pembayaran bulan terakhir, rasio pemakaian limit, dan pola pelunasan tagihan.

- **Keunggulan pada Data Tabular:** Mampu memodelkan batas keputusan non-linear secara langsung dan menyediakan interpretabilitas bobot fitur (*Feature Importance*).
- **Penanganan Imbalance:** Penyesuaian bobot kelas positif (*scale_pos_weight*) dan penyetelan *hyperparameter* kedalaman pohon serta laju pembelajaran.
- **Hasil Utama:** Unggul pada seluruh metrik kunci risiko kredit dengan **ROC-AUC 0,7756**, **F1-Score 0,5311**, **Recall 49,59%**, dan **Accuracy 80,63%**.

---

## 📈 Perbandingan Performa

### 🏆 Evaluasi Keseluruhan pada Data Uji (6.000 Sampel)

| Model | Accuracy | Precision (Gagal Bayar) | Recall (Gagal Bayar) | F1-Score | Status Pemilihan |
|---|---:|---:|---:|---:|---|
| FNN Baseline | **81,78%** | **67,02%** | 34,74% | 0,4576 | Tolok ukur (*Recall* terlalu rendah) |
| FNN Tuned (Keras) | 80,55% | 57,37% | 47,02% | 0,5168 | Model pembanding Deep Learning |
| **XGBoost Tuned** | 80,63% | 57,17% | **49,59%** | **0,5311** | **Model Terbaik (ROC-AUC: 0,7756)** |

### 📊 Perbandingan Visual Recall & F1-Score (Kelas Gagal Bayar)

```text
Recall (Kemampuan Mendeteksi Nasabah Gagal Bayar):
XGBoost Tuned  █████████████████████████            49,59%
FNN Tuned      ████████████████████████             47,02%
FNN Baseline   █████████████████                    34,74%

F1-Score (Keseimbangan Precision & Recall):
XGBoost Tuned  ███████████████████████████          0,5311
FNN Tuned      ██████████████████████████           0,5168
FNN Baseline   ███████████████████████              0,4576
```

### 🖼️ Visualisasi Eksplorasi, Pelatihan & Evaluasi

<details open>
<summary><strong>1. Eksplorasi Data (EDA Overview)</strong></summary>

Distribusi target *imbalanced* (77,88% Lancar vs. 22,12% Gagal Bayar), profil demografi, serta pola keterlambatan pembayaran nasabah.

![Eksplorasi Data CrediGuard AI](assets/eda_overview.png)

</details>

<details open>
<summary><strong>2. Kurva Pelatihan FNN Tuned (Verifikasi Anti-Overfitting)</strong></summary>

Kurva *Validation Loss* bergerak selaras dengan *Train Loss* dan berhenti otomatis melalui `EarlyStopping(restore_best_weights=True)` sebelum terjadi *overfitting*.

![Kurva Pelatihan FNN Tuned](assets/fnn_training_history.png)

</details>

<details open>
<summary><strong>3. Perbandingan Confusion Matrix (6.000 Data Uji)</strong></summary>

Perbandingan langsung penurunan kesalahan *False Negative* (nasabah gagal bayar yang lolos tak terdeteksi) dari FNN Baseline ke FNN Tuned hingga XGBoost Tuned.

![Perbandingan Confusion Matrix](assets/confusion_matrix_comparison.png)

</details>

<details open>
<summary><strong>4. Kurva ROC-AUC & Feature Importance (XGBoost)</strong></summary>

Perbandingan daya pisah model melalui kurva ROC (XGBoost unggul di **0,7756**) dan dominasi fitur status pembayaran terakhir **`PAY_0` (41,59%)**.

![Kurva ROC dan Feature Importance](assets/model_analysis_charts.png)

</details>

---

## 🔍 Analisis Kesalahan dan Fitur

### Distribusi Prediksi pada 6.000 Data Uji

| Model | Benar Gagal Bayar (TP) | Lolos Tak Terdeteksi (FN) | Alarm Palsu (FP) | Benar Lancar (TN) |
|---|---:|---:|---:|---:|
| FNN Baseline | 461 | 866 | 227 | 4.446 |
| FNN Tuned | 624 | 703 | 464 | 4.209 |
| **XGBoost Tuned** | **658** | **669** | 493 | 4.180 |

- **Mengapa FNN Baseline tidak dipilih meski akurasinya tertinggi?**
  FNN Baseline meloloskan **866** nasabah gagal bayar (*False Negative*), artinya 65% potensi kredit macet tidak terdeteksi.
- **Nilai Bisnis XGBoost Tuned:**
  Dibandingkan FNN Baseline, **XGBoost Tuned** berhasil menyelamatkan **197 nasabah gagal bayar tambahan** agar terdeteksi lebih awal (menurunkan *False Negative* dari 866 menjadi 669) sambil tetap menjaga akurasi di atas 80% dan meraih *F1-Score* tertinggi (**0,5311**).

### 🔑 Fitur Paling Berpengaruh (Feature Importance — XGBoost)

1. **`PAY_0` (41,59%)** — Status pembayaran bulan terakhir merupakan indikator tunggal paling dominan dalam memprediksi potensi gagal bayar bulan berikutnya.
2. **`PAY_2` – `PAY_6`** — Konsistensi riwayat keterlambatan pada 2 hingga 6 bulan sebelumnya.
3. **`PAY_AMT2` & `PAY_AMT1`** — Besaran nominal pembayaran yang benar-benar disetorkan nasabah.
4. **`LIMIT_BAL`** — Besaran pagu/limit kredit yang mencerminkan kapasitas finansial awal nasabah.

### ⚠️ Keterbatasan Evaluasi

- Dataset berasal dari data historis kartu kredit di Taiwan (2005), sehingga penerapan langsung pada pasar modern memerlukan kalibrasi ulang (*retraining*) terhadap pola ekonomi terkini.
- Probabilitas keluaran model bersifat estimasi risiko berbasis pola historis dan tidak mempertimbangkan faktor eksternal mendadak (misalnya kehilangan pekerjaan atau kondisi makroekonomi).
- Pada ambang batas standar (`0,50`), sebagian kasus gagal bayar masih berada pada area abu-abu; oleh karena itu aplikasi menyediakan *slider* **Decision Threshold** agar analis dapat menurunkan ambang batas saat kebijakan bank lebih konservatif.

---

## 🎨 Fitur Utama Aplikasi

Aplikasi web **CrediGuard AI** dibangun dengan Streamlit dan dilengkapi `@st.cache_resource` agar pemuatan model `.keras` dan `.pkl` berjalan cepat dan efisien.

1. **Simulasi Prediksi Risiko Kredit (Real-Time)**
   - Input profil lengkap nasabah melalui *sidebar* dan formulir interaktif.
   - **Preset Profil Demo** (seperti *Nasabah Lancar* dan *Nasabah Menunggak*) untuk pengujian cepat saat presentasi maupun simulasi.
   - **Slider Decision Threshold** dinamis untuk menguji perubahan status risiko sesuai kebijakan bank.
   - **Perbandingan Prediksi 2 Model Sekaligus:** Menampilkan skor probabilitas dan klasifikasi dari **XGBoost Tuned** dan **FNN Tuned** secara berdampingan.
2. **Perbandingan & Analisis Model**
   - Tabel metrik performa lengkap 3 model, kurva pelatihan FNN anti-*overfitting*, *Confusion Matrix*, kurva ROC, dan grafik *Feature Importance*.
3. **Eksplorasi Data (EDA)**
   - Visualisasi distribusi target *imbalanced*, profil demografi nasabah, serta korelasi riwayat keterlambatan terhadap risiko gagal bayar.
4. **Dokumentasi & Arsitektur Teknis**
   - Ringkasan alur *pipeline*, spesifikasi model, dan informasi akademis proyek langsung di dalam aplikasi.

---

## 🚀 Instalasi

### Prasyarat

- **Python 3.12**
- **Git**
- **PDM** (direkomendasikan) atau **pip**

### Opsi A: Menggunakan PDM (Direkomendasikan)

```bash
git clone [https://github.com/mhaidaramrullah-311/crediguard-ai.git](https://github.com/mhaidaramrullah-311/crediguard-ai.git)
cd crediguard-ai
pdm install
pdm run streamlit run src/app.py
```

### Opsi B: Menggunakan Virtual Environment & pip (Windows PowerShell)

```powershell
git clone [https://github.com/mhaidaramrullah-311/crediguard-ai.git](https://github.com/mhaidaramrullah-311/crediguard-ai.git)
cd crediguard-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run src/app.py
```

Setelah server aktif, buka alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`).

---

## 💻 Cara Penggunaan

### Menggunakan Aplikasi Web

1. Buka aplikasi melalui tautan Streamlit Cloud atau `http://localhost:8501`.
2. Pilih **Preset Profil** di *sidebar* atau masukkan data nasabah secara manual (Limit Kredit, Demografi, Status Pembayaran `PAY_0`–`PAY_6`, Tagihan, dan Pembayaran).
3. Sesuaikan *slider* **Decision Threshold** bila ingin mengubah sensitivitas deteksi risiko.
4. Klik tombol **Analisis Risiko Kredit Sekarang** untuk melihat probabilitas gagal bayar dari **XGBoost Tuned** dan **FNN Tuned**.
5. Jelajahi tab **Perbandingan & Analisis Model** dan **Eksplorasi Data** untuk meninjau bukti evaluasi teknis.

### Contoh Prediksi via Python

```python
import joblib
import pandas as pd
import tensorflow as tf

# Memuat artefak preprocessing dan model terlatih
scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")
xgb_model = joblib.load("models/xgb_model.pkl")
fnn_model = tf.keras.models.load_model("models/fnn_model.keras")

# Menyusun data nasabah mengikuti urutan feature_names
# sample_input = pd.DataFrame([data_nasabah])[feature_names]
# X_scaled = scaler.transform(sample_input)

# Prediksi probabilitas gagal bayar
# prob_xgb = xgb_model.predict_proba(X_scaled)[0][1]
# prob_fnn = float(fnn_model.predict(X_scaled, verbose=0)[0][0])
```

---

## 🌐 Demo Langsung

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/)

- **Aplikasi Publik (Streamlit Cloud):** [Buka Aplikasi CrediGuard AI](https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/)
- **Aplikasi Lokal:** `http://localhost:8501`

---

## 📁 Struktur Proyek

```text
crediguard-ai/
│
├── assets/
│   ├── eda_overview.png                 # Visualisasi EDA & distribusi target
│   ├── fnn_training_history.png         # Kurva Train vs. Validation Loss & Accuracy
│   ├── confusion_matrix_comparison.png  # Perbandingan Confusion Matrix 3 model
│   └── model_analysis_charts.png        # Kurva ROC-AUC & Feature Importance XGBoost
│
├── data/
│   └── UCI_Credit_Card.csv              # Dataset UCI Credit Card Default (30.000 baris)
│
├── models/
│   ├── fnn_model.keras                  # Model Deep Learning FNN Tuned
│   ├── xgb_model.pkl                    # Model terbaik XGBoost Tuned
│   ├── scaler.pkl                       # StandardScaler ter-fit pada X_train
│   ├── feature_names.pkl                # Daftar urutan 23 kolom fitur
│   └── model_metrics.json               # Rekapitulasi metrik evaluasi model
│
├── notebooks/
│   └── training_model.ipynb             # Notebook EDA, preprocessing, training, & evaluasi
│
├── src/
│   └── app.py                           # Aplikasi web interaktif Streamlit
│
├── pyproject.toml                       # Konfigurasi proyek & dependensi PDM
├── pdm.lock                             # Lockfile versi paket PDM
├── requirements.txt                     # Daftar dependensi untuk Streamlit Cloud (UTF-8)
├── .gitignore                           # Pengecualian .venv/ dan file cache
└── README.md                            # Dokumentasi utama proyek
```

---

## 🛠️ Teknologi yang Digunakan

### Machine Learning & Deep Learning

![TensorFlow](https://img.shields.io/badge/TensorFlow-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-red?logo=keras&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

### Pengolahan Data & Visualisasi

![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Joblib](https://img.shields.io/badge/Joblib-Artifact%20Serialization-blue)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-6B8EAD)

### Deployment & Lingkungan Pengembangan

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PDM](https://img.shields.io/badge/PDM-Dependency%20Manager-purple)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-Version%20Control-181717?logo=github&logoColor=white)

---

## 🔮 Pengembangan Selanjutnya

1. **Explainable AI (SHAP Values):** Menampilkan kontribusi tiap fitur secara individual pada setiap prediksi nasabah agar analis kredit memahami alasan spesifik di balik skor risiko.
2. **Optimasi Threshold Berbasis Biaya Bisnis (*Cost-Sensitive Learning*):** Menentukan ambang batas optimal secara otomatis berdasarkan estimasi kerugian *False Negative* dibandingkan biaya penolakan *False Positive*.
3. **Eksperimen Penyeimbangan Data Lanjutan:** Membandingkan *class weighting* dengan teknik *resampling* seperti SMOTE-Tomek atau ADASYN serta algoritma *LightGBM* dan *CatBoost*.
4. **Prediksi Batch (Upload CSV):** Menambahkan fitur unggah file CSV di Streamlit agar analis dapat menilai ratusan profil nasabah sekaligus dan mengunduh laporan hasil penilaian.

---

## 📚 Referensi

- Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2), 2473–2480.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
- [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- [Dokumentasi TensorFlow / Keras](https://www.tensorflow.org/) · [Dokumentasi XGBoost](https://xgboost.readthedocs.io/) · [Dokumentasi Streamlit](https://docs.streamlit.io/)

---

## 👨‍💻 Pengembang dan Kontak

**M. Haidar Amrullah** — *Machine Learning & Web Application Developer*

- **NIM:** 202510370110311
- **Institusi:** Universitas Muhammadiyah Malang
- **Mata Kuliah:** Machine Learning (UAP)
- **GitHub:** [@mhaidaramrullah-311](https://github.com/mhaidaramrullah-311)
- **Repositori Proyek:** [crediguard-ai](https://github.com/mhaidaramrullah-311/crediguard-ai)
- **Demo Langsung:** [CrediGuard AI di Streamlit Cloud](https://crediguard-ai-4hcxhoz42788tgbmqquknw.streamlit.app/)

---

## 📌 Ringkasan Statistik

<div align="center">

| Metrik | Nilai |
|---|---|
| Model Terbaik | XGBoost Tuned |
| ROC-AUC Terbaik | 0,7756 (XGBoost Tuned) |
| F1-Score Terbaik | 0,5311 (XGBoost Tuned) |
| Recall Gagal Bayar Terbaik | 49,59% (XGBoost Tuned) |
| Kenaikan Recall FNN Setelah Tuning | +12,28% (34,74% → 47,02%) |
| Fitur Paling Dominan | `PAY_0` (41,59% bobot XGBoost) |
| Jumlah Model Dibandingkan | 3 (FNN Baseline, FNN Tuned, XGBoost Tuned) |
| Total Dataset | 30.000 nasabah (23 fitur) |
| Data Latih / Data Uji | 24.000 (80%) / 6.000 (20%) |

</div>

---

**Terakhir Diperbarui:** Desember 2026