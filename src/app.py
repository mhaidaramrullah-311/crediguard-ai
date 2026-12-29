import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ==========================================
# Konfigurasi Halaman & Path Direktori
# ==========================================
st.set_page_config(
    page_title="CrediGuard AI — Credit Default Risk Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

# ==========================================
# Label Mapping untuk Input Pengguna
# ==========================================
SEX_LABELS = {1: "Laki-laki", 2: "Perempuan"}
EDU_LABELS = {
    1: "Pascasarjana (S2/S3)",
    2: "Sarjana (S1)",
    3: "SMA / Sederajat",
    4: "Lainnya",
}
MARRIAGE_LABELS = {1: "Menikah", 2: "Lajang", 3: "Lainnya"}
PAY_STATUS_OPTIONS = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
PAY_STATUS_LABELS = {
    -2: "-2 (Tidak ada pemakaian)",
    -1: "-1 (Lunas tepat waktu)",
    0: "0 (Pembayaran normal / revolving)",
    1: "1 (Terlambat 1 bulan)",
    2: "2 (Terlambat 2 bulan)",
    3: "3 (Terlambat 3 bulan)",
    4: "4 (Terlambat 4 bulan)",
    5: "5 (Terlambat 5 bulan)",
    6: "6 (Terlambat 6 bulan)",
    7: "7 (Terlambat 7 bulan)",
    8: "8 (Terlambat ≥ 8 bulan)",
}

# Preset profil nasabah untuk mempermudah pengujian cepat / demo
PRESETS = {
    "Nasabah Lancar (Risiko Rendah)": {
        "LIMIT_BAL": 250000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
        "PAY_0": -1, "PAY_2": -1, "PAY_3": 0, "PAY_4": 0, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 18000, "BILL_AMT2": 16500, "BILL_AMT3": 19000,
        "BILL_AMT4": 15000, "BILL_AMT5": 14000, "BILL_AMT6": 12000,
        "PAY_AMT1": 18000, "PAY_AMT2": 16500, "PAY_AMT3": 10000,
        "PAY_AMT4": 15000, "PAY_AMT5": 14000, "PAY_AMT6": 12000,
    },
    "Nasabah Menunggak (Risiko Tinggi)": {
        "LIMIT_BAL": 30000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 26,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": 2, "PAY_4": 1, "PAY_5": 2, "PAY_6": 2,
        "BILL_AMT1": 29500, "BILL_AMT2": 28800, "BILL_AMT3": 28200,
        "BILL_AMT4": 27500, "BILL_AMT5": 26900, "BILL_AMT6": 26000,
        "PAY_AMT1": 0, "PAY_AMT2": 500, "PAY_AMT3": 0,
        "PAY_AMT4": 1000, "PAY_AMT5": 0, "PAY_AMT6": 500,
    },
    "Profil Moderat (Batas Risiko)": {
        "LIMIT_BAL": 80000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 41,
        "PAY_0": 1, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 52000, "BILL_AMT2": 49000, "BILL_AMT3": 47000,
        "BILL_AMT4": 45000, "BILL_AMT5": 43000, "BILL_AMT6": 40000,
        "PAY_AMT1": 2000, "PAY_AMT2": 2500, "PAY_AMT3": 2000,
        "PAY_AMT4": 2000, "PAY_AMT5": 2000, "PAY_AMT6": 2000,
    },
}


# ==========================================
# Memuat Artefak Model & Metrik (Cached)
# ==========================================
@st.cache_resource(show_spinner="Memuat model FNN, XGBoost, dan scaler...")
def load_artifacts():
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
    xgb_model = joblib.load(MODELS_DIR / "xgb_model.pkl")
    fnn_model = tf.keras.models.load_model(MODELS_DIR / "fnn_model.keras")
    with open(MODELS_DIR / "model_metrics.json", "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    return scaler, feature_names, xgb_model, fnn_model, metrics_data


def init_session_state():
    default_profile = PRESETS["Nasabah Lancar (Risiko Rendah)"]
    for k, v in default_profile.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset():
    selected = st.session_state.get("selected_preset")
    if selected in PRESETS:
        for k, v in PRESETS[selected].items():
            st.session_state[k] = v


def risk_category(prob: float, threshold: float):
    if prob >= max(threshold + 0.15, 0.70):
        return "Risiko Sangat Tinggi (Gagal Bayar)", "error", "Tolak kenaikan limit / lakukan penagihan preventif dan restrukturisasi cicilan."
    if prob >= threshold:
        return "Berisiko Gagal Bayar", "warning", "Perlu tinjauan manual analis kredit serta pengingat pembayaran sebelum jatuh tempo."
    if prob >= threshold - 0.15:
        return "Risiko Menengah (Waspada)", "info", "Pantau rasio pemakaian limit dan riwayat pembayaran bulan berikutnya."
    return "Lancar (Risiko Rendah)", "success", "Profil kredit sehat; nasabah layak dipertahankan atau ditawarkan program loyalitas."


def show_prediction_card(title: str, prob: float, threshold: float):
    label, status, advice = risk_category(prob, threshold)
    pred_text = "GAGAL BAYAR (1)" if prob >= threshold else "LANCAR (0)"
    st.markdown(f"#### {title}")
    st.metric(label="Probabilitas Gagal Bayar", value=f"{prob * 100:.2f}%", delta=pred_text, delta_color="inverse" if prob >= threshold else "normal")
    st.progress(min(max(prob, 0.0), 1.0))
    getattr(st, status)(f"**Status:** {label}\n\n**Rekomendasi:** {advice}")


# ==========================================
# Inisialisasi Aplikasi
# ==========================================
init_session_state()

try:
    scaler, feature_names, xgb_model, fnn_model, metrics_data = load_artifacts()
except Exception as e:
    st.error(f"Gagal memuat file model dari folder `models/`: {e}")
    st.stop()

# ==========================================
# Sidebar — Pengaturan Model & Preset Demo
# ==========================================
with st.sidebar:
    st.title("🛡️ CrediGuard AI")
    st.caption("Sistem Prediksi Risiko Gagal Bayar Kartu Kredit")
    st.divider()

    model_choice = st.selectbox(
        "Pilih Mode Prediksi Model:",
        ["Bandingkan Keduanya (FNN vs XGBoost)", "XGBoost Tuned (Rekomendasi)", "FNN Tuned (Keras)"],
    )

    threshold = st.slider(
        "Ambang Batas Risiko (Threshold):",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Semakin rendah threshold, sistem makin ketat (Recall gagal bayar makin tinggi).",
    )

    st.divider()
    st.subheader("⚡ Uji Cepat (Preset Profil)")
    st.selectbox(
        "Isi otomatis formulir dengan contoh:",
        list(PRESETS.keys()),
        key="selected_preset",
        on_change=apply_preset,
    )
    st.caption("Anda tetap bisa mengubah angka di formulir secara manual setelah memilih preset.")

    st.divider()
    ds = metrics_data["dataset_info"]
    st.markdown(
        f"**Ringkasan Dataset**\n"
        f"- Total Data: `{ds['total_rows']:,}` baris\n"
        f"- Jumlah Fitur: `{ds['total_features']}` kolom\n"
        f"- Rasio Gagal Bayar: `{ds['default_rate_pct']}%`"
    )

# ==========================================
# Header Utama & Navigasi Tab
# ==========================================
st.title("🛡️ CrediGuard AI: Credit Card Default Risk Prediction")
st.markdown(
    "Aplikasi web berbasis AI untuk memprediksi risiko gagal bayar kartu kredit bulan berikutnya "
    "menggunakan perbandingan model **Feedforward Neural Network (FNN)** dan **XGBoost**."
)

tab_pred, tab_eval, tab_eda, tab_about = st.tabs([
    "🔮 Simulasi Prediksi Kredit",
    "📊 Perbandingan & Analisis Model",
    "📈 Eksplorasi Data (EDA)",
    "ℹ️ Tentang Proyek",
])

# ==========================================
# TAB 1: SIMULASI PREDIKSI KREDIT
# ==========================================
with tab_pred:
    st.subheader("Input Profil & Riwayat Pembayaran Nasabah")
    st.caption("Satuan nominal mengikuti dataset asli (NT Dollar — 1 NTD ≈ Rp500).")

    with st.container(border=True):
        st.markdown("**1. Profil Demografi & Limit Kredit**")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.number_input("Limit Kredit (LIMIT_BAL)", min_value=10000, max_value=1000000, step=10000, key="LIMIT_BAL")
        with c2:
            st.selectbox("Jenis Kelamin (SEX)", options=[1, 2], format_func=lambda x: SEX_LABELS[x], key="SEX")
        with c3:
            st.selectbox("Pendidikan (EDUCATION)", options=[1, 2, 3, 4], format_func=lambda x: EDU_LABELS[x], key="EDUCATION")
        with c4:
            st.selectbox("Status Pernikahan (MARRIAGE)", options=[1, 2, 3], format_func=lambda x: MARRIAGE_LABELS[x], key="MARRIAGE")
        with c5:
            st.slider("Usia (AGE)", min_value=21, max_value=79, key="AGE")

    with st.container(border=True):
        st.markdown("**2. Riwayat Status Pembayaran 6 Bulan Terakhir** *(Faktor Paling Berpengaruh)*")
        p_cols = st.columns(3)
        pay_fields = [
            ("PAY_0", "Bulan ke-1 / Terbaru (PAY_0)"),
            ("PAY_2", "Bulan ke-2 (PAY_2)"),
            ("PAY_3", "Bulan ke-3 (PAY_3)"),
            ("PAY_4", "Bulan ke-4 (PAY_4)"),
            ("PAY_5", "Bulan ke-5 (PAY_5)"),
            ("PAY_6", "Bulan ke-6 (PAY_6)"),
        ]
        for idx, (col_key, label) in enumerate(pay_fields):
            with p_cols[idx % 3]:
                st.selectbox(label, options=PAY_STATUS_OPTIONS, format_func=lambda x: PAY_STATUS_LABELS[x], key=col_key)

    with st.expander("3. Detail Nominal Tagihan & Pembayaran 6 Bulan Terakhir (BILL_AMT & PAY_AMT)", expanded=False):
        b_col, a_col = st.columns(2)
        with b_col:
            st.markdown("**Nominal Tagihan Bulanan (BILL_AMT1 – BILL_AMT6)**")
            for i in range(1, 7):
                st.number_input(f"Tagihan Bulan ke-{i} (BILL_AMT{i})", min_value=-200000, max_value=1000000, step=1000, key=f"BILL_AMT{i}")
        with a_col:
            st.markdown("**Nominal Pembayaran Bulanan (PAY_AMT1 – PAY_AMT6)**")
            for i in range(1, 7):
                st.number_input(f"Pembayaran Bulan ke-{i} (PAY_AMT{i})", min_value=0, max_value=1000000, step=1000, key=f"PAY_AMT{i}")

    predict_btn = st.button("🔍 Analisis Risiko Kredit Sekarang", type="primary", width="stretch")

    if predict_btn:
        # Susun DataFrame dengan urutan kolom 100% sama seperti saat training
        user_input = {col: st.session_state[col] for col in feature_names}
        input_df = pd.DataFrame([user_input])[feature_names]
        input_scaled = scaler.transform(input_df)

        prob_fnn = float(fnn_model.predict(input_scaled, verbose=0).ravel()[0])
        prob_xgb = float(xgb_model.predict_proba(input_scaled)[0, 1])

        st.divider()
        st.subheader("Hasil Analisis Risiko Kredit")

        if model_choice == "Bandingkan Keduanya (FNN vs XGBoost)":
            col_left, col_right = st.columns(2)
            with col_left:
                with st.container(border=True):
                    show_prediction_card("⚡ XGBoost Tuned (Model Terbaik)", prob_xgb, threshold)
            with col_right:
                with st.container(border=True):
                    show_prediction_card("🧠 FNN Tuned (Deep Learning Keras)", prob_fnn, threshold)

            # Indikator tambahan rasio utilisasi kredit
            util_ratio = (st.session_state["BILL_AMT1"] / max(st.session_state["LIMIT_BAL"], 1)) * 100
            st.caption(
                f"Catatan profil input: Status pembayaran terakhir (`PAY_0`) = **{st.session_state['PAY_0']}** | "
                f"Rasio pemakaian limit bulan terbaru = **{util_ratio:.1f}%**."
            )
        elif model_choice == "XGBoost Tuned (Rekomendasi)":
            with st.container(border=True):
                show_prediction_card("⚡ XGBoost Tuned", prob_xgb, threshold)
        else:
            with st.container(border=True):
                show_prediction_card("🧠 FNN Tuned (Keras)", prob_fnn, threshold)

# ==========================================
# TAB 2: PERBANDINGAN & ANALISIS MODEL
# ==========================================
with tab_eval:
    st.subheader("Ringkasan Evaluasi Model pada Data Uji (6.000 Nasabah)")

    metrics_df = pd.DataFrame(metrics_data["metrics"])
    xgb_row = metrics_df[metrics_df["Model"] == "XGBoost Tuned"].iloc[0]
    fnn_row = metrics_df[metrics_df["Model"] == "FNN Tuned (Keras)"].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model Terbaik", "XGBoost Tuned", "Unggul ROC-AUC & F1")
    m2.metric("Accuracy (XGBoost)", f"{xgb_row['Accuracy'] * 100:.2f}%", f"{(xgb_row['Accuracy'] - fnn_row['Accuracy']) * 100:+.2f}% vs FNN")
    m3.metric("F1-Score Gagal Bayar", f"{xgb_row['F1-Score (Gagal Bayar)']:.4f}", f"{xgb_row['F1-Score (Gagal Bayar)'] - fnn_row['F1-Score (Gagal Bayar)']:+.4f} vs FNN")
    m4.metric("ROC-AUC (XGBoost)", f"{xgb_row['ROC-AUC']:.4f}", f"{xgb_row['ROC-AUC'] - fnn_row['ROC-AUC']:+.4f} vs FNN")

    st.markdown("### Tabel Perbandingan Metrik Evaluasi")
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    st.info(
        "**Poin Analisis Utama:** Dibandingkan *FNN Baseline* (Recall 34,74%), penerapan *Dropout*, regularisasi L2, "
        "*BatchNormalization*, *EarlyStopping*, dan `class_weight` pada *FNN Tuned* meningkatkan deteksi gagal bayar "
        "(Recall) menjadi **47,02%** dan F1-Score menjadi **0,5168**. Selanjutnya, **XGBoost Tuned** mencatat performa "
        "terbaik dengan Recall **49,59%**, F1-Score **0,5311**, dan ROC-AUC **0,7756**."
    )

    st.divider()
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.markdown("### Confusion Matrix (FNN vs XGBoost)")
        cm_path = ASSETS_DIR / "confusion_matrix_comparison.png"
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
    with col_img2:
        st.markdown("### Grafik Training & Validation FNN")
        hist_path = ASSETS_DIR / "fnn_training_history.png"
        if hist_path.exists():
            st.image(str(hist_path), width="stretch")

    st.markdown("### Kurva ROC & Faktor Paling Berpengaruh (Feature Importance)")
    analysis_path = ASSETS_DIR / "model_analysis_charts.png"
    if analysis_path.exists():
        st.image(str(analysis_path), width="stretch")

# ==========================================
# TAB 3: EKSPLORASI DATA (EDA)
# ==========================================
with tab_eda:
    st.subheader("Karakteristik Dataset Default of Credit Card Clients")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Sampel", f"{ds['total_rows']:,}")
    e2.metric("Jumlah Fitur", f"{ds['total_features']}")
    e3.metric("Data Latih / Uji", f"{ds['train_rows']:,} / {ds['test_rows']:,}")
    e4.metric("Rasio Gagal Bayar", f"{ds['default_rate_pct']}%")

    eda_path = ASSETS_DIR / "eda_overview.png"
    if eda_path.exists():
        st.image(str(eda_path), width="stretch")

    st.markdown("### Top 10 Fitur Terpenting Menurut XGBoost")
    feat_df = pd.DataFrame(
        list(metrics_data["top_features"].items()),
        columns=["Fitur", "Importance Score"],
    ).set_index("Fitur")
    st.bar_chart(feat_df)

    with st.expander("Kamus Singkat Fitur Utama"):
        st.markdown(
            "- **LIMIT_BAL**: Batas kredit yang diberikan bank.\n"
            "- **PAY_0, PAY_2 – PAY_6**: Status keterlambatan pembayaran 6 bulan terakhir (`-1` = lunas tepat waktu, `1` = telat 1 bulan, `2` = telat 2 bulan, dst.).\n"
            "- **BILL_AMT1 – BILL_AMT6**: Nominal tagihan kartu kredit selama 6 bulan terakhir.\n"
            "- **PAY_AMT1 – PAY_AMT6**: Nominal cicilan/pembayaran yang dibayarkan nasabah selama 6 bulan terakhir."
        )

# ==========================================
# TAB 4: TENTANG PROYEK
# ==========================================
with tab_about:
    st.subheader("Tentang CrediGuard AI")
    st.markdown(
        """
        **CrediGuard AI** dikembangkan sebagai proyek Ujian Akhir Praktikum Pembelajaran Mesin untuk membantu
        analisis risiko gagal bayar kartu kredit pada sektor **Economy (Perbankan & Keuangan)**.

        **Arsitektur & Teknologi yang Digunakan:**
        - **Dataset:** *Default of Credit Card Clients* (UCI / Kaggle — 30.000 baris, 25 kolom awal, 23 fitur setelah pembersihan).
        - **Preprocessing:** Pembersihan kode kategori anomali (`EDUCATION` & `MARRIAGE`), *stratified split* 80:20, dan standarisasi `StandardScaler` (`scaler.pkl`).
        - **Model 1:** *Feedforward Neural Network (FNN)* dengan TensorFlow/Keras (`128 → 64 → 32 → 1`), dilengkapi `BatchNormalization`, `Dropout`, regularisasi `L2`, `EarlyStopping`, `ReduceLROnPlateau`, dan `class_weight`.
        - **Model 2:** *XGBoost Classifier* dengan regularisasi L1/L2 dan `scale_pos_weight=2.0`.
        - **Deployment:** Python, PDM (*Python Dependency Manager*), dan Streamlit Community Cloud.
        """
    )