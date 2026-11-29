import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Sistem Monitoring Evapotranspirasi (ETc)",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Styling bersih sesuai tata letak Gambar 5 (Dasbor & History)
st.markdown(
    """
    <style>
    .app-header {
        background-color: #2e6f40;
        color: #ffffff;
        padding: 16px 22px;
        border-radius: 8px;
        margin-bottom: 14px;
    }
    .app-header h2 {
        margin: 0;
        font-size: 1.35rem;
        font-weight: 600;
        color: #ffffff;
    }
    .app-header p {
        margin: 4px 0 0 0;
        font-size: 0.88rem;
        color: #e6f2ea;
    }
    .section-box {
        background-color: #f4f8f5;
        border: 1px solid #cfe0d4;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .card-grid-item {
        background-color: #ffffff;
        border: 1px solid #d5e2d9;
        border-left: 4px solid #2e6f40;
        border-radius: 6px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .card-title {
        font-size: 0.82rem;
        color: #4f6356;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
    }
    .card-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #1b3b24;
        line-height: 1.2;
    }
    .card-sub {
        font-size: 0.80rem;
        color: #5c7063;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Tabel 1. Koefisien Tanaman (Kc) beberapa jenis tanaman (FAO, 1998)
KC_TABLE = {
    "Brokoli":      {"init": 0.70, "mid": 1.05, "end": 0.95,         "tinggi": "-"},
    "Bawang (dry)": {"init": 0.70, "mid": 1.05, "end": 0.75,         "tinggi": "0,4 m"},
    "Bawang daun":  {"init": 0.70, "mid": 1.00, "end": 1.00,         "tinggi": "0,3 m"},
    "Bawang benih": {"init": 0.70, "mid": 1.05, "end": 0.80,         "tinggi": "0,5 m"},
    "Padi":         {"init": 1.05, "mid": 1.20, "end": (0.60, 0.90), "tinggi": "1,0 m"},
    "Tomat":        {"init": 0.60, "mid": 1.15, "end": (0.70, 0.90), "tinggi": "0,6 m"},
    "Cabai":        {"init": 0.60, "mid": 1.05, "end": 0.90,         "tinggi": "0,7 m"},
    "Kedelai":      {"init": 0.40, "mid": 1.15, "end": 0.50,         "tinggi": "0,5 – 1,0 m"},
    "Jagung":       {"init": 0.30, "mid": 1.20, "end": (0.35, 0.60), "tinggi": "2,0 m"},
}

KC_REFERENCE_DF = pd.DataFrame([
    {"No.": "1", "Tanaman": "Brokoli",      "Kc init": "0,70",  "Kc mid": "1,05", "Kc end": "0,95",        "Tinggi Maksimum, h (m)": "-"},
    {"No.": "2", "Tanaman": "Bawang (dry)", "Kc init": "0,70*", "Kc mid": "1,05", "Kc end": "0,75",        "Tinggi Maksimum, h (m)": "0,4"},
    {"No.": "",  "Tanaman": "Bawang daun",  "Kc init": "0,70*", "Kc mid": "1,00", "Kc end": "1,00",        "Tinggi Maksimum, h (m)": "0,3"},
    {"No.": "",  "Tanaman": "Bawang benih", "Kc init": "0,70*", "Kc mid": "1,05", "Kc end": "0,80",        "Tinggi Maksimum, h (m)": "0,5"},
    {"No.": "3", "Tanaman": "Padi",         "Kc init": "1,05",  "Kc mid": "1,20", "Kc end": "0,90 – 0,60", "Tinggi Maksimum, h (m)": "1,0"},
    {"No.": "4", "Tanaman": "Tomat",        "Kc init": "0,60",  "Kc mid": "1,15", "Kc end": "0,70 – 0,90", "Tinggi Maksimum, h (m)": "0,6"},
    {"No.": "5", "Tanaman": "Cabai",        "Kc init": "0,60",  "Kc mid": "1,05", "Kc end": "0,90",        "Tinggi Maksimum, h (m)": "0,7"},
    {"No.": "6", "Tanaman": "Kedelai",      "Kc init": "0,40",  "Kc mid": "1,15", "Kc end": "0,50",        "Tinggi Maksimum, h (m)": "0,5 – 1,0"},
    {"No.": "7", "Tanaman": "Jagung",       "Kc init": "0,30",  "Kc mid": "1,20", "Kc end": "0,60 – 0,35", "Tinggi Maksimum, h (m)": "2,0"},
])

LOCATION_PRESETS = {
    "Greenhouse BRIN, KST B.J. Habibie (Tangerang Selatan)": {"lat": -6.3540, "lon": 106.6630, "elev": 72.0},
    "Lab. Teknik Pertanian & Biosistem, Unud (Jimbaran)":    {"lat": -8.7985, "lon": 115.1724, "elev": 45.0},
    "Lahan Hortikultura Dataran Tinggi (Bedugul, Bali)":     {"lat": -8.2750, "lon": 115.1667, "elev": 1240.0},
    "Input Koordinat Manual":                                {"lat": -8.6500, "lon": 115.2167, "elev": 25.0},
}

SENSOR_SCENARIOS = {
    "Siang Cerah (Standar)": (32.50, 72.00, 1.350, 0.00),
    "Malam Hari (Lembab)":   (25.20, 99.00, 0.000, 0.00),
    "Pagi Berawan":          (27.50, 88.00, 0.350, 0.00),
    "Siang Terik":           (36.00, 62.00, 2.250, 0.00),
    "Siang Berangin":        (31.50, 71.00, 1.200, 1.26),
}


@st.cache_resource
def load_artifact(model_path):
    return joblib.load(model_path)


def find_model_files():
    candidates = ["bpnn_eto_best_artifact.joblib", "bpnn_eto_artifact.joblib"]
    found = {}
    for fname in candidates:
        path_base = os.path.join(BASE_DIR, fname)
        path_cwd = os.path.abspath(fname)
        if os.path.exists(path_base):
            found[fname] = path_base
        elif os.path.exists(path_cwd):
            found[fname] = path_cwd
    return found


def load_dataset_flexible(source):
    if isinstance(source, str):
        with open(source, "rb") as f:
            magic = f.read(4)
        if magic == b"PK\x03\x04":
            xls = pd.ExcelFile(source)
            df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
        else:
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                sample_line = f.readline() + f.readline()
            sep = "\t" if "\t" in sample_line else (";" if ";" in sample_line else ",")
            df = pd.read_csv(source, sep=sep, decimal=",")
    else:
        magic = source.read(4)
        source.seek(0)
        if magic == b"PK\x03\x04":
            xls = pd.ExcelFile(source)
            df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
        else:
            sample_line = source.readline().decode("utf-8", errors="replace")
            source.seek(0)
            sep = "\t" if "\t" in sample_line else (";" if ";" in sample_line else ",")
            df = pd.read_csv(source, sep=sep, decimal=",")

    df.columns = [str(c).strip() for c in df.columns]
    num_cols = ["suhu", "kelembaban_udara", "radiasi_matahari", "kecepatan_angin", "Evapotranspirasi"]
    for col in num_cols:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(",", ".", regex=False).astype(float)
    return df


def compute_psychrometric_constant(elevation_m):
    # Persamaan standar FAO-56 untuk tekanan atmosfer (P) dan konstanta psikrometrik (gamma)
    p_atm = 101.3 * (((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)
    gamma = 0.000665 * p_atm
    return p_atm, gamma


# Inisialisasi Session State
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dasbor"
if "sensor_idx" not in st.session_state:
    st.session_state["sensor_idx"] = 0
if "input_suhu" not in st.session_state:
    st.session_state["input_suhu"] = 32.50
    st.session_state["input_rh"] = 72.00
    st.session_state["input_rad"] = 1.350
    st.session_state["input_wind"] = 0.00
if "loc_lat" not in st.session_state:
    st.session_state["loc_lat"] = -6.3540
    st.session_state["loc_lon"] = 106.6630
    st.session_state["loc_elev"] = 72.0


def on_location_change():
    loc = LOCATION_PRESETS[st.session_state["select_location"]]
    st.session_state["loc_lat"] = loc["lat"]
    st.session_state["loc_lon"] = loc["lon"]
    st.session_state["loc_elev"] = loc["elev"]


def on_scenario_change():
    s, rh, rad, w = SENSOR_SCENARIOS[st.session_state["select_scenario"]]
    st.session_state["input_suhu"] = float(s)
    st.session_state["input_rh"] = float(rh)
    st.session_state["input_rad"] = float(rad)
    st.session_state["input_wind"] = float(w)


# Muat Model BPNN
model_files = find_model_files()
if not model_files:
    st.error("File model `.joblib` tidak ditemukan di direktori project.")
    st.stop()

# Sidebar untuk pengaturan teknis model (opsional)
with st.sidebar:
    st.subheader("Konfigurasi Model BPNN")
    selected_model_name = st.selectbox(
        "File Artifact Model",
        options=list(model_files.keys()),
        index=0
    )
    artifact = load_artifact(model_files[selected_model_name])
    st.write(f"Arsitektur: `{artifact.get('architecture', '4-8-4-1')}`")
    st.write(f"Fungsi Aktivasi: `{artifact.get('activation', 'tanh')}`")
    st.write(f"Korelasi Validasi (R): `{artifact['cv_oof_r']:.5f}`")
    st.write(f"Galat Validasi (RMSE): `{artifact['cv_oof_rmse']:.5f} mm`")

artifact = load_artifact(model_files[selected_model_name])
model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["features"]

default_csv_path = os.path.join(BASE_DIR, "Dataset_ANN.csv")
df_local = load_dataset_flexible(default_csv_path) if os.path.exists(default_csv_path) else None


# ==============================================================================
# HALAMAN 1: DASBOR (SESUAI GAMBAR 5 KIRI)
# ==============================================================================
if st.session_state["active_page"] == "Dasbor":
    st.markdown(
        """
        <div class="app-header">
            <h2>Sistem Monitoring Estimasi Evapotranspirasi Tanaman (ETc)</h2>
            <p>Status Koneksi: Terhubung ke Model BPNN &amp; Basis Data Sensor Mikroklimat</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 1. BLOK LOCATION (Sesuai Gambar 5 & Subbab III.4.1 Poin 2)
    with st.container():
        st.markdown("**Location (Lokasi Wilayah Pengukuran)**")
        loc_col1, loc_col2, loc_col3, loc_col4 = st.columns([2.2, 1, 1, 1])
        with loc_col1:
            selected_loc = st.selectbox(
                "Pilih Lokasi Stasiun / Lahan",
                options=list(LOCATION_PRESETS.keys()),
                index=0,
                key="select_location",
                on_change=on_location_change
            )
        with loc_col2:
            lat_val = st.number_input("Lintang (Lat)", format="%.4f", key="loc_lat")
        with loc_col3:
            lon_val = st.number_input("Bujur (Lon)", format="%.4f", key="loc_lon")
        with loc_col4:
            elev_val = st.number_input("Elevasi (mdpl)", min_value=0.0, max_value=4000.0, step=1.0, format="%.1f", key="loc_elev")

        p_atm, gamma_val = compute_psychrometric_constant(elev_val)
        st.caption(
            f"Parameter Geografis Tersimpan: Lintang {lat_val:.4f}°, Bujur {lon_val:.4f}°, "
            f"Ketinggian {elev_val:.1f} mdpl | Tekanan Atmosfer (P) = {p_atm:.2f} kPa | "
            f"Konstanta Psikrometrik (γ) = {gamma_val:.5f} kPa/°C"
        )

    st.divider()

    # 2. DUA DROPDOWN UTAMA: JENIS TANAMAN & FASE PERTUMBUHAN (Sesuai Gambar 5)
    dd_col1, dd_col2 = st.columns(2)
    with dd_col1:
        tanaman = st.selectbox(
            "Jenis Tanaman (Tabel FAO, 1998)",
            options=list(KC_TABLE.keys()),
            index=1,  # Default: Bawang (dry)
            key="dash_tanaman"
        )
    with dd_col2:
        fase_labels = {
            "init": "Fase Awal (Kc init)",
            "mid":  "Fase Tengah (Kc mid)",
            "end":  "Fase Akhir (Kc end)"
        }
        fase = st.selectbox(
            "Fase / Umur Pertumbuhan Tanaman",
            options=list(fase_labels.keys()),
            format_func=lambda k: fase_labels[k],
            index=1,  # Default: Kc mid
            key="dash_fase"
        )

    raw_kc = KC_TABLE[tanaman][fase]
    if isinstance(raw_kc, tuple):
        kc_min, kc_max = raw_kc
        kc_val = st.slider(
            f"Penyesuaian Nilai Kc end untuk {tanaman} ({kc_min:.2f} – {kc_max:.2f})",
            min_value=float(kc_min),
            max_value=float(kc_max),
            value=float(round((kc_min + kc_max) / 2, 2)),
            step=0.05,
            key="dash_kc_slider"
        )
    else:
        kc_val = float(raw_kc)

    tinggi_maks = KC_TABLE[tanaman]["tinggi"]

    # Kalkulasi Inferensi BPNN dari Nilai Sensor Saat Ini
    suhu_now = float(st.session_state["input_suhu"])
    rh_now = float(st.session_state["input_rh"])
    rad_now = float(st.session_state["input_rad"])
    wind_now = float(st.session_state["input_wind"])

    X_in = np.array([[suhu_now, rh_now, rad_now, wind_now]])
    eto_jam = float(np.clip(model.predict(scaler.transform(X_in))[0], 0.0, None))
    etc_jam = eto_jam * kc_val

    # 3. METRIC CARDS (3x): ETo, Kc, ETc (Sesuai Gambar 5)
    st.markdown("**Metric Cards (Estimasi Evapotranspirasi & Koefisien Tanaman)**")
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">ETo (Evapotranspirasi Acuan)</div>
                <div class="card-value">{eto_jam:.4f} mm/jam</div>
                <div class="card-sub">Estimasi Model BPNN (Acuan Penman-Monteith)</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with mc2:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">Kc (Koefisien Tanaman)</div>
                <div class="card-value">{kc_val:.2f}</div>
                <div class="card-sub">{tanaman} | {fase_labels[fase]} | Tinggi Maks (h): {tinggi_maks}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with mc3:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">ETc (Evapotranspirasi Tanaman)</div>
                <div class="card-value">{etc_jam:.4f} mm/jam</div>
                <div class="card-sub">Persamaan: ETc = {kc_val:.2f} × {eto_jam:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 4. SENSOR DATA CARD (4x) GRID 2x2 (Sesuai Gambar 5)
    st.markdown("**Sensor Data Card (Parameter Mikroklimat Real-Time)**")
    sc_row1_col1, sc_row1_col2 = st.columns(2)
    with sc_row1_col1:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">Suhu Udara (Sensor DHT22)</div>
                <div class="card-value">{suhu_now:.2f} °C</div>
                <div class="card-sub">Input Neuron x1</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with sc_row1_col2:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">Kelembaban Udara (Sensor DHT22)</div>
                <div class="card-value">{rh_now:.2f} %</div>
                <div class="card-sub">Input Neuron x2</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    sc_row2_col1, sc_row2_col2 = st.columns(2)
    with sc_row2_col1:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">Kecepatan Angin (Anemometer)</div>
                <div class="card-value">{wind_now:.2f} m/s</div>
                <div class="card-sub">Input Neuron x4</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with sc_row2_col2:
        st.markdown(
            f"""
            <div class="card-grid-item">
                <div class="card-title">Radiasi Matahari (Sensor LDR)</div>
                <div class="card-value">{rad_now:.3f} MJ/m²/jam</div>
                <div class="card-sub">Input Neuron x3</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Panel Pembaruan Data Sensor (Refresh Data & Simulasi Uji Black Box)
    with st.expander("Panel Simulasi Pembacaan Sensor & Refresh Data (Uji Fungsional)"):
        ctrl_col1, ctrl_col2 = st.columns([3, 1])
        with ctrl_col1:
            st.selectbox(
                "Preset Skenario Kondisi Cuaca",
                options=list(SENSOR_SCENARIOS.keys()),
                index=0,
                key="select_scenario",
                on_change=on_scenario_change
            )
        with ctrl_col2:
            st.write("")
            st.write("")
            if df_local is not None and st.button("Refresh Data Sensor", use_container_width=True):
                st.session_state["sensor_idx"] = (st.session_state["sensor_idx"] + 1) % len(df_local)
                row_s = df_local.iloc[st.session_state["sensor_idx"]]
                st.session_state["input_suhu"] = float(row_s["suhu"])
                st.session_state["input_rh"] = float(row_s["kelembaban_udara"])
                st.session_state["input_rad"] = float(row_s["radiasi_matahari"])
                st.session_state["input_wind"] = float(row_s["kecepatan_angin"])
                st.rerun()

        in_c1, in_c2, in_c3, in_c4 = st.columns(4)
        with in_c1:
            st.number_input("Suhu (°C)", min_value=10.0, max_value=50.0, step=0.1, format="%.2f", key="input_suhu")
        with in_c2:
            st.number_input("Kelembaban (%)", min_value=10.0, max_value=100.0, step=0.5, format="%.2f", key="input_rh")
        with in_c3:
            st.number_input("Radiasi (MJ/m²/jam)", min_value=0.0, max_value=5.0, step=0.05, format="%.3f", key="input_rad")
        with in_c4:
            st.number_input("Kecepatan Angin (m/s)", min_value=0.0, max_value=15.0, step=0.05, format="%.2f", key="input_wind")


# ==============================================================================
# HALAMAN 2: HISTORY (SESUAI GAMBAR 5 KANAN)
# ==============================================================================
elif st.session_state["active_page"] == "History":
    st.markdown(
        """
        <div class="app-header">
            <h2>History — Riwayat Data Pengukuran dan Estimasi Evapotranspirasi</h2>
            <p>Visualisasi Grafik Tren Harian (Chart View) dan Tabel Riwayat Data (Data Table)</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    h_col1, h_col2, h_col3 = st.columns([1.2, 1.2, 1.6])
    with h_col1:
        tanaman_hist = st.selectbox(
            "Komoditas Tanaman",
            options=list(KC_TABLE.keys()),
            index=1,
            key="hist_tanaman"
        )
    with h_col2:
        fase_labels = {"init": "Fase Awal (Kc init)", "mid": "Fase Tengah (Kc mid)", "end": "Fase Akhir (Kc end)"}
        fase_hist = st.selectbox(
            "Fase Pertumbuhan",
            options=list(fase_labels.keys()),
            format_func=lambda k: fase_labels[k],
            index=1,
            key="hist_fase"
        )
    with h_col3:
        sumber_hist = st.selectbox(
            "Sumber Log Database Sensor",
            options=["Dataset Lokal (Dataset_ANN.csv)", "Unggah File CSV / Excel"] if df_local is not None else ["Unggah File CSV / Excel"],
            key="hist_sumber"
        )

    raw_kc_h = KC_TABLE[tanaman_hist][fase_hist]
    kc_hist = float(round((raw_kc_h[0] + raw_kc_h[1]) / 2, 2)) if isinstance(raw_kc_h, tuple) else float(raw_kc_h)

    df_hist = None
    if sumber_hist == "Dataset Lokal (Dataset_ANN.csv)" and df_local is not None:
        df_hist = df_local.copy()
    else:
        up_file = st.file_uploader("Unggah log data sensor (.csv / .xlsx)", type=["csv", "xlsx", "xls"])
        if up_file is not None:
            df_hist = load_dataset_flexible(up_file)

    if df_hist is not None and all(c in df_hist.columns for c in features):
        X_h_scaled = scaler.transform(df_hist[features].values)
        df_hist["ETo_BPNN (mm/jam)"] = np.clip(model.predict(X_h_scaled), 0.0, None)
        df_hist["Kc"] = kc_hist
        df_hist[f"ETc_{tanaman_hist} (mm/jam)"] = df_hist["ETo_BPNN (mm/jam)"] * kc_hist

        # Ringkasan Metrik Evaluasi (Bab III.5.3: R dan RMSE)
        sum1, sum2, sum3, sum4 = st.columns(4)
        sum1.metric("Total Rekaman", f"{len(df_hist):,} data")
        sum2.metric("Akumulasi ETo BPNN", f"{df_hist['ETo_BPNN (mm/jam)'].sum():.3f} mm")
        sum3.metric(f"Akumulasi ETc ({tanaman_hist})", f"{df_hist[f'ETc_{tanaman_hist} (mm/jam)'].sum():.3f} mm")
        if "Evapotranspirasi" in df_hist.columns and len(df_hist) > 1:
            r_val = float(pearsonr(df_hist["Evapotranspirasi"], df_hist["ETo_BPNN (mm/jam)"])[0])
            rmse_val = float(np.sqrt(mean_squared_error(df_hist["Evapotranspirasi"], df_hist["ETo_BPNN (mm/jam)"])))
            sum4.metric("Validasi BPNN vs Acuan", f"R = {r_val:.5f}", f"RMSE = {rmse_val:.5f} mm")
        else:
            sum4.metric("Koefisien Kc Aktif", f"{kc_hist:.2f}", fase_labels[fase_hist])

        # CHART VIEW (Sesuai Gambar 5 Kanan)
        st.markdown("**Chart View (Grafik Evapotranspirasi Harian & Per Jam)**")
        time_col = next((c for c in df_hist.columns if c.lower() in ["waktu", "timestamp", "tanggal", "date"]), None)

        plotted_daily = False
        if time_col is not None:
            try:
                waktu_clean = (
                    df_hist[time_col].astype(str).str.strip()
                    .str.replace(r"(\d{1,2})\.(\d{2})(?:\.(\d{2}))?$", r"\1:\2", regex=True)
                )
                df_hist["Tanggal"] = pd.to_datetime(waktu_clean, dayfirst=True, format="mixed").dt.date
                agg_map = {"ETo_BPNN (mm/jam)": "sum", f"ETc_{tanaman_hist} (mm/jam)": "sum"}
                if "Evapotranspirasi" in df_hist.columns:
                    agg_map["Evapotranspirasi"] = "sum"
                daily_df = df_hist.groupby("Tanggal", as_index=False).agg(agg_map)

                fig, ax = plt.subplots(figsize=(10, 3.6))
                if "Evapotranspirasi" in daily_df.columns:
                    ax.plot(
                        daily_df["Tanggal"].astype(str), daily_df["Evapotranspirasi"],
                        label="ETo Acuan Penman-Monteith (mm/hari)", linestyle="--", marker="o", markersize=4, color="#555555"
                    )
                ax.plot(
                    daily_df["Tanggal"].astype(str), daily_df["ETo_BPNN (mm/jam)"],
                    label="ETo Estimasi BPNN (mm/hari)", marker="o", markersize=4, color="#1f77b4"
                )
                ax.plot(
                    daily_df["Tanggal"].astype(str), daily_df[f"ETc_{tanaman_hist} (mm/jam)"],
                    label=f"ETc {tanaman_hist} (Kc = {kc_hist:.2f}) (mm/hari)", marker="s", markersize=4, color="#2e6f40"
                )
                ax.set_ylabel("mm / hari")
                ax.set_xlabel("Tanggal Pengukuran")
                ax.tick_params(axis="x", rotation=45)
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plotted_daily = True
            except Exception:
                plotted_daily = False

        if not plotted_daily:
            fig, ax = plt.subplots(figsize=(10, 3.5))
            lim = min(len(df_hist), 168)
            if "Evapotranspirasi" in df_hist.columns:
                ax.plot(df_hist["Evapotranspirasi"].values[:lim], label="ETo Acuan Penman-Monteith", linestyle="--", color="#555555")
            ax.plot(df_hist["ETo_BPNN (mm/jam)"].values[:lim], label="ETo Estimasi BPNN", color="#1f77b4")
            ax.plot(df_hist[f"ETc_{tanaman_hist} (mm/jam)"].values[:lim], label=f"ETc {tanaman_hist} (Kc = {kc_hist:.2f})", color="#2e6f40")
            ax.set_ylabel("mm / jam")
            ax.set_xlabel("Indeks Rekaman")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)

        # DATA TABLE (Sesuai Gambar 5 Kanan)
        st.markdown("**Data Table (Riwayat Data Sensor & Estimasi ETc)**")
        st.dataframe(df_hist.head(100), use_container_width=True)

        csv_bytes = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Tabel Riwayat (CSV)",
            data=csv_bytes,
            file_name=f"riwayat_eto_etc_{tanaman_hist.lower().replace(' ', '_')}.csv",
            mime="text/csv"
        )

    with st.expander("Referensi Tabel 1. Koefisien Tanaman (Kc) FAO (1998)"):
        st.dataframe(KC_REFERENCE_DF, hide_index=True, use_container_width=True)


# ==============================================================================
# NAVIGASI BAWAH: DASBOR & HISTORY (SESUAI GAMBAR 5)
# ==============================================================================
st.divider()
nav_col1, nav_col2 = st.columns(2)
with nav_col1:
    if st.button(
        "Dasbor",
        type="primary" if st.session_state["active_page"] == "Dasbor" else "secondary",
        use_container_width=True
    ):
        st.session_state["active_page"] = "Dasbor"
        st.rerun()
with nav_col2:
    if st.button(
        "History",
        type="primary" if st.session_state["active_page"] == "History" else "secondary",
        use_container_width=True
    ):
        st.session_state["active_page"] = "History"
        st.rerun()