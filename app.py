import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timedelta
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from supabase import create_client, Client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TIMEZONE_WITA = "Asia/Makassar"
TIME_DISPLAY_FORMAT = "%H:%M:%S %d-%m-%Y"  # Format: jam-tanggal-bulan-tahun
MM_DAY_TO_L_S_HA = 8.64  # 1 L/dt/ha = 8.64 mm/hari

st.set_page_config(
    page_title="Sistem Monitoring Evapotranspirasi (ETc)",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# STYLING BUSINESS INTELLIGENCE (CLEAN AGRI-TECH THEME)
# ==============================================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .app-header {
        background: linear-gradient(135deg, #143326 0%, #1b4332 45%, #2d6a4f 100%);
        color: #ffffff;
        padding: 20px 26px;
        border-radius: 14px;
        margin-bottom: 14px;
        box-shadow: 0 6px 20px rgba(27, 67, 50, 0.14);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
    }
    .app-header h2 {
        margin: 0;
        font-size: 1.42rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.015em;
    }
    .app-header p {
        margin: 5px 0 0 0;
        font-size: 0.86rem;
        color: #d8f3dc;
    }
    .badge-ok {
        display: inline-flex;
        align-items: center;
        background-color: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #ecfdf5;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .badge-warn {
        display: inline-flex;
        align-items: center;
        background-color: #fbbf24;
        color: #1f2937;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2d6a4f;
        border-radius: 12px;
        padding: 15px 18px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        height: 100%;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(15, 23, 42, 0.08);
    }
    .kpi-card-blue { border-top-color: #0284c7; }
    .kpi-card-slate { border-top-color: #475569; }
    .kpi-title {
        font-size: 0.73rem;
        color: #64748b;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.79rem;
        color: #475569;
        margin-top: 6px;
    }
    .info-pill {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 0.80rem;
        color: #334155;
        margin-top: 4px;
    }
    .insight-box {
        background: linear-gradient(135deg, #f0fdf4 0%, #f8fafc 100%);
        border: 1px solid #bbf7d0;
        border-left: 5px solid #15803d;
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 8px;
        margin-bottom: 16px;
    }
    .insight-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #166534;
        margin-bottom: 6px;
    }
    .insight-body {
        font-size: 0.87rem;
        color: #1e293b;
        line-height: 1.6;
    }
    .section-label {
        font-size: 0.94rem;
        font-weight: 700;
        color: #1b4332;
        margin-top: 10px;
        margin-bottom: 8px;
    }
    .sub-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 4px;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================================================================
# REFERENSI DATA (FAO, 1998)
# ==============================================================================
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
    "Lab. Teknik Pertanian & Biosistem, Unud (Jimbaran)":    {"lat": -8.7985, "lon": 115.1724, "elev": 45.0},
    "Greenhouse BRIN, KST B.J. Habibie (Tangerang Selatan)": {"lat": -6.3540, "lon": 106.6630, "elev": 72.0},
    "Lahan Hortikultura Dataran Tinggi (Bedugul, Bali)":     {"lat": -8.2750, "lon": 115.1667, "elev": 1240.0},
    "Input Koordinat Manual":                                {"lat": -8.6500, "lon": 115.2167, "elev": 25.0},
}

FASE_LABELS = {
    "init": "Fase Awal (Kc init)",
    "mid":  "Fase Tengah (Kc mid)",
    "end":  "Fase Akhir (Kc end)"
}


# ==============================================================================
# HELPER SUPABASE, MODEL & DATA
# ==============================================================================
@st.cache_resource
def get_supabase_client() -> Client | None:
    try:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_KEY"]
        return create_client(url, key)
    except Exception:
        return None


def insert_reading_to_supabase(payload: dict) -> tuple[bool, str]:
    client = get_supabase_client()
    if client is None:
        return False, "Kredensial Supabase belum dikonfigurasi di `.streamlit/secrets.toml`."
    try:
        client.table("sensor_readings").insert(payload).execute()
        waktu_now = pd.Timestamp.now(tz=TIMEZONE_WITA).strftime(TIME_DISPLAY_FORMAT)
        return True, f"Data berhasil disimpan ke `sensor_readings` pada **{waktu_now} WITA**."
    except Exception as e:
        return False, f"Gagal menyimpan ke Supabase: {e}"


@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_supabase_readings(page_size: int = 1000) -> tuple[pd.DataFrame, str | None]:
    """Mengambil seluruh baris dari Supabase dengan pagination .range() dan konversi ke WITA."""
    client = get_supabase_client()
    if client is None:
        return pd.DataFrame(), "Kredensial Supabase tidak ditemukan di `.streamlit/secrets.toml`."

    all_rows = []
    start = 0
    try:
        while True:
            end = start + page_size - 1
            res = (
                client.table("sensor_readings")
                .select("*")
                .order("created_at", desc=False)
                .range(start, end)
                .execute()
            )
            batch = res.data or []
            if not batch:
                break
            all_rows.extend(batch)
            if len(batch) < page_size:
                break
            start += page_size

        if not all_rows:
            return pd.DataFrame(), "Tabel `sensor_readings` masih kosong."

        df = pd.DataFrame(all_rows)
        rename_map = {
            "kelembaban": "kelembaban_udara",
            "radiasi": "radiasi_matahari",
        }
        df = df.rename(columns=rename_map)

        if "created_at" in df.columns:
            dt_utc = pd.to_datetime(
                df["created_at"],
                format="ISO8601",
                errors="coerce",
                utc=True,
            )
            dt_wita = dt_utc.dt.tz_convert(TIMEZONE_WITA).dt.tz_localize(None)
            df["Waktu_WITA"] = dt_wita
            df["Waktu (WITA)"] = dt_wita.dt.strftime(TIME_DISPLAY_FORMAT)
            df["Tanggal"] = dt_wita.dt.date
            df["Jam"] = dt_wita.dt.hour
            df["created_at"] = dt_utc

        return df, None
    except Exception as e:
        return pd.DataFrame(), f"Gagal membaca Supabase: {e}"


def format_display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Menyiapkan dataframe yang ramah user: sembunyikan kolom UTC/bantu & dahulukan Waktu (WITA)."""
    df_out = df.copy()
    if "Waktu_WITA" in df_out.columns:
        df_out = df_out.sort_values("Waktu_WITA", ascending=False)
    else:
        df_out = df_out.sort_index(ascending=False)

    drop_cols = [c for c in ["created_at", "Waktu_WITA", "Tanggal", "Jam"] if c in df_out.columns]
    df_out = df_out.drop(columns=drop_cols)

    priority_cols = [c for c in ["id", "Waktu (WITA)"] if c in df_out.columns]
    other_cols = [c for c in df_out.columns if c not in priority_cols]
    return df_out[priority_cols + other_cols]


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
    p_atm = 101.3 * (((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)
    gamma = 0.000665 * p_atm
    return p_atm, gamma


def style_matplotlib_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.tick_params(colors="#334155", labelsize=9)


# ==============================================================================
# INISIALISASI SESSION STATE & CALLBACKS
# ==============================================================================
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dasbor"
if "sensor_idx" not in st.session_state:
    st.session_state["sensor_idx"] = 0
if "last_csv_loaded" not in st.session_state:
    st.session_state["last_csv_loaded"] = False
if "input_suhu" not in st.session_state:
    st.session_state["input_suhu"] = 29.00
    st.session_state["input_rh"] = 75.00
    st.session_state["input_rad"] = 1.800
    st.session_state["input_wind"] = 1.15
if "loc_lat" not in st.session_state:
    st.session_state["loc_lat"] = -8.7985
    st.session_state["loc_lon"] = 115.1724
    st.session_state["loc_elev"] = 45.0


def on_location_change():
    loc = LOCATION_PRESETS[st.session_state["select_location"]]
    st.session_state["loc_lat"] = loc["lat"]
    st.session_state["loc_lon"] = loc["lon"]
    st.session_state["loc_elev"] = loc["elev"]


def on_refresh_csv(df_source: pd.DataFrame):
    """Callback aman: berjalan sebelum widget di-instantiate ulang."""
    if df_source is None or df_source.empty:
        return
    next_idx = (st.session_state["sensor_idx"] + 1) % len(df_source)
    st.session_state["sensor_idx"] = next_idx
    row_s = df_source.iloc[next_idx]
    st.session_state["input_suhu"] = float(np.clip(row_s["suhu"], 10.0, 50.0))
    st.session_state["input_rh"] = float(np.clip(row_s["kelembaban_udara"], 10.0, 100.0))
    st.session_state["input_rad"] = float(np.clip(row_s["radiasi_matahari"], 0.0, 5.0))
    st.session_state["input_wind"] = float(np.clip(row_s["kecepatan_angin"], 0.0, 15.0))
    st.session_state["last_csv_loaded"] = True


def switch_page(page_name: str):
    st.session_state["active_page"] = page_name


# ==============================================================================
# LOAD MODEL, SUPABASE & DATASET LOKAL
# ==============================================================================
model_files = find_model_files()
if not model_files:
    st.error("File model `.joblib` tidak ditemukan di direktori project.")
    st.stop()

with st.sidebar:
    st.subheader("Konfigurasi Model BPNN")
    selected_model_name = st.selectbox(
        "File Artifact Model",
        options=list(model_files.keys()),
        index=0
    )
    artifact = load_artifact(model_files[selected_model_name])
    st.write(f"**Arsitektur:** `{artifact.get('architecture', '4-8-4-1')}`")
    st.write(f"**Aktivasi:** `{artifact.get('activation', 'tanh')}`")
    st.write(f"**Korelasi Validasi (R):** `{artifact['cv_oof_r']:.5f}`")
    st.write(f"**Galat Validasi (RMSE):** `{artifact['cv_oof_rmse']:.5f} mm`")

artifact = load_artifact(model_files[selected_model_name])
model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["features"]

sb_client = get_supabase_client()
sb_badge = (
    '<span class="badge-ok">Supabase Terhubung</span>'
    if sb_client is not None
    else '<span class="badge-warn">Supabase Belum Terhubung</span>'
)

default_csv_path = os.path.join(BASE_DIR, "Dataset_ANN.csv")
df_local = load_dataset_flexible(default_csv_path) if os.path.exists(default_csv_path) else None


# ==============================================================================
# HEADER & NAVIGASI ATAS
# ==============================================================================
header_title = (
    "Sistem Monitoring Estimasi Evapotranspirasi Tanaman (ETc)"
    if st.session_state["active_page"] == "Dasbor"
    else "History & Analitik Evapotranspirasi (Mingguan)"
)
header_sub = (
    f"Model Inferensi BPNN ({artifact.get('architecture', '4-8-4-1')}) &bull; Standar FAO-56 (mm/hari) &bull; Supabase PostgreSQL"
    if st.session_state["active_page"] == "Dasbor"
    else "Analisis Tren Harian (mm/hari &amp; L/dt/ha), Profil Diurnal, Korelasi Mikroklimat &amp; Riwayat Data (WITA)"
)

st.markdown(
    f"""
    <div class="app-header">
        <div>
            <h2>{header_title}</h2>
            <p>{header_sub}</p>
        </div>
        <div>{sb_badge}</div>
    </div>
    """,
    unsafe_allow_html=True
)

nav_col1, nav_col2, nav_spacer = st.columns([1.15, 1.35, 4.5])
with nav_col1:
    st.button(
        "Dasbor Monitoring",
        type="primary" if st.session_state["active_page"] == "Dasbor" else "secondary",
        use_container_width=True,
        on_click=switch_page,
        args=("Dasbor",),
    )
with nav_col2:
    st.button(
        "History & Analitik",
        type="primary" if st.session_state["active_page"] == "History" else "secondary",
        use_container_width=True,
        on_click=switch_page,
        args=("History",),
    )


# ==============================================================================
# HALAMAN 1: DASBOR (ALUR: INPUT -> HASIL -> INTERPRETASI -> SENSOR AKTIF)
# ==============================================================================
if st.session_state["active_page"] == "Dasbor":
    with st.container(border=True):
        st.markdown('<div class="section-label">1. Input Data Lokasi, Tanaman &amp; Parameter Sensor</div>', unsafe_allow_html=True)

        # Baris 1: Lokasi & Parameter Geografis
        st.markdown('<div class="sub-label">Lokasi Stasiun / Lahan</div>', unsafe_allow_html=True)
        loc_col1, loc_col2, loc_col3, loc_col4 = st.columns([2.3, 1, 1, 1])
        with loc_col1:
            selected_loc = st.selectbox(
                "Lokasi Stasiun / Lahan",
                options=list(LOCATION_PRESETS.keys()),
                index=0,
                key="select_location",
                on_change=on_location_change,
                label_visibility="collapsed"
            )
        with loc_col2:
            lat_val = st.number_input("Lintang (Lat)", format="%.4f", key="loc_lat")
        with loc_col3:
            lon_val = st.number_input("Bujur (Lon)", format="%.4f", key="loc_lon")
        with loc_col4:
            elev_val = st.number_input("Elevasi (mdpl)", min_value=0.0, max_value=4000.0, step=1.0, format="%.1f", key="loc_elev")

        p_atm, gamma_val = compute_psychrometric_constant(elev_val)
        st.markdown(
            f"""
            <div class="info-pill">
                Koordinat: <b>{lat_val:.4f}°, {lon_val:.4f}°</b> &nbsp;|&nbsp;
                Elevasi: <b>{elev_val:.1f} mdpl</b> &nbsp;|&nbsp;
                Tekanan Atmosfer (P): <b>{p_atm:.2f} kPa</b> &nbsp;|&nbsp;
                Konstanta Psikrometrik (&gamma;): <b>{gamma_val:.5f} kPa/°C</b>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        # Baris 2: Parameter Tanaman (Kc) — tanpa Preset Skenario Cuaca
        st.markdown('<div class="sub-label">Parameter Tanaman (FAO-56)</div>', unsafe_allow_html=True)
        dd_col1, dd_col2 = st.columns(2)
        with dd_col1:
            tanaman = st.selectbox(
                "Jenis Tanaman (FAO, 1998)",
                options=list(KC_TABLE.keys()),
                index=1,  # Default: Bawang (dry)
                key="dash_tanaman"
            )
        with dd_col2:
            fase = st.selectbox(
                "Fase / Umur Pertumbuhan",
                options=list(FASE_LABELS.keys()),
                format_func=lambda k: FASE_LABELS[k],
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

        # Baris 3: 4 Input Parameter Sensor (Mikroklimat)
        st.markdown('<div class="sub-label" style="margin-top: 8px;">Parameter Sensor Mikroklimat (x1 – x4)</div>', unsafe_allow_html=True)
        in_c1, in_c2, in_c3, in_c4 = st.columns(4)
        with in_c1:
            suhu_now = st.number_input("Suhu Udara (°C) — x1", min_value=10.0, max_value=50.0, step=0.1, format="%.2f", key="input_suhu")
        with in_c2:
            rh_now = st.number_input("Kelembaban (%) — x2", min_value=10.0, max_value=100.0, step=0.5, format="%.2f", key="input_rh")
        with in_c3:
            rad_now = st.number_input("Radiasi (MJ/m²/jam) — x3", min_value=0.0, max_value=5.0, step=0.05, format="%.3f", key="input_rad")
        with in_c4:
            wind_now = st.number_input("Kecepatan Angin (m/s) — x4", min_value=0.0, max_value=15.0, step=0.05, format="%.2f", key="input_wind")

        # Kalkulasi Inferensi BPNN (skala model per jam -> dikonversi ke standar harian mm/hari)
        X_in = np.array([[float(suhu_now), float(rh_now), float(rad_now), float(wind_now)]])
        eto_jam = float(np.clip(model.predict(scaler.transform(X_in))[0], 0.0, None))
        etc_jam = eto_jam * kc_val

        # Konversi ke proyeksi harian (mm/hari) berbasis 12 jam penyinaran efektif & padanan L/dt/ha
        eto_hari = eto_jam * 12.0
        etc_hari = etc_jam * 12.0
        etc_l_s_ha = etc_hari / MM_DAY_TO_L_S_HA

        # Baris 4: Tombol Aksi
        st.write("")
        act_col1, act_col2, act_col3 = st.columns([2.1, 1.25, 1.3])
        with act_col1:
            if st.session_state["last_csv_loaded"] and df_local is not None:
                st.caption(
                    f"Nilai sensor dimuat dari **Dataset_ANN.csv** "
                    f"(baris ke-**{st.session_state['sensor_idx'] + 1}** dari **{len(df_local):,}**)."
                )
            else:
                st.caption("Ubah nilai parameter sensor di atas untuk melihat estimasi langsung (standar mm/hari).")
        with act_col2:
            if df_local is not None:
                st.button(
                    "Refresh dari CSV Lokal",
                    use_container_width=True,
                    on_click=on_refresh_csv,
                    args=(df_local,),
                )
        with act_col3:
            if st.button("Simpan ke Supabase", type="primary", use_container_width=True):
                payload = {
                    "created_at": pd.Timestamp.now(tz=TIMEZONE_WITA).isoformat(),
                    "lokasi": selected_loc,
                    "lat": float(lat_val),
                    "lon": float(lon_val),
                    "elevasi_mdpl": float(elev_val),
                    "suhu": float(suhu_now),
                    "kelembaban": float(rh_now),
                    "radiasi": float(rad_now),
                    "kecepatan_angin": float(wind_now),
                    "tanaman": tanaman,
                    "fase": fase,
                    "kc": float(kc_val),
                    "eto_bpnn": round(eto_jam, 4),
                    "etc": round(etc_jam, 4),
                    "is_dummy": True,
                    "sumber_data": "inferensi",
                }
                ok, msg = insert_reading_to_supabase(payload)
                if ok:
                    st.cache_data.clear()
                    st.success(msg)
                else:
                    st.error(msg)

    # --------------------------------------------------------------------------
    # 2. HASIL ESTIMASI & 3 KPI UTAMA (TANPA STATUS LAJU PENGUAPAN)
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-label">2. Hasil Estimasi Evapotranspirasi &amp; Kebutuhan Air (Standar mm/hari)</div>', unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-blue">
                <div class="kpi-title">ETo (Acuan BPNN)</div>
                <div class="kpi-value">{eto_hari:.2f} <span style="font-size:0.95rem;font-weight:600;color:#475569;">mm/hari</span></div>
                <div class="kpi-sub">Setara <b>{eto_hari / MM_DAY_TO_L_S_HA:.2f} L/dt/ha</b> &bull; Proyeksi harian FAO-56</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with mc2:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card-slate">
                <div class="kpi-title">Kc (Koefisien Tanaman)</div>
                <div class="kpi-value">{kc_val:.2f}</div>
                <div class="kpi-sub">{tanaman} &bull; {FASE_LABELS[fase]} (h: {tinggi_maks})</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with mc3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">ETc (Kebutuhan Air Tanaman)</div>
                <div class="kpi-value">{etc_hari:.2f} <span style="font-size:0.95rem;font-weight:600;color:#475569;">mm/hari</span></div>
                <div class="kpi-sub">Setara <b>{etc_l_s_ha:.2f} L/dt/ha</b> &bull; <b>{etc_hari:.2f} L/m²/hari</b></div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------------------------------
    # 3. INTERPRETASI & REKOMENDASI AGRONOMI
    # --------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="insight-box">
            <div class="insight-title">Interpretasi Estimasi Kebutuhan Air Tanaman</div>
            <div class="insight-body">
                Pada kondisi mikroklimat saat ini (Suhu <b>{suhu_now:.1f} °C</b>, Kelembaban <b>{rh_now:.1f}%</b>,
                Radiasi <b>{rad_now:.3f} MJ/m²/jam</b>, Angin <b>{wind_now:.2f} m/s</b>), model BPNN memproyeksikan
                evapotranspirasi acuan (<b>ETo</b>) sebesar <b>{eto_hari:.2f} mm/hari</b>. Untuk komoditas
                <b>{tanaman}</b> pada <b>{FASE_LABELS[fase]}</b> (Kc = <b>{kc_val:.2f}</b>), kebutuhan air aktual
                tanaman (<b>ETc = Kc &times; ETo</b>) adalah <b>{etc_hari:.2f} mm/hari</b> atau setara
                <b>{etc_l_s_ha:.2f} L/dt/ha</b> (<b>{etc_hari:.2f} liter/m²/hari</b>).
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------------------------
    # 4. RINGKASAN PARAMETER MIKROKLIMAT AKTIF
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-label">3. Ringkasan Parameter Mikroklimat Aktif (Input Neuron x1 – x4)</div>', unsafe_allow_html=True)
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("Suhu Udara (DHT22)", f"{suhu_now:.2f} °C", help="Input Neuron x1")
    with sc2:
        st.metric("Kelembaban Udara (DHT22)", f"{rh_now:.2f} %", help="Input Neuron x2")
    with sc3:
        st.metric("Radiasi Matahari (BH1750)", f"{rad_now:.3f} MJ/m²/jam", help="Input Neuron x3")
    with sc4:
        st.metric("Kecepatan Angin (Anemometer)", f"{wind_now:.2f} m/s", help="Input Neuron x4")


# ==============================================================================
# HALAMAN 2: HISTORY & ANALITIK BI (DEFAULT MINGGUAN / 7 HARI)
# ==============================================================================
elif st.session_state["active_page"] == "History":
    with st.container(border=True):
        h_col1, h_col2, h_col3, h_col4 = st.columns([1.3, 1.3, 1.6, 0.85])
        with h_col1:
            tanaman_hist = st.selectbox(
                "Komoditas Tanaman",
                options=list(KC_TABLE.keys()),
                index=1,  # Default: Bawang (dry)
                key="hist_tanaman"
            )
        with h_col2:
            fase_hist = st.selectbox(
                "Fase Pertumbuhan",
                options=list(FASE_LABELS.keys()),
                format_func=lambda k: FASE_LABELS[k],
                index=1,
                key="hist_fase"
            )
        source_options = ["Supabase PostgreSQL"]
        if df_local is not None:
            source_options.append("Dataset Lokal (Dataset_ANN.csv)")
        source_options.append("Unggah File CSV / Excel")
        with h_col3:
            sumber_hist = st.selectbox(
                "Sumber Database",
                options=source_options,
                index=0,
                key="hist_sumber"
            )
        with h_col4:
            st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
            if st.button("Muat Ulang", use_container_width=True):
                st.cache_data.clear()
                st.rerun()

    raw_kc_h = KC_TABLE[tanaman_hist][fase_hist]
    kc_hist = float(round((raw_kc_h[0] + raw_kc_h[1]) / 2, 2)) if isinstance(raw_kc_h, tuple) else float(raw_kc_h)

    df_hist = None
    if sumber_hist == "Supabase PostgreSQL":
        with st.spinner("Mengambil data dari Supabase PostgreSQL..."):
            df_sb, err = fetch_all_supabase_readings(page_size=1000)
        if err:
            st.warning(err)
        else:
            df_hist = df_sb
            f_col1, f_col2, f_col3 = st.columns([1.35, 1.0, 1.25])
            with f_col1:
                filter_tipe = st.radio(
                    "Filter Jenis Data",
                    options=["Semua", "Data Dummy", "Hasil Inferensi", "Sensor Asli (ESP32)"],
                    horizontal=True
                )

                if "sumber_data" in df_hist.columns:
                    src = df_hist["sumber_data"].fillna("dummy").astype(str).str.lower()
                    if filter_tipe == "Data Dummy":
                        df_hist = df_hist[src == "dummy"]
                    elif filter_tipe == "Hasil Inferensi":
                        df_hist = df_hist[src == "inferensi"]
                    elif filter_tipe == "Sensor Asli (ESP32)":
                        df_hist = df_hist[src == "esp32"]
                elif "is_dummy" in df_hist.columns:
                    lokasi_s = df_hist["lokasi"].fillna("").astype(str) if "lokasi" in df_hist.columns else pd.Series("", index=df_hist.index)
                    is_cropwat = lokasi_s.str.contains("CROPWAT", case=False, na=False)
                    if filter_tipe == "Data Dummy":
                        df_hist = df_hist[(df_hist["is_dummy"] == True) & is_cropwat]
                    elif filter_tipe == "Hasil Inferensi":
                        df_hist = df_hist[(df_hist["is_dummy"] == True) & (~is_cropwat)]
                    elif filter_tipe == "Sensor Asli (ESP32)":
                        df_hist = df_hist[df_hist["is_dummy"] == False]

            with f_col2:
                rentang_mode = st.selectbox(
                    "Rentang Periode",
                    options=["7 Hari Terakhir (1 Minggu)", "14 Hari Terakhir (2 Minggu)", "Pilih Rentang Manual"],
                    index=0,
                    key="hist_rentang_mode"
                )

            with f_col3:
                if "Tanggal" in df_hist.columns and not df_hist.empty:
                    valid_dates = pd.to_datetime(df_hist["Tanggal"], errors="coerce").dropna()
                    if not valid_dates.empty:
                        min_d = valid_dates.min().date()
                        max_d = valid_dates.max().date()

                        if rentang_mode == "7 Hari Terakhir (1 Minggu)":
                            default_start = max(min_d, max_d - timedelta(days=6))
                            default_end = max_d
                            start_d, end_d = default_start, default_end
                            st.caption(f"Periode aktif: **{start_d.strftime('%d-%m-%Y')}** s/d **{end_d.strftime('%d-%m-%Y')}**")
                        elif rentang_mode == "14 Hari Terakhir (2 Minggu)":
                            default_start = max(min_d, max_d - timedelta(days=13))
                            default_end = max_d
                            start_d, end_d = default_start, default_end
                            st.caption(f"Periode aktif: **{start_d.strftime('%d-%m-%Y')}** s/d **{end_d.strftime('%d-%m-%Y')}**")
                        else:
                            default_start = max(min_d, max_d - timedelta(days=6))
                            date_range = st.date_input(
                                "Filter Rentang Tanggal",
                                value=(default_start, max_d),
                                min_value=min_d,
                                max_value=max_d
                            )
                            if isinstance(date_range, tuple) and len(date_range) == 2:
                                start_d, end_d = date_range
                            else:
                                start_d, end_d = default_start, max_d

                        tgl_series = pd.to_datetime(df_hist["Tanggal"], errors="coerce").dt.date
                        df_hist = df_hist[
                            tgl_series.notna()
                            & (tgl_series >= start_d)
                            & (tgl_series <= end_d)
                        ]
    elif sumber_hist == "Dataset Lokal (Dataset_ANN.csv)" and df_local is not None:
        df_hist = df_local.copy()
    else:
        up_file = st.file_uploader("Unggah log data sensor (.csv / .xlsx)", type=["csv", "xlsx", "xls"])
        if up_file is not None:
            df_hist = load_dataset_flexible(up_file)

    if df_hist is not None and not df_hist.empty and all(c in df_hist.columns for c in features):
        df_hist = df_hist.copy()

        # Gunakan eto_bpnn langsung dari Supabase agar nilainya konsisten & tidak melonjak akibat skala model
        if sumber_hist == "Supabase PostgreSQL" and "eto_bpnn" in df_hist.columns:
            df_hist["ETo (mm/jam)"] = pd.to_numeric(df_hist["eto_bpnn"], errors="coerce").fillna(0.0).clip(lower=0.0)
        else:
            X_h_scaled = scaler.transform(df_hist[features].values)
            df_hist["ETo (mm/jam)"] = np.clip(model.predict(X_h_scaled), 0.0, None)

        df_hist["Kc"] = kc_hist
        etc_col = f"ETc_{tanaman_hist} (mm/jam)"
        df_hist[etc_col] = df_hist["ETo (mm/jam)"] * kc_hist

        if "Waktu_WITA" not in df_hist.columns:
            time_col = next((c for c in df_hist.columns if c.lower() in ["waktu", "timestamp", "tanggal", "date"]), None)
            if time_col is not None:
                try:
                    waktu_clean = (
                        df_hist[time_col].astype(str).str.strip()
                        .str.replace(r"(\d{1,2})\.(\d{2})(?:\.(\d{2}))?$", r"\1:\2", regex=True)
                    )
                    dt_parsed = pd.to_datetime(waktu_clean, dayfirst=True, format="mixed", errors="coerce")
                    df_hist["Waktu_WITA"] = dt_parsed
                    df_hist["Waktu (WITA)"] = dt_parsed.dt.strftime(TIME_DISPLAY_FORMAT)
                    df_hist["Tanggal"] = dt_parsed.dt.date
                    df_hist["Jam"] = dt_parsed.dt.hour
                except Exception:
                    pass

        # Agregasi harian aman:
        # 1) Rata-ratakan per (Tanggal, Jam) agar tidak ada duplikat jam.
        # 2) Filter hanya hari lengkap (24 jam unik) supaya grafik tidak menukik di hari terakhir.
        daily_df = None
        skipped_incomplete_days = []
        if "Tanggal" in df_hist.columns:
            df_tgl_valid = df_hist[df_hist["Tanggal"].notna()]
            if not df_tgl_valid.empty:
                agg_map = {"ETo (mm/jam)": "mean", etc_col: "mean"}
                if "Evapotranspirasi" in df_tgl_valid.columns:
                    agg_map["Evapotranspirasi"] = "mean"

                if "Jam" in df_tgl_valid.columns and df_tgl_valid["Jam"].notna().any():
                    hourly_unique = (
                        df_tgl_valid.dropna(subset=["Jam"])
                        .groupby(["Tanggal", "Jam"], as_index=False)
                        .agg(agg_map)
                    )
                    jam_per_hari = hourly_unique.groupby("Tanggal")["Jam"].nunique()
                    tanggal_lengkap = jam_per_hari[jam_per_hari >= 24].index
                    skipped_incomplete_days = sorted(
                        [d for d in jam_per_hari.index if d not in tanggal_lengkap]
                    )

                    if len(tanggal_lengkap) > 0:
                        hourly_for_daily = hourly_unique[hourly_unique["Tanggal"].isin(tanggal_lengkap)]
                    else:
                        hourly_for_daily = hourly_unique
                        skipped_incomplete_days = []

                    sum_map = {k: "sum" for k in agg_map.keys()}
                    daily_df = hourly_for_daily.groupby("Tanggal", as_index=False).agg(sum_map).sort_values("Tanggal")
                else:
                    sum_map = {k: "sum" for k in agg_map.keys()}
                    daily_df = df_tgl_valid.groupby("Tanggal", as_index=False).agg(sum_map).sort_values("Tanggal")

        if daily_df is not None and not daily_df.empty:
            daily_df = daily_df.rename(columns={
                "ETo (mm/jam)": "ETo (mm/hari)",
                etc_col: "ETc (mm/hari)",
            })
            avg_eto_day = float(daily_df["ETo (mm/hari)"].mean())
            avg_etc_day = float(daily_df["ETc (mm/hari)"].mean())
            peak_etc_day = float(daily_df["ETc (mm/hari)"].max())
            peak_date_str = pd.to_datetime(daily_df.loc[daily_df["ETc (mm/hari)"].idxmax(), "Tanggal"]).strftime("%d-%m-%Y")
            total_etc_period = float(daily_df["ETc (mm/hari)"].sum())
            n_days = int(len(daily_df))
        else:
            avg_eto_day = float(df_hist["ETo (mm/jam)"].mean() * 12.0)
            avg_etc_day = float(df_hist[etc_col].mean() * 12.0)
            peak_etc_day = avg_etc_day
            peak_date_str = "-"
            total_etc_period = float(df_hist[etc_col].sum())
            n_days = 1

        avg_etc_l_s_ha = avg_etc_day / MM_DAY_TO_L_S_HA
        peak_etc_l_s_ha = peak_etc_day / MM_DAY_TO_L_S_HA

        # KPI STRIP RINGKASAN EKSEKUTIF (STANDAR mm/hari & L/dt/ha)
        sum1, sum2, sum3, sum4 = st.columns(4)
        sum1.metric("Hari Lengkap Dianalisis", f"{n_days} hari", f"{len(df_hist):,} rekaman sensor")
        sum2.metric("Rata-rata ETc / Hari", f"{avg_etc_day:.2f} mm/hari", f"≈ {avg_etc_l_s_ha:.2f} L/dt/ha")
        sum3.metric(f"Puncak ETc ({peak_date_str})", f"{peak_etc_day:.2f} mm/hari", f"≈ {peak_etc_l_s_ha:.2f} L/dt/ha")
        if "Evapotranspirasi" in df_hist.columns and len(df_hist) > 1:
            r_val = float(pearsonr(df_hist["Evapotranspirasi"], df_hist["ETo (mm/jam)"])[0])
            rmse_val = float(np.sqrt(mean_squared_error(df_hist["Evapotranspirasi"], df_hist["ETo (mm/jam)"])))
            sum4.metric("Validasi BPNN vs Acuan", f"R = {r_val:.4f}", f"RMSE = {rmse_val:.5f} mm")
        else:
            sum4.metric("Rata-rata ETo / Hari", f"{avg_eto_day:.2f} mm/hari", f"Akumulasi ETc: {total_etc_period:.2f} mm")

        # TAB VISUALISASI ANALITIK BI
        st.write("")
        tab_trend, tab_diurnal, tab_corr, tab_table = st.tabs([
            "Tren Harian (mm/hari)",
            "Profil Diurnal (Per Jam)",
            "Korelasi Mikroklimat",
            "Tabel Data & Unduh"
        ])

        with tab_trend:
            if daily_df is not None and not daily_df.empty:
                st.caption(
                    "Grafik kebutuhan air harian tanaman (**ETc**) dibandingkan penguapan acuan (**ETo**) "
                    "dalam satuan standar **mm/hari**."
                )
                if skipped_incomplete_days:
                    tgl_skip_str = ", ".join(pd.to_datetime(d).strftime("%d-%m-%Y") for d in skipped_incomplete_days)
                    st.info(
                        f"Tanggal dengan data belum penuh 24 jam dikecualikan dari grafik & rata-rata harian: **{tgl_skip_str}**."
                    )

                fig, ax = plt.subplots(figsize=(11, 4.4))
                x_dates = pd.to_datetime(daily_df["Tanggal"])

                if "Evapotranspirasi" in daily_df.columns:
                    ax.plot(
                        x_dates, daily_df["Evapotranspirasi"],
                        label="ETo Acuan Penman-Monteith", linestyle="--", color="#64748b", linewidth=1.6
                    )

                ax.plot(
                    x_dates, daily_df["ETo (mm/hari)"],
                    label="ETo (mm/hari)", color="#0284c7", linewidth=2.1, marker="o", markersize=4.5
                )
                ax.plot(
                    x_dates, daily_df["ETc (mm/hari)"],
                    label=f"ETc {tanaman_hist} (Kc={kc_hist:.2f})", color="#15803d", linewidth=2.4, marker="o", markersize=4.5
                )

                ax.fill_between(
                    x_dates, daily_df["ETo (mm/hari)"], daily_df["ETc (mm/hari)"],
                    color="#15803d", alpha=0.12
                )

                ax.axhline(
                    avg_etc_day, color="#d97706", linestyle=":", linewidth=1.5,
                    label=f"Rata-rata ETc ({avg_etc_day:.2f} mm/hari)"
                )

                max_val_all = float(max(daily_df["ETc (mm/hari)"].max(), daily_df["ETo (mm/hari)"].max()))
                ax.set_ylim(0.0, max_val_all * 1.25)

                max_idx = daily_df["ETc (mm/hari)"].idxmax()
                max_date = pd.to_datetime(daily_df.loc[max_idx, "Tanggal"])
                max_val = float(daily_df.loc[max_idx, "ETc (mm/hari)"])
                ax.annotate(
                    f"Puncak: {max_val:.2f} mm/hari\n({max_val / MM_DAY_TO_L_S_HA:.2f} L/dt/ha)",
                    xy=(max_date, max_val),
                    xytext=(12, 16),
                    textcoords="offset points",
                    ha="left",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#166534",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#86efac", lw=1),
                    arrowprops=dict(arrowstyle="->", color="#166534", lw=1.2)
                )

                ax.set_title(
                    f"Tren Harian Kebutuhan Air Tanaman ({tanaman_hist} — {FASE_LABELS[fase_hist]})",
                    fontsize=11.5, fontweight="bold", color="#0f172a", pad=32
                )
                ax.legend(
                    frameon=False, ncol=3, loc="lower center",
                    bbox_to_anchor=(0.5, 1.02), fontsize=9
                )

                ax.set_ylabel("mm / hari", fontweight="bold", color="#334155")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
                ax.margins(x=0.04)
                style_matplotlib_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Kolom tanggal tidak tersedia untuk menampilkan grafik harian.")

        with tab_diurnal:
            if "Jam" in df_hist.columns and df_hist["Jam"].notna().any():
                hourly_df = df_hist.dropna(subset=["Jam"]).groupby("Jam", as_index=False)[["ETo (mm/jam)", etc_col]].mean()
                fig, ax = plt.subplots(figsize=(11, 3.8))
                ax.bar(hourly_df["Jam"], hourly_df[etc_col], color="#2d6a4f", alpha=0.88, label=f"Rata-rata Kontribusi ETc {tanaman_hist}")
                ax.plot(hourly_df["Jam"], hourly_df["ETo (mm/jam)"], color="#0284c7", marker="o", linewidth=2, label="Rata-rata Kontribusi ETo")
                ax.set_title("Profil Diurnal: Distribusi Penguapan per Jam (00:00 – 23:00 WITA)", fontsize=11, fontweight="bold", color="#0f172a", pad=12)
                ax.set_xlabel("Jam (WITA)", fontweight="bold", color="#334155")
                ax.set_ylabel("mm / jam (kontribusi harian)", fontweight="bold", color="#334155")
                ax.set_xticks(range(0, 24))
                ax.legend(frameon=False)
                style_matplotlib_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Kolom waktu/jam tidak tersedia pada sumber data ini untuk menampilkan profil diurnal.")

        with tab_corr:
            c1, c2 = st.columns([1.0, 1.3])
            with c1:
                corr_labels = {
                    "suhu": "Suhu (°C)",
                    "kelembaban_udara": "Kelembaban (%)",
                    "radiasi_matahari": "Radiasi (MJ/m²)",
                    "kecepatan_angin": "Angin (m/s)"
                }
                corr_vals = {
                    label: float(df_hist[col].corr(df_hist["ETo (mm/jam)"]))
                    for col, label in corr_labels.items()
                }
                corr_s = pd.Series(corr_vals).fillna(0.0).sort_values()
                colors = ["#dc2626" if v < 0 else "#15803d" for v in corr_s.values]
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                ax.barh(corr_s.index, corr_s.values, color=colors, alpha=0.88)
                ax.axvline(0, color="#334155", linewidth=0.9)
                ax.set_xlim(-1.05, 1.05)
                for idx, val in enumerate(corr_s.values):
                    ax.text(val + (0.04 if val >= 0 else -0.04), idx, f"{val:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5, fontweight="bold")
                ax.set_title("Korelasi Pearson terhadap ETo", fontsize=10.5, fontweight="bold", color="#0f172a")
                style_matplotlib_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c2:
                fig, ax = plt.subplots(figsize=(6.8, 3.6))
                sc = ax.scatter(
                    df_hist["radiasi_matahari"], df_hist["ETo (mm/jam)"],
                    c=df_hist["suhu"], cmap="YlOrRd", alpha=0.65, s=22, edgecolors="none"
                )
                cbar = plt.colorbar(sc, ax=ax)
                cbar.set_label("Suhu (°C)", fontsize=8.5)
                ax.set_title("Hubungan Radiasi Matahari vs ETo (Warna = Suhu)", fontsize=10.5, fontweight="bold", color="#0f172a")
                ax.set_xlabel("Radiasi Matahari (MJ/m²/jam)", fontweight="bold", color="#334155")
                ax.set_ylabel("ETo (mm/jam)", fontweight="bold", color="#334155")
                style_matplotlib_axes(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with tab_table:
            st.caption("Standar format waktu: **Jam:Menit:Detik Tanggal-Bulan-Tahun (WITA)**.")
            df_display = format_display_dataframe(df_hist)
            st.dataframe(df_display.head(250), hide_index=True, use_container_width=True)
            csv_bytes = df_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Unduh Data Periode Ini ({len(df_display):,} baris CSV)",
                data=csv_bytes,
                file_name=f"riwayat_eto_etc_{tanaman_hist.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )

        # PEMBAHASAN & INTERPRETASI ANALITIK OTOMATIS
        corrs = {
            "radiasi matahari": df_hist["radiasi_matahari"].corr(df_hist["ETo (mm/jam)"]),
            "suhu udara": df_hist["suhu"].corr(df_hist["ETo (mm/jam)"]),
            "kecepatan angin": df_hist["kecepatan_angin"].corr(df_hist["ETo (mm/jam)"]),
            "kelembaban udara": df_hist["kelembaban_udara"].corr(df_hist["ETo (mm/jam)"]),
        }
        valid_corrs = {k: v for k, v in corrs.items() if pd.notna(v)}
        if valid_corrs:
            faktor_dominan = max(valid_corrs, key=lambda k: abs(valid_corrs[k]))
            r_dom = valid_corrs[faktor_dominan]
            arah = "positif" if r_dom >= 0 else "negatif"
            penjelasan_faktor = (
                f"Parameter yang paling kuat memengaruhi laju evapotranspirasi pada periode ini adalah "
                f"<b>{faktor_dominan}</b> dengan korelasi {arah} (<b>r = {r_dom:.2f}</b>). "
                f"{('Semakin tinggi ' + faktor_dominan + ', semakin besar laju penguapan yang terjadi.') if r_dom >= 0 else ('Semakin tinggi ' + faktor_dominan + ', semakin kecil laju penguapan karena udara lebih jenuh uap air.')}"
            )
        else:
            penjelasan_faktor = "Jumlah data belum cukup bervariasi untuk menghitung korelasi Pearson antar parameter."

        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">Pembahasan &amp; Arti Hasil Analisis ({n_days} Hari Lengkap / {len(df_hist):,} Rekaman)</div>
                <div class="insight-body">
                    &bull; <b>Kebutuhan Air Rata-rata:</b> Untuk komoditas <b>{tanaman_hist}</b> pada
                    <b>{FASE_LABELS[fase_hist]}</b> (Kc = <b>{kc_hist:.2f}</b>), rata-rata kehilangan air akibat
                    evapotranspirasi adalah <b>{avg_etc_day:.2f} mm/hari</b> (setara <b>{avg_etc_l_s_ha:.2f} L/dt/ha</b>
                    atau <b>{avg_etc_day:.2f} L/m²/hari</b>). Untuk lahan seluas 100 m², kebutuhan air irigasi rata-rata
                    mencapai <b>{avg_etc_day * 100:.0f} liter/hari</b>.<br/>
                    &bull; <b>Nilai Puncak Periode:</b> Tercatat pada <b>{peak_date_str}</b> sebesar
                    <b>{peak_etc_day:.2f} mm/hari</b> (<b>{peak_etc_l_s_ha:.2f} L/dt/ha</b>).<br/>
                    &bull; <b>Faktor Pemicu Utama:</b> {penjelasan_faktor}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.info("Data belum tersedia atau kolom fitur model belum lengkap. Pastikan tabel Supabase sudah terisi atau pilih sumber CSV lokal.")

    with st.expander("Referensi Tabel 1. Koefisien Tanaman (Kc) FAO (1998)"):
        st.dataframe(KC_REFERENCE_DF, hide_index=True, use_container_width=True)