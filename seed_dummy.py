import tomllib
from datetime import datetime, timedelta, timezone
import numpy as np
import joblib
from supabase import create_client

# 1. Baca kredensial dari .streamlit/secrets.toml
with open(".streamlit/secrets.toml", "rb") as f:
    secrets = tomllib.load(f)

supabase = create_client(secrets["SUPABASE_URL"], secrets["SUPABASE_KEY"])

# 2. Muat model BPNN
artifact = joblib.load("bpnn_eto_best_artifact.joblib")
model = artifact["model"]
scaler = artifact["scaler"]

# Pengaturan data dummy
TOTAL_ROWS = 1900
BATCH_SIZE = 500
LOKASI = "Lab. Teknik Pertanian & Biosistem, Unud (Jimbaran)"
LAT, LON, ELEV = -8.7985, 115.1724, 45.0
TANAMAN = "Bawang (dry)"
FASE = "mid"
KC = 1.05

# 3. Generate 1.900 baris input cuaca (per jam mundur dari sekarang, ±79 hari)
np.random.seed(42)
now = datetime.now(timezone.utc)

timestamps = []
features_list = []

for i in range(TOTAL_ROWS):
    waktu = now - timedelta(hours=(TOTAL_ROWS - 1 - i))
    jam = waktu.hour

    if 6 <= jam <= 18:
        faktor_siang = np.sin(np.pi * (jam - 6) / 12)
        suhu = round(26.5 + 8.0 * faktor_siang + np.random.uniform(-0.8, 0.8), 2)
        kelembaban = round(88.0 - 22.0 * faktor_siang + np.random.uniform(-3.0, 3.0), 2)
        radiasi = round(max(0.0, 2.1 * faktor_siang + np.random.uniform(-0.15, 0.15)), 3)
        angin = round(max(0.0, 0.5 + 1.2 * faktor_siang + np.random.uniform(-0.2, 0.3)), 2)
    else:
        suhu = round(25.0 + np.random.uniform(-0.6, 0.6), 2)
        kelembaban = round(92.0 + np.random.uniform(-2.0, 3.0), 2)
        radiasi = 0.0
        angin = round(max(0.0, np.random.uniform(0.0, 0.3)), 2)

    timestamps.append(waktu.isoformat())
    features_list.append([suhu, kelembaban, radiasi, angin])

# 4. Inferensi BPNN sekaligus (batch)
X_all = np.array(features_list)
eto_all = np.clip(model.predict(scaler.transform(X_all)), 0.0, None)
etc_all = eto_all * KC

rows = [
    {
        "created_at": timestamps[i],
        "lokasi": LOKASI,
        "lat": LAT,
        "lon": LON,
        "elevasi_mdpl": ELEV,
        "suhu": float(X_all[i, 0]),
        "kelembaban": float(X_all[i, 1]),
        "radiasi": float(X_all[i, 2]),
        "kecepatan_angin": float(X_all[i, 3]),
        "tanaman": TANAMAN,
        "fase": FASE,
        "kc": KC,
        "eto_bpnn": round(float(eto_all[i]), 4),
        "etc": round(float(etc_all[i]), 4),
        "is_dummy": True,
    }
    for i in range(TOTAL_ROWS)
]

# 5. Insert ke Supabase per 500 baris
inserted = 0
for start in range(0, len(rows), BATCH_SIZE):
    chunk = rows[start:start + BATCH_SIZE]
    res = supabase.table("sensor_readings").insert(chunk).execute()
    inserted += len(res.data)
    print(f"Terkirim: {inserted}/{TOTAL_ROWS} baris")

print("Selesai memasukkan seluruh data dummy ke Supabase!")