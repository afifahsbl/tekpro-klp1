import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

st.set_page_config(page_title="Visualisasi Anomali Gravitasi 2D", layout="wide")
st.title("Visualisasi Persebaran Anomali Gravitasi 2D")
st.write(
    "Aplikasi untuk melihat data awal, melakukan filter nilai anomali, "
    "serta menampilkan bentuk dan persebaran anomali gravitasi."
)


def buat_data_simulasi(bentuk):
    n = 45
    x = np.linspace(0, 1000, n)
    y = np.linspace(0, 1000, n)
    X, Y = np.meshgrid(x, y)

    # Parameter simulasi dibuat tetap agar pengaturan aplikasi lebih sederhana.
    amplitudo = 40.0
    ukuran = 150
    pusat_x = 500
    pusat_y = 500
    regional = 100 + 0.025 * X + 0.012 * Y
    dx = X - pusat_x
    dy = Y - pusat_y

    if bentuk == "Bulat":
        anomali = np.where(np.sqrt(dx**2 + dy**2) <= ukuran, amplitudo, 0.0)
    elif bentuk == "Persegi":
        anomali = np.where(
            (np.abs(dx) <= ukuran) & (np.abs(dy) <= ukuran), amplitudo, 0.0
        )
    elif bentuk == "Elips":
        anomali = np.where(
            (dx / ukuran)**2 + (dy / (ukuran * 0.65))**2 <= 1,
            amplitudo,
            0.0,
        )
    else:  # Segitiga
        dalam = (
            (dy >= -ukuran)
            & (dy <= ukuran)
            & (np.abs(dx) <= (dy + ukuran) / 2)
        )
        anomali = np.where(dalam, amplitudo, 0.0)

    total = regional + anomali

    df = pd.DataFrame({
        "x": X.ravel(),
        "y": Y.ravel(),
        "Gravity_Anomaly": total.ravel(),
    })
    return df.sample(frac=0.8, random_state=42).reset_index(drop=True)


# Pilihan sumber data dan pengaturan bentuk anomali
st.sidebar.header("Pengaturan Data")
sumber = st.sidebar.radio("Sumber data", ["Data simulasi", "Upload CSV"])

if sumber == "Data simulasi":
    bentuk = st.sidebar.selectbox(
        "Bentuk anomali", ["Bulat", "Persegi", "Elips", "Segitiga"]
    )
    data_awal = buat_data_simulasi(bentuk)
    st.info(f"Data simulasi dengan bentuk anomali {bentuk.lower()}.")
else:
    file_csv = st.sidebar.file_uploader("Upload data CSV", type=["csv"])
    if file_csv is None:
        st.info(
            "Silakan upload file CSV dengan kolom koordinat x, y, "
            "dan Gravity_Anomaly."
        )
        st.stop()

    try:
        data_awal = pd.read_csv(file_csv)
    except Exception as error:
        st.error(f"File CSV tidak dapat dibaca: {error}")
        st.stop()

    bentuk = "Berdasarkan pola data CSV"
    st.info(
        "Mode upload CSV. Bentuk anomali akan terlihat dari pola persebaran "
        "nilai pada peta, bukan dipilih secara manual."
    )


# Menyamakan nama kolom agar menerima x/y maupun X/Y
nama_kolom = {}
for kolom in data_awal.columns:
    nama = str(kolom).strip().lower()
    if nama == "x":
        nama_kolom[kolom] = "x"
    elif nama == "y":
        nama_kolom[kolom] = "y"
    elif nama in [
        "gravity_anomaly",
        "gravity anomaly",
        "anomali_gravitasi",
        "anomali gravitasi",
    ]:
        nama_kolom[kolom] = "Gravity_Anomaly"

data_awal = data_awal.rename(columns=nama_kolom)

# Data awal
st.header("1. Data Awal")
st.dataframe(data_awal, use_container_width=True)

kolom_wajib = ["x", "y", "Gravity_Anomaly"]
if not all(kolom in data_awal.columns for kolom in kolom_wajib):
    st.error(
        "CSV harus memiliki tiga kolom: x, y, dan Gravity_Anomaly. "
        "Nama kolom X dan Y dengan huruf kapital juga dapat digunakan."
    )
    st.stop()

# Membersihkan data
data = data_awal[kolom_wajib].copy()
for kolom in kolom_wajib:
    data[kolom] = pd.to_numeric(data[kolom], errors="coerce")

jumlah_data_awal = len(data)
data = data.dropna(subset=kolom_wajib).drop_duplicates().reset_index(drop=True)

col1, col2, col3 = st.columns(3)
col1.metric("Jumlah data awal", jumlah_data_awal)
col2.metric("Data valid", len(data))
col3.metric("Data tidak digunakan", jumlah_data_awal - len(data))

if len(data) < 3:
    st.error("Data valid minimal harus memiliki 3 titik koordinat.")
    st.stop()

# Rentang nilai anomali dan filter
st.header("2. Rentang Nilai Anomali dan Filter")
nilai_min = float(data["Gravity_Anomaly"].min())
nilai_maks = float(data["Gravity_Anomaly"].max())

st.write(f"Nilai anomali terendah: **{nilai_min:.3f}**")
st.write(f"Nilai anomali tertinggi: **{nilai_maks:.3f}**")

if nilai_min == nilai_maks:
    data_filter = data.copy()
    st.caption("Semua data memiliki nilai anomali yang sama sehingga filter rentang tidak diperlukan.")
else:
    rentang = st.slider(
        "Pilih rentang nilai anomali yang akan ditampilkan",
        min_value=nilai_min,
        max_value=nilai_maks,
        value=(nilai_min, nilai_maks),
    )
    data_filter = data[
        data["Gravity_Anomaly"].between(rentang[0], rentang[1])
    ].copy()

st.write(f"Jumlah data setelah difilter: **{len(data_filter)}**")
st.dataframe(data_filter, use_container_width=True)

if len(data_filter) < 3:
    st.warning("Titik hasil filter kurang dari 3. Silakan perluas rentang nilai anomali.")
    st.stop()

# Peta anomali (interpolasi dilakukan otomatis di dalam program)
st.header("3. Visualisasi Anomali")
colormap = st.sidebar.selectbox(
    "Warna peta", ["viridis", "jet", "plasma", "coolwarm", "terrain"]
)
metode = "linear"

X, Y = np.meshgrid(
    np.linspace(data_filter["x"].min(), data_filter["x"].max(), 60),
    np.linspace(data_filter["y"].min(), data_filter["y"].max(), 60),
)

try:
    Z = griddata(
        (data_filter["x"], data_filter["y"]),
        data_filter["Gravity_Anomaly"],
        (X, Y),
        method=metode,
    )
    # Mengisi bagian kosong di luar cakupan interpolasi linear/cubic
    if np.isnan(Z).any():
        Z_nearest = griddata(
            (data_filter["x"], data_filter["y"]),
            data_filter["Gravity_Anomaly"],
            (X, Y),
            method="nearest",
        )
        Z = np.where(np.isnan(Z), Z_nearest, Z)
except Exception as error:
    st.error(
        f"Interpolasi dengan metode {metode} gagal: {error}. "
        "Coba gunakan metode nearest."
    )
    st.stop()

fig, ax = plt.subplots(figsize=(9, 6))
peta = ax.contourf(X, Y, Z, levels=20, cmap=colormap)
ax.scatter(
    data_filter["x"],
    data_filter["y"],
    c="black",
    s=9,
    alpha=0.35,
    label="Titik pengukuran",
)
ax.set_title("Peta Persebaran Anomali Gravitasi")
ax.set_xlabel("Koordinat X")
ax.set_ylabel("Koordinat Y")
ax.set_aspect("equal", adjustable="box")
ax.legend()
fig.colorbar(peta, ax=ax, label="Nilai Anomali Gravitasi")
st.pyplot(fig)
plt.close(fig)

# Persebaran koordinat anomali
st.subheader("Tampilan Persebaran Koordinat Anomali")
fig, ax = plt.subplots(figsize=(9, 6))
titik = ax.scatter(
    data_filter["x"],
    data_filter["y"],
    c=data_filter["Gravity_Anomaly"],
    cmap=colormap,
    s=28,
    edgecolors="black",
    linewidths=0.25,
)
ax.set_title("Persebaran Koordinat Anomali")
ax.set_xlabel("Koordinat X")
ax.set_ylabel("Koordinat Y")
ax.set_aspect("equal", adjustable="box")
fig.colorbar(titik, ax=ax, label="Nilai Anomali Gravitasi")
st.pyplot(fig)
plt.close(fig)

# Kurva anomali gravitasi terhadap koordinat X
st.subheader("Kurva Anomali Gravitasi")
kurva = (
    data_filter.groupby("x", as_index=False)["Gravity_Anomaly"]
    .mean()
    .sort_values("x")
)

fig, ax = plt.subplots(figsize=(9, 4))
if len(kurva) >= 4:
    from scipy.interpolate import make_interp_spline

    x_asli = kurva["x"].to_numpy()
    y_asli = kurva["Gravity_Anomaly"].to_numpy()
    x_halus = np.linspace(x_asli.min(), x_asli.max(), 300)
    y_halus = make_interp_spline(x_asli, y_asli, k=3)(x_halus)
    ax.plot(x_halus, y_halus, linewidth=2)
else:
    ax.plot(kurva["x"], kurva["Gravity_Anomaly"], linewidth=2)

ax.set_title("Kurva Anomali Gravitasi terhadap Koordinat X")
ax.set_xlabel("Koordinat X")
ax.set_ylabel("Anomali Gravitasi")
ax.grid(True, alpha=0.3)
st.pyplot(fig)
plt.close(fig)

# Ringkasan nilai anomali
st.header("4. Ringkasan Nilai Anomali")
kolom_statistik = st.columns(4)
kolom_statistik[0].metric("Minimum", f"{data_filter['Gravity_Anomaly'].min():.3f}")
kolom_statistik[1].metric("Maksimum", f"{data_filter['Gravity_Anomaly'].max():.3f}")
kolom_statistik[2].metric("Rata-rata", f"{data_filter['Gravity_Anomaly'].mean():.3f}")
kolom_statistik[3].metric("Jumlah titik", f"{len(data_filter)}")

nilai_tertinggi = data_filter.loc[data_filter["Gravity_Anomaly"].idxmax()]
nilai_terendah = data_filter.loc[data_filter["Gravity_Anomaly"].idxmin()]
st.write(
    f"Anomali tertinggi sebesar **{nilai_tertinggi['Gravity_Anomaly']:.3f}** "
    f"berada pada koordinat X = {nilai_tertinggi['x']:.3f} dan "
    f"Y = {nilai_tertinggi['y']:.3f}."
)
st.write(
    f"Anomali terendah sebesar **{nilai_terendah['Gravity_Anomaly']:.3f}** "
    f"berada pada koordinat X = {nilai_terendah['x']:.3f} dan "
    f"Y = {nilai_terendah['y']:.3f}."
)
