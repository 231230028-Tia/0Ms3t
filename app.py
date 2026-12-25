from pathlib import Path
from datetime import date
import math
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="OmzetCast",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

FILE_PENJUALAN = BASE_DIR / "penjualan.csv"
FILE_PRODUK = BASE_DIR / "produk.csv"
FILE_CEK_STOK = BASE_DIR / "cek_stok.csv"
FILE_RESTOCK = BASE_DIR / "restock.csv"

NAMA_APP = "OmzetCast"

USERNAME_ADMIN = "admin"
PASSWORD_ADMIN = "admin123"

KATEGORI_PRODUK = [
    "Sembako",
    "Minuman",
    "Makanan Instan",
    "Lainnya"
]

NAMA_BULAN = [
    "Januari", "Februari", "Maret", "April",
    "Mei", "Juni", "Juli", "Agustus",
    "September", "Oktober", "November", "Desember"
]

FITUR_MODEL = [
    "stok_pada_pesan",
    "stok_vs_cadangan",
    "est_hari_habis",
    "est_jual_lead",
    "rop_est",
    "qty_7h",
    "qty_14h",
    "qty_28h",
    "avg_7h",
    "avg_14h",
    "avg_28h",
    "std_28h",
    "omzet_28h",
    "laba_28h",
    "promo_7h",
    "promo_28h",
    "hari_jual_28h",
    "tren_7_28",
    "rusak_28h",
    "jeda_rs_sebelumnya",
    "last_rs_qty",
    "lama_datang",
    "stok_cadangan",
    "harga_jual",
    "harga_modal",
    "margin_unit",
    "produk_kode",
    "bulan",
    "minggu_ke",
    "hari_dalam_minggu"
]

PARAMETER_MODEL = {
    "n_estimators": 100,
    "max_depth": 10,
    "max_features": 0.5,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "oob_score": True,
    "random_state": 42,
    "n_jobs": -1
}


# =========================================================
# 2. TAMPILAN APLIKASI
# =========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #f7f9fc;
    }

    [data-testid="stSidebar"] {
        background-color: #eaf2fb;
    }

    [data-testid="stSidebar"] .stMarkdown h1 {
        color: #24476b;
    }

    h1, h2, h3 {
        color: #24476b;
    }

    .judul-halaman {
        color: #24476b;
        font-size: 29px;
        font-weight: 750;
        margin-bottom: 4px;
    }

    .deskripsi-halaman {
        color: #718096;
        font-size: 14px;
        margin-bottom: 22px;
    }

    .kartu-login {
        background: white;
        border: 1px solid #e5ebf2;
        border-radius: 18px;
        padding: 28px;
        box-shadow: 0 5px 20px rgba(36, 71, 107, 0.06);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5ebf2;
        padding: 18px;
        border-radius: 13px;
        min-height: 112px;
    }

    div[data-testid="stMetricValue"] {
        font-size: clamp(18px, 2vw, 27px);
        white-space: normal;
        overflow-wrap: anywhere;
        line-height: 1.25;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 14px;
    }

    div.stButton > button {
        background-color: #477da8;
        color: white;
        border-radius: 9px;
        border: none;
        min-height: 42px;
    }

    div.stButton > button:hover {
        background-color: #35658d;
        color: white;
    }

    div[data-testid="stFormSubmitButton"] button {
        background-color: #477da8;
        color: white;
        border-radius: 9px;
        min-height: 42px;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #35658d;
        color: white;
    }

    .info-kecil {
        color: #718096;
        font-size: 12px;
    }

    .brand-box {
        background: #ffffff;
        border: 1px solid #e1eaf3;
        border-radius: 14px;
        padding: 15px;
        text-align: center;
        margin-bottom: 15px;
    }

    .brand-icon {
        font-size: 42px;
        margin-bottom: 3px;
    }

    .brand-name {
        font-size: 25px;
        font-weight: 800;
        color: #24476b;
    }

    .brand-caption {
        font-size: 12px;
        color: #718096;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. FUNGSI UMUM
# =========================================================

def rupiah(nilai):
    try:
        nilai = float(nilai)

        if not np.isfinite(nilai):
            nilai = 0

    except (TypeError, ValueError):
        nilai = 0

    return "Rp " + f"{nilai:,.0f}".replace(",", ".")


def angka(nilai, default=0):
    if pd.isna(nilai):
        return default

    if isinstance(nilai, str):
        nilai = (
            nilai.strip()
            .replace("Rp", "")
            .replace("rp", "")
            .replace(" ", "")
        )

        if "." in nilai and "," in nilai:
            nilai = nilai.replace(".", "").replace(",", ".")
        elif "," in nilai:
            nilai = nilai.replace(",", ".")
        elif nilai.count(".") > 1:
            nilai = nilai.replace(".", "")

    try:
        return float(nilai)
    except (TypeError, ValueError):
        return default


def nama_bulan(bulan):
    return NAMA_BULAN[int(bulan) - 1]


def format_tanggal(tanggal):
    if pd.isna(tanggal):
        return "-"

    return pd.Timestamp(tanggal).strftime("%d-%m-%Y")


def simpan_csv(data, lokasi):
    data.to_csv(
        lokasi,
        index=False,
        encoding="utf-8-sig"
    )


def judul_halaman(judul, deskripsi):
    st.markdown(
        f'<div class="judul-halaman">{judul}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="deskripsi-halaman">{deskripsi}</div>',
        unsafe_allow_html=True
    )


def buat_kode_produk():
    if produk.empty:
        return "B001"

    angka_kode = []

    for kode in produk["kode"].astype(str):
        bagian = kode[1:]

        if bagian.isdigit():
            angka_kode.append(int(bagian))

    nomor = max(angka_kode, default=0) + 1

    return f"B{nomor:03d}"


def status_stok(stok, batas):
    if stok <= 0:
        return "Habis"

    if stok <= batas:
        return "Perlu restock"

    return "Aman"


def nama_produk(kode):
    hasil = produk.loc[produk["kode"] == kode, "nama"]

    if len(hasil):
        return hasil.iloc[0]

    return kode


def logo_aplikasi():
    kandidat = [
        "logo.png",
        "logo.jpg",
        "logo.jpeg",
        "logo.webp"
    ]

    for nama_file in kandidat:
        lokasi = BASE_DIR / nama_file

        if lokasi.exists():
            return lokasi

    return None


# =========================================================
# 4. LOGIN
# =========================================================

def halaman_login():

    st.write("")
    st.write("")
    st.write("")

    kiri, tengah, kanan = st.columns([1, 1.15, 1])

    with tengah:

        logo = logo_aplikasi()

        if logo is not None:
            st.image(
                str(logo),
                width=125
            )
        else:
            st.markdown(
                '<div class="brand-icon" style="text-align:center;">🛒</div>',
                unsafe_allow_html=True
            )

        st.markdown(
            '<div style="text-align:center;">'
            '<div class="brand-name">OmzetCast</div>'
            '<div class="brand-caption">'
            'Monitoring penjualan dan pengelolaan stok'
            '</div></div>',
            unsafe_allow_html=True
        )

        st.write("")

        with st.container(border=True):

            st.subheader("Selamat Datang")
            st.caption("Silakan masuk untuk melanjutkan.")

            with st.form("form_login"):

                username = st.text_input(
                    "Username",
                    placeholder="Masukkan username"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Masukkan password"
                )

                masuk = st.form_submit_button(
                    "Masuk ke OmzetCast",
                    use_container_width=True
                )

            if masuk:

                if (
                    username.strip() == USERNAME_ADMIN
                    and password == PASSWORD_ADMIN
                ):

                    st.session_state["login"] = True
                    st.session_state["nama_user"] = "Administrator"

                    st.rerun()

                else:
                    st.error("Username atau password salah.")

            st.divider()

            st.caption(
                "Akun awal: admin / admin123"
            )


# =========================================================
# 5. MEMBACA DATA CSV
# =========================================================

KOLOM_PENJUALAN = [
    "tanggal", "kode", "jumlah", "harga_jual", "promo"
]

KOLOM_PRODUK = [
    "kode", "nama", "kategori", "harga_jual",
    "harga_modal", "lama_datang", "stok_cadangan"
]

KOLOM_CEK_STOK = [
    "tanggal", "kode", "sisa_stok", "rusak"
]

KOLOM_RESTOCK = [
    "tanggal", "kode", "jumlah_masuk", "harga_modal"
]


def baca_csv(lokasi, kolom):

    if not lokasi.exists():

        pd.DataFrame(columns=kolom).to_csv(
            lokasi,
            index=False,
            encoding="utf-8-sig"
        )

    try:
        data = pd.read_csv(lokasi, encoding="utf-8-sig")
    except UnicodeDecodeError:
        data = pd.read_csv(lokasi, encoding="latin1")

    for nama_kolom in kolom:

        if nama_kolom not in data.columns:

            data[nama_kolom] = np.nan

    return data


def baca_semua_data():

    data_penjualan = baca_csv(
        FILE_PENJUALAN,
        KOLOM_PENJUALAN
    )

    data_produk = baca_csv(
        FILE_PRODUK,
        KOLOM_PRODUK
    )

    data_cek_stok = baca_csv(
        FILE_CEK_STOK,
        KOLOM_CEK_STOK
    )

    data_restock = baca_csv(
        FILE_RESTOCK,
        KOLOM_RESTOCK
    )

    # Tanggal
    for data in [
        data_penjualan,
        data_cek_stok,
        data_restock
    ]:

        data["tanggal"] = pd.to_datetime(
            data["tanggal"],
            errors="coerce"
        )

    # Angka penjualan
    for kolom in [
        "jumlah",
        "harga_jual",
        "promo"
    ]:

        data_penjualan[kolom] = data_penjualan[kolom].apply(
            angka
        )

    # Angka produk
    for kolom in [
        "harga_jual",
        "harga_modal",
        "lama_datang",
        "stok_cadangan"
    ]:

        data_produk[kolom] = data_produk[kolom].apply(
            angka
        )

    # Angka stok
    for kolom in [
        "sisa_stok",
        "rusak"
    ]:

        data_cek_stok[kolom] = data_cek_stok[kolom].apply(
            angka
        )

    # Angka restock
    for kolom in [
        "jumlah_masuk",
        "harga_modal"
    ]:

        data_restock[kolom] = data_restock[kolom].apply(
            angka
        )

    # Kode produk
    for data in [
        data_penjualan,
        data_produk,
        data_cek_stok,
        data_restock
    ]:

        data["kode"] = (
            data["kode"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Bersihkan data tidak valid
    data_penjualan = data_penjualan.dropna(
        subset=["tanggal"]
    ).copy()

    data_produk = data_produk[
        data_produk["kode"] != ""
    ].copy()

    data_cek_stok = data_cek_stok.dropna(
        subset=["tanggal"]
    ).copy()

    data_restock = data_restock.dropna(
        subset=["tanggal"]
    ).copy()

    # Promo dalam bentuk persentase
    data_penjualan["promo"] = (
        data_penjualan["promo"]
        .fillna(0)
        .clip(0, 100)
    )

    return (
        data_penjualan,
        data_produk,
        data_cek_stok,
        data_restock
    )


try:

    (
        penjualan,
        produk,
        cek_stok,
        restock
    ) = baca_semua_data()

except Exception as e:

    st.error(f"Gagal membaca data CSV: {e}")

    st.info(
        "Periksa kembali nama file dan kolom pada keempat CSV."
    )

    st.stop()


# =========================================================
# 6. PERHITUNGAN PENJUALAN DAN KEUANGAN
# =========================================================

def data_penjualan_lengkap():

    if penjualan.empty:
        return pd.DataFrame()

    data = penjualan.merge(
        produk[
            ["kode", "nama", "kategori", "harga_modal"]
        ],
        on="kode",
        how="left"
    )

    data["harga_modal"] = (
        data["harga_modal"].fillna(0)
    )

    data["omzet_kotor"] = (
        data["jumlah"] * data["harga_jual"]
    )

    data["potongan_promo"] = (
        data["omzet_kotor"] * data["promo"] / 100
    )

    data["omzet_bersih"] = (
        data["omzet_kotor"] - data["potongan_promo"]
    )

    data["total_modal"] = (
        data["jumlah"] * data["harga_modal"]
    )

    data["laba_kotor"] = (
        data["omzet_bersih"] - data["total_modal"]
    )

    return data


def data_omzet_harian():

    data = data_penjualan_lengkap()

    if data.empty:
        return pd.DataFrame()

    hasil = data.groupby("tanggal").agg(
        omzet_kotor=("omzet_kotor", "sum"),
        potongan_promo=("potongan_promo", "sum"),
        omzet_bersih=("omzet_bersih", "sum"),
        modal=("total_modal", "sum"),
        laba_kotor=("laba_kotor", "sum")
    ).reset_index()

    return hasil.sort_values("tanggal")


def data_omzet_bulanan():

    data = data_penjualan_lengkap()

    if data.empty:
        return pd.DataFrame()

    data["periode"] = (
        data["tanggal"].dt.to_period("M")
    )

    hasil = data.groupby("periode").agg(
        omzet_kotor=("omzet_kotor", "sum"),
        potongan_promo=("potongan_promo", "sum"),
        omzet_bersih=("omzet_bersih", "sum"),
        modal=("total_modal", "sum"),
        laba_kotor=("laba_kotor", "sum"),
        jumlah_terjual=("jumlah", "sum"),
        transaksi=("kode", "count")
    ).reset_index()

    hasil["periode_tanggal"] = (
        hasil["periode"].dt.to_timestamp()
    )

    return hasil.sort_values("periode_tanggal")


# =========================================================
# 7. PERHITUNGAN STOK TERKINI
# =========================================================

def hitung_stok_satu_produk(kode, tanggal_acuan=None):

    if tanggal_acuan is None:
        tanggal_acuan = pd.Timestamp.today().normalize()

    tanggal_acuan = pd.Timestamp(tanggal_acuan)

    cek = cek_stok[
        (cek_stok["kode"] == kode)
        & (cek_stok["tanggal"] <= tanggal_acuan)
    ].sort_values("tanggal")

    if not cek.empty:

        cek_terakhir = cek.iloc[-1]

        stok_awal = float(
            cek_terakhir["sisa_stok"]
        )

        tanggal_cek = cek_terakhir["tanggal"]

        penjualan_setelah = penjualan[
            (penjualan["kode"] == kode)
            & (penjualan["tanggal"] > tanggal_cek)
            & (penjualan["tanggal"] <= tanggal_acuan)
        ]["jumlah"].sum()

        restock_setelah = restock[
            (restock["kode"] == kode)
            & (restock["tanggal"] > tanggal_cek)
            & (restock["tanggal"] <= tanggal_acuan)
        ]["jumlah_masuk"].sum()

        stok_hitung = (
            stok_awal
            + restock_setelah
            - penjualan_setelah
        )

    else:

        jumlah_restock = restock[
            (restock["kode"] == kode)
            & (restock["tanggal"] <= tanggal_acuan)
        ]["jumlah_masuk"].sum()

        jumlah_terjual = penjualan[
            (penjualan["kode"] == kode)
            & (penjualan["tanggal"] <= tanggal_acuan)
        ]["jumlah"].sum()

        jumlah_rusak = cek[
            "rusak"
        ].sum()

        stok_hitung = (
            jumlah_restock
            - jumlah_terjual
            - jumlah_rusak
        )

        tanggal_cek = pd.NaT

    # Stok fisik tidak ditampilkan dalam angka negatif.
    # Jika ada selisih data, aplikasi menampilkan stok 0.
    stok_akhir = max(0, float(stok_hitung))

    return stok_akhir, tanggal_cek


def hitung_semua_stok():

    hasil = []

    for _, p in produk.iterrows():

        stok, tanggal_cek = hitung_stok_satu_produk(
            p["kode"]
        )

        hasil.append({
            "kode": p["kode"],
            "nama": p["nama"],
            "kategori": p["kategori"],
            "stok": stok,
            "stok_cadangan": p["stok_cadangan"],
            "lama_datang": p["lama_datang"],
            "tanggal_cek": tanggal_cek,
            "status": status_stok(
                stok,
                p["stok_cadangan"]
            )
        })

    return pd.DataFrame(hasil)


stok_terkini = hitung_semua_stok()


# =========================================================
# 8. FITUR RANDOM FOREST UNTUK PREDIKSI RESTOCK
# =========================================================

def buat_fitur_restock(p, tanggal_pesan, stok_sekarang):

    kode = p["kode"]

    tanggal_pesan = pd.Timestamp(tanggal_pesan)

    p7 = penjualan[
        (penjualan["kode"] == kode)
        & (
            penjualan["tanggal"]
            >= tanggal_pesan - pd.Timedelta(days=7)
        )
        & (penjualan["tanggal"] < tanggal_pesan)
    ]

    p14 = penjualan[
        (penjualan["kode"] == kode)
        & (
            penjualan["tanggal"]
            >= tanggal_pesan - pd.Timedelta(days=14)
        )
        & (penjualan["tanggal"] < tanggal_pesan)
    ]

    p28 = penjualan[
        (penjualan["kode"] == kode)
        & (
            penjualan["tanggal"]
            >= tanggal_pesan - pd.Timedelta(days=28)
        )
        & (penjualan["tanggal"] < tanggal_pesan)
    ]

    cek28 = cek_stok[
        (cek_stok["kode"] == kode)
        & (
            cek_stok["tanggal"]
            >= tanggal_pesan - pd.Timedelta(days=28)
        )
        & (cek_stok["tanggal"] < tanggal_pesan)
    ]

    restock_sebelumnya = restock[
        (restock["kode"] == kode)
        & (restock["tanggal"] < tanggal_pesan)
    ]

    qty7 = p7["jumlah"].sum()
    qty14 = p14["jumlah"].sum()
    qty28 = p28["jumlah"].sum()

    avg7 = qty7 / 7
    avg14 = qty14 / 14
    avg28 = qty28 / 28

    omzet28 = (
        p28["jumlah"] * p28["harga_jual"]
    ).sum()

    laba28 = (
        p28["jumlah"]
        * (p28["harga_jual"] - p["harga_modal"])
    ).sum()

    stok_cadangan = float(
        p["stok_cadangan"]
    )

    lama_datang = max(
        1,
        int(p["lama_datang"])
    )

    titik_pemesanan = (
        avg28 * lama_datang
        + stok_cadangan
    )

    if stok_cadangan > 0:
        perbandingan_stok = (
            stok_sekarang / stok_cadangan
        )
    else:
        perbandingan_stok = 0

    if len(restock_sebelumnya):

        tanggal_restock_terakhir = (
            restock_sebelumnya["tanggal"].max()
        )

        jeda_restock = (
            tanggal_pesan - tanggal_restock_terakhir
        ).days

        jumlah_restock_terakhir = (
            restock_sebelumnya.sort_values("tanggal")
            ["jumlah_masuk"]
            .iloc[-1]
        )

    else:

        jeda_restock = 999
        jumlah_restock_terakhir = 0

    # Kode produk dibuat numerik berdasarkan urutan produk.
    daftar_kode = produk["kode"].tolist()

    try:
        kode_numerik = daftar_kode.index(kode) + 1
    except ValueError:
        kode_numerik = 0

    fitur = {

        "stok_pada_pesan": stok_sekarang,

        "stok_vs_cadangan": perbandingan_stok,

        "est_hari_habis": (
            stok_sekarang / max(avg7, 0.1)
        ),

        "est_jual_lead": (
            avg7 * lama_datang
        ),

        "rop_est": titik_pemesanan,

        "qty_7h": qty7,
        "qty_14h": qty14,
        "qty_28h": qty28,

        "avg_7h": avg7,
        "avg_14h": avg14,
        "avg_28h": avg28,

        "std_28h": (
            p28["jumlah"].std()
            if len(p28) > 1 else 0
        ),

        "omzet_28h": omzet28,
        "laba_28h": laba28,

        "promo_7h": p7["promo"].sum(),
        "promo_28h": p28["promo"].sum(),

        "hari_jual_28h": (
            p28["tanggal"].nunique()
        ),

        "tren_7_28": (
            avg7 / avg28
            if avg28 > 0 else 1
        ),

        "rusak_28h": cek28["rusak"].sum(),

        "jeda_rs_sebelumnya": jeda_restock,

        "last_rs_qty": jumlah_restock_terakhir,

        "lama_datang": lama_datang,

        "stok_cadangan": stok_cadangan,

        "harga_jual": p["harga_jual"],

        "harga_modal": p["harga_modal"],

        "margin_unit": (
            p["harga_jual"] - p["harga_modal"]
        ),

        "produk_kode": kode_numerik,

        "bulan": tanggal_pesan.month,

        "minggu_ke": int(
            tanggal_pesan.isocalendar().week
        ),

        "hari_dalam_minggu": (
            tanggal_pesan.dayofweek
        )
    }

    return pd.DataFrame(
        [fitur]
    )[FITUR_MODEL]


def buat_dataset_model():

    if restock.empty:
        return pd.DataFrame()

    hasil = []

    for _, r in restock.iterrows():

        p = produk[
            produk["kode"] == r["kode"]
        ]

        if p.empty:
            continue

        p = p.iloc[0]

        lama_datang = max(
            1,
            int(p["lama_datang"])
        )

        tanggal_pesan = (
            r["tanggal"]
            - pd.Timedelta(days=lama_datang)
        )

        stok_saat_pesan, _ = hitung_stok_satu_produk(
            r["kode"],
            tanggal_pesan
        )

        fitur = buat_fitur_restock(
            p,
            tanggal_pesan,
            stok_saat_pesan
        )

        baris = fitur.iloc[0].to_dict()

        baris["target"] = float(
            r["jumlah_masuk"]
        )

        hasil.append(baris)

    if not hasil:
        return pd.DataFrame()

    return pd.DataFrame(hasil).dropna()


# =========================================================
# 9. MELATIH MODEL RANDOM FOREST
# =========================================================

@st.cache_resource(show_spinner="Menyiapkan model Random Forest...")
def latih_model(signature):

    dataset = buat_dataset_model()

    if len(dataset) < 10:

        return (
            None,
            dataset,
            None,
            None,
            None,
            None
        )

    X = dataset[FITUR_MODEL].fillna(0)

    y = dataset["target"].clip(lower=0)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        **PARAMETER_MODEL
    )

    model.fit(
        X_train,
        y_train
    )

    prediksi = np.maximum(
        model.predict(X_test),
        0
    )

    evaluasi = {
        "MAE": mean_absolute_error(
            y_test,
            prediksi
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_test,
                prediksi
            )
        ),

        "R2": (
            r2_score(y_test, prediksi)
            if len(y_test) > 1 else np.nan
        ),

        "OOB": model.oob_score_
    }

    return (
        model,
        dataset,
        evaluasi,
        X_test,
        y_test,
        prediksi
    )


signature = tuple(
    (
        str(file),
        file.stat().st_mtime_ns
    )
    for file in [
        FILE_PENJUALAN,
        FILE_PRODUK,
        FILE_CEK_STOK,
        FILE_RESTOCK
    ]
)

try:

    (
        model_restock,
        dataset_model,
        evaluasi_model,
        X_test,
        y_test,
        y_pred
    ) = latih_model(signature)

except Exception as e:

    model_restock = None
    dataset_model = pd.DataFrame()
    evaluasi_model = None
    X_test = None
    y_test = None
    y_pred = None

    pesan_model = str(e)


# =========================================================
# 10. REKOMENDASI RESTOCK
# =========================================================

def buat_rekomendasi_restock():

    hasil = []

    tanggal_sekarang = pd.Timestamp.today().normalize()

    for _, p in produk.iterrows():

        baris_stok = stok_terkini[
            stok_terkini["kode"] == p["kode"]
        ]

        if baris_stok.empty:
            continue

        stok = float(
            baris_stok.iloc[0]["stok"]
        )

        fitur = buat_fitur_restock(
            p,
            tanggal_sekarang,
            stok
        )

        avg7 = float(
            fitur.iloc[0]["avg_7h"]
        )

        avg28 = float(
            fitur.iloc[0]["avg_28h"]
        )

        titik_pemesanan = (
            avg28 * max(1, int(p["lama_datang"]))
            + p["stok_cadangan"]
        )

        hari_habis = (
            stok / max(avg7, 0.1)
        )

        if model_restock is not None:

            prediksi = max(
                0,
                float(
                    model_restock.predict(
                        fitur.fillna(0)
                    )[0]
                )
            )

            metode = "Random Forest"

        else:

            # Perhitungan alternatif jika data model belum cukup.
            prediksi = max(
                0,
                titik_pemesanan - stok
            )

            metode = "Estimasi kebutuhan stok"

        perlu = stok <= titik_pemesanan

        if perlu:

            status = "Perlu restock"

            saran = max(
                1,
                int(math.ceil(prediksi))
            )

        else:

            status = "Stok cukup"
            saran = 0

        hasil.append({

            "kode": p["kode"],

            "produk": p["nama"],

            "stok_sekarang": stok,

            "stok_cadangan": p["stok_cadangan"],

            "rata_rata_terjual": avg7,

            "estimasi_hari_habis": hari_habis,

            "titik_pemesanan": titik_pemesanan,

            "prediksi_jumlah_restock": prediksi,

            "saran_jumlah_pesan": saran,

            "status": status,

            "metode": metode,

            "estimasi_datang": (
                tanggal_sekarang
                + pd.Timedelta(
                    days=int(p["lama_datang"])
                )
            )
        })

    return pd.DataFrame(hasil)


hasil_restock = buat_rekomendasi_restock()


# =========================================================
# 11. PREDIKSI OMZET BULANAN
# =========================================================

def prediksi_omzet_bulan_depan():

    bulanan = data_omzet_bulanan()

    if bulanan.empty:
        return None

    seri = bulanan.copy()

    seri["nomor_bulan"] = (
        seri["periode_tanggal"].dt.month
    )

    seri["tren"] = np.arange(len(seri))

    seri["sin_bulan"] = np.sin(
        2 * np.pi * seri["nomor_bulan"] / 12
    )

    seri["cos_bulan"] = np.cos(
        2 * np.pi * seri["nomor_bulan"] / 12
    )

    target = (
        seri["periode_tanggal"].max()
        + pd.offsets.MonthBegin(1)
    )

    bulan_target = target.month

    if len(seri) >= 6:

        from sklearn.linear_model import Ridge

        X = seri[
            [
                "tren",
                "sin_bulan",
                "cos_bulan"
            ]
        ]

        y = seri["omzet_kotor"]

        model = Ridge(alpha=10)

        model.fit(X, y)

        fitur_target = pd.DataFrame([{

            "tren": len(seri),

            "sin_bulan": np.sin(
                2 * np.pi * bulan_target / 12
            ),

            "cos_bulan": np.cos(
                2 * np.pi * bulan_target / 12
            )
        }])

        prediksi_kotor = float(
            model.predict(fitur_target)[0]
        )

        metode = "Ridge Regression"

    else:

        prediksi_kotor = float(
            seri.tail(3)["omzet_kotor"].mean()
        )

        metode = "Rata-rata tiga bulan terakhir"

    prediksi_kotor = max(
        0,
        prediksi_kotor
    )

    # Rasio keuangan dihitung dari tiga bulan terakhir.
    historis = seri.tail(3)

    total_kotor = historis["omzet_kotor"].sum()

    if total_kotor > 0:

        rasio_diskon = (
            historis["potongan_promo"].sum()
            / total_kotor
        )

        rasio_modal = (
            historis["modal"].sum()
            / total_kotor
        )

    else:

        rasio_diskon = 0
        rasio_modal = 0

    rasio_diskon = np.clip(
        rasio_diskon,
        0,
        1
    )

    rasio_modal = np.clip(
        rasio_modal,
        0,
        1
    )

    prediksi_diskon = (
        prediksi_kotor * rasio_diskon
    )

    prediksi_bersih = (
        prediksi_kotor - prediksi_diskon
    )

    prediksi_modal = (
        prediksi_kotor * rasio_modal
    )

    prediksi_laba = (
        prediksi_bersih - prediksi_modal
    )

    return {

        "periode": target,

        "omzet_kotor": prediksi_kotor,

        "potongan_promo": prediksi_diskon,

        "omzet_bersih": prediksi_bersih,

        "modal": prediksi_modal,

        "laba_kotor": prediksi_laba,

        "rasio_diskon": rasio_diskon,

        "rasio_modal": rasio_modal,

        "metode": metode,

        "historis": bulanan
    }


hasil_prediksi_omzet = prediksi_omzet_bulan_depan()


# =========================================================
# 12. SIDEBAR DAN NAVIGASI
# =========================================================

if "login" not in st.session_state:
    st.session_state["login"] = False

if not st.session_state["login"]:

    halaman_login()
    st.stop()


with st.sidebar:

    logo = logo_aplikasi()

    if logo is not None:

        st.image(
            str(logo),
            use_container_width=True
        )

    else:

        st.markdown(
            '<div class="brand-box">'
            '<div class="brand-icon">🛒</div>'
            '<div class="brand-name">OmzetCast</div>'
            '<div class="brand-caption">'
            'Monitoring Penjualan dan Stok'
            '</div></div>',
            unsafe_allow_html=True
        )

    st.caption(
        f"Masuk sebagai {st.session_state['nama_user']}"
    )

    st.divider()

    halaman = st.radio(
        "MENU UTAMA",
        [
            "Dashboard",
            "Input Penjualan",
            "Prediksi Omzet",
            "Kelola Produk & Stok",
            "Riwayat Penjualan",
            "Evaluasi Model"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Informasi Dataset")

    st.write(
        f"Produk: **{len(produk)}**"
    )

    st.write(
        f"Penjualan: **{len(penjualan):,} baris**"
    )

    st.write(
        f"Cek stok: **{len(cek_stok):,} baris**"
    )

    st.write(
        f"Restock: **{len(restock):,} baris**"
    )

    st.divider()

    if st.button(
        "Keluar",
        use_container_width=True
    ):

        st.session_state.clear()
        st.rerun()

    st.caption(
        "OmzetCast"
    )


# =========================================================
# 13. DASHBOARD
# =========================================================

if halaman == "Dashboard":

    judul_halaman(
        "Dashboard OmzetCast",
        "Ringkasan penjualan, keuntungan, dan kondisi persediaan."
    )

    if penjualan.empty:

        st.info(
            "Belum ada data penjualan. Silakan masukkan transaksi terlebih dahulu."
        )

    else:

        data_lengkap = data_penjualan_lengkap()

        bulan_terakhir = (
            data_lengkap["tanggal"].max().to_period("M")
        )

        data_bulan = data_lengkap[
            data_lengkap["tanggal"].dt.to_period("M")
            == bulan_terakhir
        ]

        omzet_kotor = data_bulan["omzet_kotor"].sum()

        diskon = data_bulan["potongan_promo"].sum()

        omzet_bersih = data_bulan["omzet_bersih"].sum()

        laba_kotor = data_bulan["laba_kotor"].sum()

        total_transaksi = len(data_bulan)

        jumlah_perlu = (
            hasil_restock["status"] == "Perlu restock"
        ).sum() if not hasil_restock.empty else 0

        st.caption(
            f"Ringkasan bulan {nama_bulan(bulan_terakhir.month)} "
            f"{bulan_terakhir.year}"
        )

        # Dua kolom agar angka lebih mudah dibaca.
        a, b = st.columns(2)

        a.metric(
            "Omzet kotor",
            rupiah(omzet_kotor)
        )

        b.metric(
            "Potongan promo",
            rupiah(diskon)
        )

        c, d = st.columns(2)

        c.metric(
            "Omzet bersih",
            rupiah(omzet_bersih)
        )

        d.metric(
            "Laba kotor",
            rupiah(laba_kotor)
        )

        e, f = st.columns(2)

        e.metric(
            "Jumlah transaksi",
            f"{total_transaksi:,} transaksi"
        )

        f.metric(
            "Produk perlu restock",
            f"{jumlah_perlu} produk"
        )

        st.divider()

        st.subheader("Perkembangan omzet")

        harian = data_omzet_harian()

        if not harian.empty:

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=harian["tanggal"],
                    y=harian["omzet_bersih"],
                    mode="lines",
                    name="Omzet bersih",
                    line=dict(
                        color="#477da8",
                        width=2.5
                    )
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=harian["tanggal"],
                    y=harian["omzet_bersih"].rolling(7).mean(),
                    mode="lines",
                    name="Rata-rata 7 hari",
                    line=dict(
                        color="#e6a15c",
                        width=2,
                        dash="dash"
                    )
                )
            )

            fig.update_layout(
                height=370,
                template="plotly_white",
                xaxis_title="Tanggal",
                yaxis_title="Omzet bersih (Rp)",
                legend_title="",
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Garis utama menunjukkan omzet setelah potongan promo. "
                "Garis putus-putus menunjukkan rata-rata omzet selama tujuh hari."
            )

        st.divider()

        st.subheader("Perbandingan omzet per bulan")

        bulanan = data_omzet_bulanan()

        if not bulanan.empty:

            fig = px.bar(
                bulanan,
                x="periode_tanggal",
                y="omzet_bersih",
                text_auto=".2s",
                labels={
                    "periode_tanggal": "Bulan",
                    "omzet_bersih": "Omzet bersih"
                },
                color_discrete_sequence=["#77a6c9"]
            )

            fig.update_layout(
                height=350,
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Produk yang perlu diperhatikan")

        if not hasil_restock.empty:

            perlu = hasil_restock[
                hasil_restock["status"] == "Perlu restock"
            ].copy()

            if not perlu.empty:

                tampil = perlu[
                    [
                        "produk",
                        "stok_sekarang",
                        "titik_pemesanan",
                        "saran_jumlah_pesan",
                        "estimasi_datang"
                    ]
                ].copy()

                tampil["estimasi_datang"] = (
                    tampil["estimasi_datang"].apply(
                        format_tanggal
                    )
                )

                tampil.columns = [
                    "Produk",
                    "Stok sekarang",
                    "Batas pemesanan",
                    "Saran jumlah pesan",
                    "Estimasi barang datang"
                ]

                st.dataframe(
                    tampil,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.success(
                    "Semua produk masih berada dalam kondisi stok cukup."
                )


# =========================================================
# 14. INPUT PENJUALAN
# =========================================================

elif halaman == "Input Penjualan":

    judul_halaman(
        "Input Penjualan",
        "Catat transaksi penjualan agar omzet dan stok selalu diperbarui."
    )

    if produk.empty:

        st.warning(
            "Belum ada produk. Tambahkan produk terlebih dahulu."
        )

    else:

        st.info(
            "Pilih produk, masukkan jumlah terjual, dan tentukan apakah transaksi menggunakan promo."
        )

        # Checkbox dibuat di luar form agar pilihan promo
        # langsung menampilkan kolom persentase.
        promo_aktif = st.checkbox(
            "Penjualan menggunakan promo?"
        )

        if promo_aktif:

            persentase_promo = st.number_input(
                "Persentase potongan promo (%)",
                min_value=0.0,
                max_value=100.0,
                value=10.0,
                step=1.0
            )

        else:

            persentase_promo = 0.0

        with st.form("form_penjualan", clear_on_submit=True):

            tanggal_jual = st.date_input(
                "Tanggal penjualan",
                value=date.today(),
                max_value=date.today()
            )

            pilihan_produk = st.selectbox(
                "Produk",
                produk["kode"].tolist(),
                format_func=lambda x: (
                    f"{x} - {nama_produk(x)}"
                )
            )

            p = produk[
                produk["kode"] == pilihan_produk
            ].iloc[0]

            stok_produk, _ = hitung_stok_satu_produk(
                pilihan_produk
            )

            st.caption(
                f"Stok tersedia saat ini: {stok_produk:,.0f} unit"
            )

            jumlah = st.number_input(
                "Jumlah terjual",
                min_value=1,
                value=1,
                step=1
            )

            harga_jual = st.number_input(
                "Harga jual per unit",
                min_value=0,
                value=int(p["harga_jual"]),
                step=500
            )

            total_kotor = (
                jumlah * harga_jual
            )

            total_diskon = (
                total_kotor * persentase_promo / 100
            )

            total_bersih = (
                total_kotor - total_diskon
            )

            st.divider()

            st.write(
                f"**Omzet kotor:** {rupiah(total_kotor)}"
            )

            st.write(
                f"**Potongan promo:** {rupiah(total_diskon)}"
            )

            st.write(
                f"**Total setelah promo:** {rupiah(total_bersih)}"
            )

            simpan = st.form_submit_button(
                "Simpan Penjualan",
                use_container_width=True
            )

            if simpan:

                if jumlah > stok_produk:

                    st.error(
                        f"Stok tidak mencukupi. "
                        f"Stok tersedia hanya {stok_produk:,.0f} unit."
                    )

                elif harga_jual <= 0:

                    st.error(
                        "Harga jual harus lebih dari nol."
                    )

                else:

                    baris_baru = pd.DataFrame([{

                        "tanggal": pd.Timestamp(
                            tanggal_jual
                        ).strftime("%Y-%m-%d"),

                        "kode": pilihan_produk,

                        "jumlah": int(jumlah),

                        "harga_jual": float(harga_jual),

                        "promo": float(persentase_promo)

                    }])

                    data_baru = pd.concat(
                        [
                            penjualan,
                            baris_baru
                        ],
                        ignore_index=True
                    )

                    simpan_csv(
                        data_baru,
                        FILE_PENJUALAN
                    )

                    st.success(
                        "Penjualan berhasil disimpan."
                    )

                    st.rerun()

        st.divider()

        st.subheader("Penjualan terbaru")

        if not penjualan.empty:

            terbaru = (
                data_penjualan_lengkap()
                .sort_values("tanggal", ascending=False)
                .head(15)
            )

            tampil = terbaru[
                [
                    "tanggal",
                    "nama",
                    "jumlah",
                    "harga_jual",
                    "promo",
                    "omzet_bersih"
                ]
            ].copy()

            tampil.columns = [
                "Tanggal",
                "Produk",
                "Jumlah",
                "Harga jual",
                "Promo (%)",
                "Omzet bersih"
            ]

            tampil["Tanggal"] = (
                tampil["Tanggal"].apply(format_tanggal)
            )

            tampil["Harga jual"] = (
                tampil["Harga jual"].apply(rupiah)
            )

            tampil["Omzet bersih"] = (
                tampil["Omzet bersih"].apply(rupiah)
            )

            st.dataframe(
                tampil,
                use_container_width=True,
                hide_index=True
            )


# =========================================================
# 15. PREDIKSI OMZET
# =========================================================

elif halaman == "Prediksi Omzet":

    judul_halaman(
        "Prediksi Omzet dan Keuntungan",
        "Lihat perkiraan pemasukan, potongan promo, modal, dan laba yang mungkin diperoleh."
    )

    if hasil_prediksi_omzet is None:

        st.warning(
            "Data penjualan belum tersedia sehingga prediksi belum dapat dihitung."
        )

    else:

        hasil = hasil_prediksi_omzet

        periode = hasil["periode"]

        st.subheader(
            f"Perkiraan keuangan {nama_bulan(periode.month)} {periode.year}"
        )

        st.info(
            "Prediksi omzet dihitung dari pola omzet kotor bulanan. "
            "Potongan promo dan modal diperkirakan menggunakan rasio "
            "rata-rata tiga bulan terakhir."
        )

        st.caption(
            f"Metode prediksi omzet: {hasil['metode']}"
        )

        st.divider()

        # Biaya operasional dapat disesuaikan oleh pengguna.
        st.subheader("Biaya operasional")

        biaya_operasional = st.number_input(
            "Perkiraan biaya operasional per bulan (Rp)",
            min_value=0,
            value=0,
            step=100000,
            help="Contoh biaya listrik, sewa, transportasi, dan biaya lainnya."
        )

        # Perhitungan akhir
        laba_bersih = (
            hasil["laba_kotor"] - biaya_operasional
        )

        st.divider()

        st.subheader("Rincian perkiraan keuangan")

        a, b = st.columns(2)

        a.metric(
            "1. Omzet kotor",
            rupiah(hasil["omzet_kotor"])
        )

        b.metric(
            "2. Potongan promo",
            rupiah(hasil["potongan_promo"])
        )

        c, d = st.columns(2)

        c.metric(
            "3. Omzet bersih",
            rupiah(hasil["omzet_bersih"])
        )

        d.metric(
            "4. Modal barang",
            rupiah(hasil["modal"])
        )

        e, f = st.columns(2)

        e.metric(
            "5. Laba kotor",
            rupiah(hasil["laba_kotor"])
        )

        f.metric(
            "6. Biaya operasional",
            rupiah(biaya_operasional)
        )

        st.divider()

        st.metric(
            "7. Perkiraan laba bersih",
            rupiah(laba_bersih)
        )

        if laba_bersih > 0:

            st.success(
                "Perkiraan pendapatan setelah dikurangi modal dan biaya operasional masih positif."
            )

        elif laba_bersih < 0:

            st.warning(
                "Perkiraan laba bersih negatif. Periksa kembali biaya operasional, harga jual, dan modal barang."
            )

        else:

            st.info(
                "Perkiraan pendapatan berada pada titik impas."
            )

        st.divider()

        st.subheader("Alur perhitungan uang")

        fig = go.Figure(
            go.Waterfall(

                orientation="v",

                measure=[
                    "relative",
                    "relative",
                    "total",
                    "relative",
                    "total",
                    "relative",
                    "total"
                ],

                x=[
                    "Omzet kotor",
                    "Potongan promo",
                    "Omzet bersih",
                    "Modal barang",
                    "Laba kotor",
                    "Biaya operasional",
                    "Laba bersih"
                ],

                y=[
                    hasil["omzet_kotor"],
                    -hasil["potongan_promo"],
                    0,
                    -hasil["modal"],
                    0,
                    -biaya_operasional,
                    0
                ],

                text=[
                    rupiah(hasil["omzet_kotor"]),
                    rupiah(hasil["potongan_promo"]),
                    rupiah(hasil["omzet_bersih"]),
                    rupiah(hasil["modal"]),
                    rupiah(hasil["laba_kotor"]),
                    rupiah(biaya_operasional),
                    rupiah(laba_bersih)
                ],

                textposition="outside",

                connector={
                    "line": {
                        "color": "#aab7c4"
                    }
                }
            )
        )

        fig.update_layout(
            height=480,
            template="plotly_white",
            showlegend=False,
            yaxis_title="Nilai rupiah",
            xaxis_title="Tahapan perhitungan"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Cara membaca: omzet kotor dikurangi potongan promo menjadi omzet bersih. "
            "Omzet bersih dikurangi modal barang menjadi laba kotor. "
            "Laba kotor dikurangi biaya operasional menjadi laba bersih."
        )

        st.divider()

        st.subheader("Perbandingan omzet historis dan prediksi")

        historis = hasil["historis"].tail(12).copy()

        historis["label"] = (
            historis["periode_tanggal"].dt.strftime("%b %Y")
        )

        grafik = pd.DataFrame({

            "Periode": historis["label"].tolist()
            + [
                f"Prediksi {nama_bulan(periode.month)}"
            ],

            "Omzet kotor": historis["omzet_kotor"].tolist()
            + [
                hasil["omzet_kotor"]
            ]

        })

        fig = px.bar(
            grafik,
            x="Periode",
            y="Omzet kotor",
            color_discrete_sequence=["#77a6c9"],
            labels={
                "Omzet kotor": "Omzet kotor (Rp)"
            }
        )

        fig.update_layout(
            height=370,
            template="plotly_white",
            xaxis_tickangle=-30
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        with st.expander("Lihat dasar perhitungan prediksi"):

            st.write(
                f"Rasio potongan promo dari tiga bulan terakhir: "
                f"{hasil['rasio_diskon'] * 100:.2f}%"
            )

            st.write(
                f"Rasio modal terhadap omzet kotor: "
                f"{hasil['rasio_modal'] * 100:.2f}%"
            )

            st.write(
                f"Metode prediksi: {hasil['metode']}"
            )

            st.write(
                "Angka biaya operasional dimasukkan secara manual. "
                "Karena biaya operasional belum tersedia sebagai kolom pada CSV, "
                "nilai tersebut tidak dipelajari langsung oleh model."
            )

            st.warning(
                "Prediksi merupakan perkiraan berdasarkan data historis, "
                "bukan jaminan omzet yang akan diperoleh."
            )


# =========================================================
# 16. KELOLA PRODUK, STOK, DAN RESTOCK
# =========================================================

elif halaman == "Kelola Produk & Stok":

    judul_halaman(
        "Kelola Produk dan Persediaan",
        "Semua pengelolaan produk, stok, dan restock tersedia dalam satu menu."
    )

    tab_produk, tab_stok, tab_restock = st.tabs([
        "📦 Produk",
        "📊 Stok",
        "🚚 Restock"
    ])

    # -----------------------------------------------------
    # TAB PRODUK
    # -----------------------------------------------------

    with tab_produk:

        st.subheader("Daftar produk")

        if produk.empty:

            st.info("Belum ada produk.")

        else:

            tampil_produk = produk.copy()

            tampil_produk["margin"] = (
                tampil_produk["harga_jual"]
                - tampil_produk["harga_modal"]
            )

            tampil_produk = tampil_produk[
                [
                    "kode",
                    "nama",
                    "kategori",
                    "harga_jual",
                    "harga_modal",
                    "margin",
                    "lama_datang",
                    "stok_cadangan"
                ]
            ].copy()

            tampil_produk.columns = [
                "Kode",
                "Nama produk",
                "Kategori",
                "Harga jual",
                "Harga modal",
                "Margin/unit",
                "Lama datang",
                "Stok cadangan"
            ]

            for kolom in [
                "Harga jual",
                "Harga modal",
                "Margin/unit"
            ]:

                tampil_produk[kolom] = (
                    tampil_produk[kolom].apply(rupiah)
                )

            st.dataframe(
                tampil_produk,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Tambah produk")

        with st.form(
            "form_tambah_produk",
            clear_on_submit=True
        ):

            nama_baru = st.text_input(
                "Nama produk"
            )

            kategori_baru = st.selectbox(
                "Kategori",
                KATEGORI_PRODUK
            )

            a, b = st.columns(2)

            harga_jual_baru = a.number_input(
                "Harga jual (Rp)",
                min_value=0,
                step=500
            )

            harga_modal_baru = b.number_input(
                "Harga modal (Rp)",
                min_value=0,
                step=500
            )

            c, d = st.columns(2)

            stok_awal = c.number_input(
                "Stok awal",
                min_value=0,
                step=1
            )

            stok_cadangan_baru = d.number_input(
                "Stok cadangan",
                min_value=0,
                step=1
            )

            lama_datang_baru = st.number_input(
                "Lama pengiriman (hari)",
                min_value=1,
                value=1,
                step=1
            )

            simpan_produk = st.form_submit_button(
                "Simpan produk",
                use_container_width=True
            )

            if simpan_produk:

                if not nama_baru.strip():

                    st.error(
                        "Nama produk harus diisi."
                    )

                elif harga_jual_baru <= 0:

                    st.error(
                        "Harga jual harus lebih dari nol."
                    )

                elif (
                    produk["nama"]
                    .astype(str)
                    .str.lower()
                    .eq(nama_baru.strip().lower())
                    .any()
                ):

                    st.error(
                        "Nama produk sudah tersedia."
                    )

                else:

                    kode_baru = buat_kode_produk()

                    baris_produk = pd.DataFrame([{

                        "kode": kode_baru,

                        "nama": nama_baru.strip(),

                        "kategori": kategori_baru,

                        "harga_jual": harga_jual_baru,

                        "harga_modal": harga_modal_baru,

                        "lama_datang": int(lama_datang_baru),

                        "stok_cadangan": int(stok_cadangan_baru)

                    }])

                    simpan_csv(
                        pd.concat(
                            [produk, baris_produk],
                            ignore_index=True
                        ),
                        FILE_PRODUK
                    )

                    # Stok awal disimpan sebagai pemeriksaan fisik.
                    if stok_awal > 0:

                        baris_stok = pd.DataFrame([{

                            "tanggal": date.today().isoformat(),

                            "kode": kode_baru,

                            "sisa_stok": int(stok_awal),

                            "rusak": 0

                        }])

                        simpan_csv(
                            pd.concat(
                                [cek_stok, baris_stok],
                                ignore_index=True
                            ),
                            FILE_CEK_STOK
                        )

                    st.success(
                        f"Produk berhasil ditambahkan dengan kode {kode_baru}."
                    )

                    st.rerun()

        st.divider()

        st.subheader("Edit atau hapus produk")

        if not produk.empty:

            pilihan_edit = st.selectbox(
                "Pilih produk",
                produk["kode"].tolist(),
                format_func=lambda x: (
                    f"{x} - {nama_produk(x)}"
                ),
                key="pilihan_edit_produk"
            )

            p_edit = produk[
                produk["kode"] == pilihan_edit
            ].iloc[0]

            with st.form(
                "form_edit_produk"
            ):

                nama_edit = st.text_input(
                    "Nama produk",
                    value=str(p_edit["nama"])
                )

                kategori_edit = st.selectbox(
                    "Kategori produk",
                    KATEGORI_PRODUK,
                    index=(
                        KATEGORI_PRODUK.index(p_edit["kategori"])
                        if p_edit["kategori"] in KATEGORI_PRODUK
                        else 0
                    )
                )

                a, b = st.columns(2)

                harga_jual_edit = a.number_input(
                    "Harga jual",
                    min_value=0,
                    value=int(p_edit["harga_jual"]),
                    step=500
                )

                harga_modal_edit = b.number_input(
                    "Harga modal",
                    min_value=0,
                    value=int(p_edit["harga_modal"]),
                    step=500
                )

                c, d = st.columns(2)

                lama_edit = c.number_input(
                    "Lama datang",
                    min_value=1,
                    value=max(1, int(p_edit["lama_datang"])),
                    step=1
                )

                cadangan_edit = d.number_input(
                    "Stok cadangan",
                    min_value=0,
                    value=int(p_edit["stok_cadangan"]),
                    step=1
                )

                simpan_edit = st.form_submit_button(
                    "Simpan perubahan produk",
                    use_container_width=True
                )

                if simpan_edit:

                    if not nama_edit.strip():

                        st.error(
                            "Nama produk tidak boleh kosong."
                        )

                    else:

                        data_edit = produk.copy()

                        indeks = (
                            data_edit["kode"] == pilihan_edit
                        )

                        data_edit.loc[indeks, "nama"] = (
                            nama_edit.strip()
                        )

                        data_edit.loc[indeks, "kategori"] = (
                            kategori_edit
                        )

                        data_edit.loc[indeks, "harga_jual"] = (
                            harga_jual_edit
                        )

                        data_edit.loc[indeks, "harga_modal"] = (
                            harga_modal_edit
                        )

                        data_edit.loc[indeks, "lama_datang"] = (
                            lama_edit
                        )

                        data_edit.loc[indeks, "stok_cadangan"] = (
                            cadangan_edit
                        )

                        simpan_csv(
                            data_edit,
                            FILE_PRODUK
                        )

                        st.success(
                            "Informasi produk berhasil diperbarui."
                        )

                        st.rerun()

            with st.expander("Hapus produk"):

                st.warning(
                    "Produk yang sudah memiliki riwayat penjualan, cek stok, "
                    "atau restock tidak dapat dihapus agar riwayat tetap aman."
                )

                yakin_hapus = st.checkbox(
                    "Saya yakin ingin menghapus produk ini.",
                    key=f"yakin_hapus_produk_{pilihan_edit}"
                )

                if st.button(
                    "Hapus produk",
                    disabled=not yakin_hapus,
                    key=f"hapus_produk_{pilihan_edit}"
                ):

                    pernah_digunakan = (
                        (penjualan["kode"] == pilihan_edit).any()
                        or (cek_stok["kode"] == pilihan_edit).any()
                        or (restock["kode"] == pilihan_edit).any()
                    )

                    if pernah_digunakan:

                        st.error(
                            "Produk tidak dapat dihapus karena sudah digunakan dalam riwayat data."
                        )

                    else:

                        data_baru = produk[
                            produk["kode"] != pilihan_edit
                        ].copy()

                        simpan_csv(
                            data_baru,
                            FILE_PRODUK
                        )

                        st.success(
                            "Produk berhasil dihapus."
                        )

                        st.rerun()


    # -----------------------------------------------------
    # TAB STOK
    # -----------------------------------------------------

    with tab_stok:

        st.subheader("Ringkasan persediaan")

        jumlah_habis = (
            stok_terkini["status"] == "Habis"
        ).sum() if not stok_terkini.empty else 0

        jumlah_menipis = (
            stok_terkini["status"] == "Perlu restock"
        ).sum() if not stok_terkini.empty else 0

        jumlah_aman = (
            stok_terkini["status"] == "Aman"
        ).sum() if not stok_terkini.empty else 0

        a, b, c = st.columns(3)

        a.metric(
            "Stok habis",
            f"{jumlah_habis} produk"
        )

        b.metric(
            "Stok menipis",
            f"{jumlah_menipis} produk"
        )

        c.metric(
            "Stok aman",
            f"{jumlah_aman} produk"
        )

        st.divider()

        st.subheader("Kondisi stok setiap produk")

        if not stok_terkini.empty:

            tampil_stok = stok_terkini.copy()

            tampil_stok["tanggal_cek"] = (
                tampil_stok["tanggal_cek"].apply(
                    format_tanggal
                )
            )

            tampil_stok = tampil_stok[
                [
                    "kode",
                    "nama",
                    "stok",
                    "stok_cadangan",
                    "tanggal_cek",
                    "status"
                ]
            ]

            tampil_stok.columns = [
                "Kode",
                "Produk",
                "Stok tersedia",
                "Stok cadangan",
                "Cek fisik terakhir",
                "Status"
            ]

            st.dataframe(
                tampil_stok,
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Stok tersedia dihitung dari pemeriksaan fisik terakhir, "
            "ditambah barang masuk dan dikurangi penjualan setelah pemeriksaan."
        )

        st.divider()

        st.subheader("Input pemeriksaan stok fisik")

        with st.form(
            "form_cek_stok",
            clear_on_submit=True
        ):

            tanggal_cek = st.date_input(
                "Tanggal pemeriksaan",
                value=date.today()
            )

            kode_cek = st.selectbox(
                "Produk",
                produk["kode"].tolist(),
                format_func=lambda x: (
                    f"{x} - {nama_produk(x)}"
                )
            )

            sisa_stok = st.number_input(
                "Jumlah stok fisik yang benar",
                min_value=0,
                step=1
            )

            jumlah_rusak = st.number_input(
                "Jumlah barang rusak sejak pemeriksaan sebelumnya",
                min_value=0,
                step=1
            )

            simpan_cek = st.form_submit_button(
                "Simpan pemeriksaan",
                use_container_width=True
            )

            if simpan_cek:

                baris_cek = pd.DataFrame([{

                    "tanggal": tanggal_cek.isoformat(),

                    "kode": kode_cek,

                    "sisa_stok": int(sisa_stok),

                    "rusak": int(jumlah_rusak)

                }])

                simpan_csv(
                    pd.concat(
                        [cek_stok, baris_cek],
                        ignore_index=True
                    ),
                    FILE_CEK_STOK
                )

                st.success(
                    "Pemeriksaan stok berhasil disimpan."
                )

                st.rerun()

        st.divider()

        st.subheader("Riwayat pemeriksaan stok")

        if not cek_stok.empty:

            riwayat_cek = cek_stok.copy()

            riwayat_cek["label"] = (
                riwayat_cek["tanggal"].dt.strftime("%d-%m-%Y")
                + " | "
                + riwayat_cek["kode"].astype(str)
                + " | Sisa "
                + riwayat_cek["sisa_stok"].astype(str)
            )

            pilihan_cek = st.selectbox(
                "Pilih data pemeriksaan yang ingin diperbaiki",
                riwayat_cek.index.tolist(),
                format_func=lambda i: (
                    riwayat_cek.loc[i, "label"]
                )
            )

            baris_cek = riwayat_cek.loc[pilihan_cek]

            with st.form(
                "form_edit_cek_stok"
            ):

                tanggal_edit_cek = st.date_input(
                    "Tanggal pemeriksaan",
                    value=baris_cek["tanggal"].date()
                )

                produk_edit_cek = st.selectbox(
                    "Produk",
                    produk["kode"].tolist(),
                    index=produk["kode"].tolist().index(
                        baris_cek["kode"]
                    )
                )

                sisa_edit_cek = st.number_input(
                    "Sisa stok fisik",
                    min_value=0,
                    value=int(baris_cek["sisa_stok"]),
                    step=1
                )

                rusak_edit_cek = st.number_input(
                    "Jumlah rusak",
                    min_value=0,
                    value=int(baris_cek["rusak"]),
                    step=1
                )

                simpan_edit_cek = st.form_submit_button(
                    "Simpan perubahan pemeriksaan",
                    use_container_width=True
                )

                if simpan_edit_cek:

                    data_cek_baru = cek_stok.copy()

                    data_cek_baru.loc[
                        pilihan_cek,
                        "tanggal"
                    ] = pd.Timestamp(
                        tanggal_edit_cek
                    )

                    data_cek_baru.loc[
                        pilihan_cek,
                        "kode"
                    ] = produk_edit_cek

                    data_cek_baru.loc[
                        pilihan_cek,
                        "sisa_stok"
                    ] = sisa_edit_cek

                    data_cek_baru.loc[
                        pilihan_cek,
                        "rusak"
                    ] = rusak_edit_cek

                    simpan_csv(
                        data_cek_baru,
                        FILE_CEK_STOK
                    )

                    st.success(
                        "Data pemeriksaan berhasil diperbarui."
                    )

                    st.rerun()

            with st.expander("Hapus data pemeriksaan"):

                yakin_hapus_cek = st.checkbox(
                    "Saya yakin ingin menghapus data pemeriksaan ini.",
                    key=f"yakin_cek_{pilihan_cek}"
                )

                if st.button(
                    "Hapus pemeriksaan",
                    disabled=not yakin_hapus_cek,
                    key=f"hapus_cek_{pilihan_cek}"
                ):

                    data_cek_baru = cek_stok.drop(
                        index=pilihan_cek
                    ).copy()

                    simpan_csv(
                        data_cek_baru,
                        FILE_CEK_STOK
                    )

                    st.success(
                        "Data pemeriksaan berhasil dihapus."
                    )

                    st.rerun()


    # -----------------------------------------------------
    # TAB RESTOCK
    # -----------------------------------------------------

    with tab_restock:

        st.subheader("Rekomendasi restock")

        if not hasil_restock.empty:

            tampil_restock = hasil_restock.copy()

            tampil_restock["estimasi_datang"] = (
                tampil_restock["estimasi_datang"].apply(
                    format_tanggal
                )
            )

            tampil_restock = tampil_restock[
                [
                    "produk",
                    "stok_sekarang",
                    "rata_rata_terjual",
                    "estimasi_hari_habis",
                    "saran_jumlah_pesan",
                    "estimasi_datang",
                    "status"
                ]
            ]

            tampil_restock.columns = [
                "Produk",
                "Stok sekarang",
                "Rata-rata terjual/hari",
                "Estimasi hari habis",
                "Saran jumlah pesan",
                "Estimasi barang datang",
                "Status"
            ]

            st.dataframe(
                tampil_restock,
                use_container_width=True,
                hide_index=True
            )

        if model_restock is None:

            st.info(
                "Data restock yang memenuhi syarat belum cukup untuk "
                "melatih Random Forest. Untuk sementara, rekomendasi "
                "menggunakan estimasi kebutuhan stok."
            )

        else:

            st.success(
                "Rekomendasi jumlah restock menggunakan model Random Forest "
                "dari dataset pada notebook algoritma.ipynb."
            )

        st.divider()

        st.subheader("Input barang masuk")

        if produk.empty:

            st.warning(
                "Tambahkan produk terlebih dahulu."
            )

        else:

            with st.form(
                "form_restock",
                clear_on_submit=True
            ):

                tanggal_restock = st.date_input(
                    "Tanggal barang masuk",
                    value=date.today()
                )

                kode_restock = st.selectbox(
                    "Produk",
                    produk["kode"].tolist(),
                    format_func=lambda x: (
                        f"{x} - {nama_produk(x)}"
                    )
                )

                p_restock = produk[
                    produk["kode"] == kode_restock
                ].iloc[0]

                jumlah_masuk = st.number_input(
                    "Jumlah barang masuk",
                    min_value=1,
                    value=1,
                    step=1
                )

                harga_modal_restock = st.number_input(
                    "Harga modal per unit",
                    min_value=0,
                    value=int(p_restock["harga_modal"]),
                    step=500
                )

                simpan_restock = st.form_submit_button(
                    "Simpan barang masuk",
                    use_container_width=True
                )

                if simpan_restock:

                    baris_restock = pd.DataFrame([{

                        "tanggal": tanggal_restock.isoformat(),

                        "kode": kode_restock,

                        "jumlah_masuk": int(jumlah_masuk),

                        "harga_modal": float(harga_modal_restock)

                    }])

                    simpan_csv(
                        pd.concat(
                            [restock, baris_restock],
                            ignore_index=True
                        ),
                        FILE_RESTOCK
                    )

                    st.success(
                        "Barang masuk berhasil dicatat."
                    )

                    st.rerun()

        st.divider()

        st.subheader("Riwayat barang masuk")

        if not restock.empty:

            riwayat = restock.merge(
                produk[["kode", "nama"]],
                on="kode",
                how="left"
            )

            riwayat["total_modal"] = (
                riwayat["jumlah_masuk"]
                * riwayat["harga_modal"]
            )

            riwayat = riwayat.sort_values(
                "tanggal",
                ascending=False
            ).head(50)

            tampil_riwayat = riwayat[
                [
                    "tanggal",
                    "kode",
                    "nama",
                    "jumlah_masuk",
                    "harga_modal",
                    "total_modal"
                ]
            ].copy()

            tampil_riwayat.columns = [
                "Tanggal",
                "Kode",
                "Produk",
                "Jumlah masuk",
                "Modal/unit",
                "Total modal"
            ]

            tampil_riwayat["Tanggal"] = (
                tampil_riwayat["Tanggal"].apply(format_tanggal)
            )

            tampil_riwayat["Modal/unit"] = (
                tampil_riwayat["Modal/unit"].apply(rupiah)
            )

            tampil_riwayat["Total modal"] = (
                tampil_riwayat["Total modal"].apply(rupiah)
            )

            st.dataframe(
                tampil_riwayat,
                use_container_width=True,
                hide_index=True
            )


# =========================================================
# 17. RIWAYAT PENJUALAN
# =========================================================

elif halaman == "Riwayat Penjualan":

    judul_halaman(
        "Riwayat Penjualan",
        "Lihat transaksi yang sudah tercatat dan ringkasan nilai penjualannya."
    )

    if penjualan.empty:

        st.info(
            "Belum terdapat riwayat penjualan."
        )

    else:

        data = data_penjualan_lengkap()

        kolom1, kolom2 = st.columns(2)

        tanggal_awal = kolom1.date_input(
            "Dari tanggal",
            value=data["tanggal"].min().date()
        )

        tanggal_akhir = kolom2.date_input(
            "Sampai tanggal",
            value=data["tanggal"].max().date()
        )

        if tanggal_awal > tanggal_akhir:

            st.error(
                "Tanggal awal tidak boleh melewati tanggal akhir."
            )

        else:

            filter_data = data[
                (data["tanggal"] >= pd.Timestamp(tanggal_awal))
                & (
                    data["tanggal"]
                    < pd.Timestamp(tanggal_akhir)
                    + pd.Timedelta(days=1)
                )
            ].copy()

            omzet_kotor = filter_data["omzet_kotor"].sum()

            potongan = filter_data["potongan_promo"].sum()

            omzet_bersih = filter_data["omzet_bersih"].sum()

            modal = filter_data["total_modal"].sum()

            laba = filter_data["laba_kotor"].sum()

            a, b = st.columns(2)

            a.metric(
                "Omzet kotor",
                rupiah(omzet_kotor)
            )

            b.metric(
                "Potongan promo",
                rupiah(potongan)
            )

            c, d = st.columns(2)

            c.metric(
                "Omzet bersih",
                rupiah(omzet_bersih)
            )

            d.metric(
                "Modal barang",
                rupiah(modal)
            )

            st.metric(
                "Laba kotor",
                rupiah(laba)
            )

            st.divider()

            st.subheader("Daftar transaksi")

            tampil = filter_data[
                [
                    "tanggal",
                    "kode",
                    "nama",
                    "jumlah",
                    "harga_jual",
                    "promo",
                    "omzet_kotor",
                    "potongan_promo",
                    "omzet_bersih"
                ]
            ].copy()

            tampil.columns = [
                "Tanggal",
                "Kode",
                "Produk",
                "Jumlah",
                "Harga jual",
                "Promo (%)",
                "Omzet kotor",
                "Potongan",
                "Omzet bersih"
            ]

            tampil["Tanggal"] = (
                tampil["Tanggal"].apply(format_tanggal)
            )

            for kolom in [
                "Harga jual",
                "Omzet kotor",
                "Potongan",
                "Omzet bersih"
            ]:

                tampil[kolom] = (
                    tampil[kolom].apply(rupiah)
                )

            st.dataframe(
                tampil,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Unduh riwayat penjualan",
                data=filter_data.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="riwayat_penjualan.csv",
                mime="text/csv",
                use_container_width=True
            )


# =========================================================
# 18. EVALUASI MODEL RANDOM FOREST
# =========================================================

elif halaman == "Evaluasi Model":

    judul_halaman(
        "Evaluasi Model Random Forest",
        "Lihat kemampuan model dalam memperkirakan jumlah barang yang perlu direstock."
    )

    st.info(
        "Halaman ini mengevaluasi model Random Forest untuk prediksi jumlah restock. "
        "Model ini berbeda dari prediksi omzet pada menu Prediksi Omzet."
    )

    if model_restock is None or evaluasi_model is None:

        st.warning(
            "Data restock belum mencukupi untuk evaluasi model. "
            "Diperlukan minimal 10 data restock yang dapat digunakan."
        )

        st.write(
            f"Jumlah data yang berhasil dibentuk: {len(dataset_model)} baris."
        )

    else:

        a, b = st.columns(2)

        a.metric(
            "MAE",
            f"{evaluasi_model['MAE']:.2f} unit"
        )

        b.metric(
            "RMSE",
            f"{evaluasi_model['RMSE']:.2f} unit"
        )

        c, d = st.columns(2)

        c.metric(
            "R²",
            f"{evaluasi_model['R2']:.4f}"
        )

        d.metric(
            "OOB R²",
            f"{evaluasi_model['OOB']:.4f}"
        )

        st.caption(
            "MAE dan RMSE menunjukkan rata-rata kesalahan prediksi dalam satuan unit. "
            "Semakin kecil nilainya, semakin dekat prediksi dengan jumlah aktual. "
            "R² menunjukkan kemampuan model menjelaskan variasi jumlah restock."
        )

        st.divider()

        st.subheader("Perbandingan jumlah aktual dan prediksi")

        perbandingan = pd.DataFrame({

            "Aktual": y_test.values,

            "Prediksi": y_pred

        })

        batas = max(
            float(perbandingan["Aktual"].max()),
            float(perbandingan["Prediksi"].max()),
            1
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=perbandingan["Aktual"],
                y=perbandingan["Prediksi"],
                mode="markers",
                name="Hasil prediksi",
                marker=dict(
                    color="#477da8",
                    size=9,
                    opacity=0.75
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[0, batas],
                y=[0, batas],
                mode="lines",
                name="Prediksi ideal",
                line=dict(
                    color="#df8b75",
                    dash="dash"
                )
            )
        )

        fig.update_layout(
            height=400,
            template="plotly_white",
            xaxis_title="Jumlah restock aktual",
            yaxis_title="Jumlah restock prediksi"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Titik yang semakin dekat dengan garis putus-putus menunjukkan hasil prediksi yang semakin mendekati jumlah aktual."
        )

        st.divider()

        with st.expander("Lihat detail hasil pengujian"):

            hasil_uji = pd.DataFrame({

                "Jumlah aktual": y_test.values,

                "Jumlah prediksi": np.round(
                    y_pred,
                    2
                ),

                "Selisih": np.round(
                    y_test.values - y_pred,
                    2
                )

            })

            st.dataframe(
                hasil_uji,
                use_container_width=True,
                hide_index=True
            )

        with st.expander("Lihat fitur yang digunakan model"):

            importance = pd.DataFrame({

                "Fitur": FITUR_MODEL,

                "Importance": model_restock.feature_importances_

            }).sort_values(
                "Importance",
                ascending=False
            ).head(10)

            fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Fitur",
                orientation="h",
                color_discrete_sequence=["#77a6c9"]
            )

            fig.update_layout(
                height=420,
                template="plotly_white",
                xaxis_title="Tingkat kepentingan fitur",
                yaxis_title=""
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Informasi model")

        st.write(
            f"Algoritma: **Random Forest Regressor**"
        )

        st.write(
            f"Jumlah data model: **{len(dataset_model)} baris**"
        )

        st.write(
            f"Jumlah fitur: **{len(FITUR_MODEL)} fitur**"
        )

        st.write(
            "Target prediksi: **jumlah_masuk**"
        )

        st.json({
            "n_estimators": PARAMETER_MODEL["n_estimators"],
            "max_depth": PARAMETER_MODEL["max_depth"],
            "max_features": PARAMETER_MODEL["max_features"],
            "min_samples_leaf": PARAMETER_MODEL["min_samples_leaf"],
            "min_samples_split": PARAMETER_MODEL["min_samples_split"],
            "random_state": PARAMETER_MODEL["random_state"]
        })


# =========================================================
# 19. FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.caption(
    "OmzetCast | Monitoring omzet dan persediaan"
)