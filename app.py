"""
Prototipe Web Segmentasi Pemegang Kartu Kredit
Project Machine Learning - Juwan Andoko (2455301087) - 3TIC Politeknik Caltex Riau

Model : K-Means k = 4, 13 fitur (log1p + StandardScaler) -> model_kmeans.joblib
Tema  : .streamlit/config.toml (aturan warna 60:30:10)
Lokal : streamlit run app.py
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

# Palet 60:30:10 (sama dengan .streamlit/config.toml)
LATAR = "#F5F7FB"       # 60% dominan: latar
PANEL = "#FFFFFF"       # 60% dominan: panel
NAVY = "#14284B"        # 30% sekunder
EMAS = "#F5B83D"        # 10% aksen
REDUP = "#5B6B82"       # teks keterangan
GARIS = "#E3E8F0"       # garis tipis
BATANG_NETRAL = "#A9B4C7"
HURUF = "Plus Jakarta Sans"

st.set_page_config(page_title="Segmentasi Kartu Kredit", page_icon="💳", layout="wide",
                   initial_sidebar_state="auto")

# ----------------------------------------------------------------------------
# Gaya: grid 8/16 px, bayangan berlapis, transisi halus
# ----------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {{
  --navy: {NAVY}; --emas: {EMAS}; --redup: {REDUP}; --garis: {GARIS};
  --r: 12px;
  --bayang-1: 0 1px 2px rgba(20,40,75,.05), 0 4px 16px rgba(20,40,75,.06);
  --bayang-2: 0 2px 4px rgba(20,40,75,.10), 0 18px 40px rgba(20,40,75,.22);
  --halus: cubic-bezier(.2,.8,.2,1);
}}
html {{scroll-behavior: smooth;}}
.block-container, [data-testid="stMainBlockContainer"] {{padding: 64px 32px 48px 32px; max-width: 1200px;}}
h1, h2, h3, h4 {{color: var(--navy); letter-spacing: -0.01em;}}

/* ---------- Judul halaman ---------- */
.kepala h1 {{font-size: 28px; font-weight: 800; line-height: 1.2; margin: 0 0 8px 0; padding: 0;}}
.kepala {{margin-bottom: 8px;}}
.kepala p {{color: var(--redup); font-size: 15px; margin: 0; max-width: 64ch;}}

/* ---------- Panel: padding 16 px, sudut 12 px, bayangan lembut ---------- */
[class*="st-key-panel"] {{
  background: {PANEL}; border: 1px solid var(--garis); border-radius: var(--r);
  padding: 16px; box-shadow: var(--bayang-1); transition: box-shadow .25s var(--halus);
}}
[class*="st-key-panel"]:focus-within {{box-shadow: 0 0 0 3px rgba(245,184,61,.25), var(--bayang-1);}}
[data-testid="stMarkdownContainer"] p.judul {{font-size: 16px; font-weight: 700; color: var(--navy); margin: 0 0 4px 0;}}
[data-testid="stMarkdownContainer"] p.subjudul {{font-size: 14px; font-weight: 600; color: var(--navy); margin: 8px 0 2px 0;}}
[data-testid="stMarkdownContainer"] p.ket {{font-size: 13px; color: var(--redup); margin: 0; line-height: 1.5;}}
[data-testid="stMarkdownContainer"] p.rinci-isi {{font-size: 14px; color: #1B2638; margin: 0; line-height: 1.55;}}
[data-testid="stMarkdownContainer"] p.rinci-label {{font-size: 13px; font-weight: 700; color: var(--navy); margin: 0 0 4px 0;}}
/* elemen markdown pembungkus kartu/statistik: hilangkan margin bawaan agar jarak tetap 16 px */
[data-testid="stElementContainer"]:has(.penanda-hasil) {{display: none;}}
.kk, .stat-grid {{margin-bottom: 16px;}}
.rinci {{padding-bottom: 4px;}}

/* Toggle disejajarkan dengan lintasan slider di sebelahnya */
@media (min-width: 640px) {{ .st-key-limit_kosong, .st-key-mp_kosong {{padding-top: 8px;}} }}

/* Angka slider & tab aktif: navy agar terbaca */
[data-testid="stSliderThumbValue"] {{color: var(--navy) !important; font-weight: 600;}}
[role="tab"][aria-selected="true"] p {{color: var(--navy) !important; font-weight: 700;}}
[role="tab"] p {{font-size: 15px;}}

/* ---------- Tombol ---------- */
button[kind="primary"], button[kind="primaryFormSubmit"] {{
  color: var(--navy) !important; font-weight: 700; min-height: 48px; border: none;
  box-shadow: 0 1px 2px rgba(20,40,75,.12), 0 6px 16px rgba(245,184,61,.35);
  transition: transform .2s var(--halus), box-shadow .2s var(--halus), filter .2s;
}}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{
  transform: translateY(-1px); filter: brightness(1.03);
  box-shadow: 0 2px 4px rgba(20,40,75,.12), 0 10px 22px rgba(245,184,61,.45);
}}
button[kind="primary"]:active, button[kind="primaryFormSubmit"]:active {{transform: translateY(0);}}
button[kind="primary"] p, button[kind="primaryFormSubmit"] p {{font-weight: 700; font-size: 15px;}}
button:focus-visible {{outline: 3px solid var(--navy) !important; outline-offset: 2px;}}
button[kind="secondary"] {{transition: background .2s, border-color .2s;}}

/* ---------- Kartu hasil (berbentuk kartu kredit) ---------- */
.kk {{
  position: relative; aspect-ratio: 1.586; border-radius: 16px; padding: 20px 24px;
  display: flex; flex-direction: column; justify-content: space-between; overflow: hidden;
  color: #FFFFFF; box-shadow: var(--bayang-2);
  background: radial-gradient(130% 150% at 100% 0%, #2B4C85 0%, {NAVY} 52%, #0E1D38 100%);
  animation: kk-masuk .6s var(--halus) both;
}}
.kk::after {{
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(115deg, transparent 35%, rgba(255,255,255,.14) 50%, transparent 65%);
  background-size: 250% 100%; background-position: 120% 0; animation: kk-kilau 1.2s .25s var(--halus) both;
}}
.kk-atas {{display: flex; justify-content: space-between; align-items: center; font-size: 13px; opacity: .8;}}
.kk-chip {{
  width: 46px; height: 34px; border-radius: 7px; position: relative;
  background: linear-gradient(135deg, #FBD98B 0%, {EMAS} 45%, #D9981C 100%);
  box-shadow: inset 0 0 0 1px rgba(80,50,0,.25);
}}
.kk-chip::before {{
  content: ""; position: absolute; inset: 7px 0; border-top: 1px solid rgba(80,50,0,.3);
  border-bottom: 1px solid rgba(80,50,0,.3);
}}
.kk-chip::after {{content: ""; position: absolute; inset: 0 17px; border-left: 1px solid rgba(80,50,0,.3);
  border-right: 1px solid rgba(80,50,0,.3);}}
.kk-segmen {{font-size: 24px; font-weight: 800; line-height: 1.15; letter-spacing: -0.01em;}}
.kk-bawah {{display: flex; justify-content: space-between; align-items: flex-end; gap: 16px;}}
.kk-bawah small {{display: block; font-size: 12px; opacity: .7;}}
.kk-bawah b {{font-size: 15px; font-weight: 700;}}

.kk.kosong {{
  background: {PANEL}; color: var(--navy); box-shadow: none; border: 1.5px dashed #C5CFDF; animation: none;
}}
.kk.kosong::after {{display: none;}}
.kk.kosong .kk-chip {{background: #E3E8F0; box-shadow: none;}}
.kk.kosong .kk-chip::before, .kk.kosong .kk-chip::after {{border-color: #CBD3E0;}}
.kk.kosong .kk-segmen {{font-size: 18px;}}
.kk.kosong .kk-atas, .kk.kosong small {{color: var(--redup); opacity: 1;}}

@keyframes kk-masuk {{
  from {{opacity: 0; transform: translateY(12px) rotateX(10deg) scale(.98);}}
  to   {{opacity: 1; transform: none;}}
}}
@keyframes kk-kilau {{to {{background-position: -40% 0;}}}}

/* ---------- Rincian hasil ---------- */
.blok + .blok {{margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--garis);}}
.yakin-baris {{display: flex; justify-content: space-between; align-items: baseline;}}
.pil {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;}}
.pil-tinggi {{background: #E5F4EA; color: #1E6B3A;}}
.pil-sedang {{background: #FFF4DC; color: #7A4F00;}}
.pil-rendah {{background: #FDE8E8; color: #9B1C1C;}}
.bar {{height: 8px; background: var(--garis); border-radius: 999px; margin: 8px 0; overflow: hidden;}}
.bar div {{height: 100%; background: var(--emas); border-radius: 999px; animation: tumbuh .8s .2s var(--halus) both;}}
@keyframes tumbuh {{from {{width: 0;}}}}

/* ---------- Ringkasan CSV ---------- */
.stat-grid {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;}}
.stat {{background: {PANEL}; border: 1px solid var(--garis); border-radius: var(--r); padding: 16px;
        box-shadow: var(--bayang-1);}}
.stat small {{display: block; font-size: 13px; color: var(--redup);}}
.stat b {{display: block; font-size: 24px; font-weight: 800; color: var(--navy); margin-top: 4px;}}
@media (max-width: 800px) {{ .stat-grid {{grid-template-columns: repeat(2, 1fr);}} }}

/* ---------- Langkah (urutan nyata) ---------- */
.no {{display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px;
      border-radius: 50%; background: var(--navy); color: #FFFFFF; font-size: 12px; font-weight: 700;
      margin-right: 8px; vertical-align: 1px;}}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{color: #FFFFFF;}}
.seg-side {{padding: 8px 0; border-bottom: 1px solid #2C4675; font-size: 13px; line-height: 1.5;}}
.seg-side:last-child {{border-bottom: none;}}
.seg-side b {{color: #FFFFFF; font-size: 14px;}}

/* ---------- Tombol tutup/buka sidebar: selalu terlihat ---------- */
[data-testid="stSidebarCollapseButton"] {{display: block !important; visibility: visible !important;}}
[data-testid="stSidebarCollapseButton"] button {{
  width: 36px; height: 36px; border-radius: 10px; border: 1px solid rgba(255,255,255,.22);
  background: rgba(255,255,255,.06); transition: background .2s var(--halus), border-color .2s var(--halus);
}}
[data-testid="stSidebarCollapseButton"] button:hover {{background: rgba(255,255,255,.14); border-color: {EMAS};}}
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {{color: #FFFFFF !important;}}

/* Tombol buka saat sidebar tertutup: pil navy berlabel */
[data-testid="stExpandSidebarButton"] {{
  display: inline-flex; align-items: center; gap: 6px; height: 40px; width: auto;
  padding: 0 16px 0 12px; border-radius: 999px; background: {NAVY}; color: #FFFFFF;
  box-shadow: var(--bayang-1); transition: transform .2s var(--halus), box-shadow .2s var(--halus);
}}
[data-testid="stExpandSidebarButton"]::after {{content: "Panduan & segmen"; font-size: 14px; font-weight: 600;}}
[data-testid="stExpandSidebarButton"]:hover {{transform: translateY(-1px); box-shadow: var(--bayang-2); background: {NAVY};}}
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {{color: {EMAS} !important;}}

/* ---------- Panel hasil ikut terlihat saat form digulir ---------- */
@media (min-width: 900px) {{
  [data-testid="stColumn"]:has(.penanda-hasil) {{position: sticky; top: 64px; align-self: flex-start;}}
}}

[data-testid="stHorizontalBlock"]:has(.st-key-panel_sebaran) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"]:has(.st-key-panel_sebaran) [data-testid="stLayoutWrapper"],
.st-key-panel_sebaran, .st-key-panel_tabel {{height: 100%;}}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{animation: none !important; transition: none !important; scroll-behavior: auto !important;}}
}}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 1. Memuat model
# ----------------------------------------------------------------------------
def cari_file(awalan: str) -> Path:
    """Cari file joblib walaupun namanya berubah saat diunduh (mis. model_kmeans_1.joblib)."""
    kandidat = sorted(BASE.rglob(f"{awalan}*.joblib"), key=lambda p: (len(p.parts), p.name))
    if kandidat:
        return kandidat[0]
    ada = sorted(str(p.relative_to(BASE)) for p in BASE.rglob("*") if p.is_file() and ".git" not in p.parts)
    st.error(f"File **{awalan}.joblib** tidak ditemukan di repository. "
             f"Upload file tersebut ke folder utama repo GitHub.\n\nFile yang ada sekarang: {', '.join(ada)}")
    st.stop()


@st.cache_resource
def muat_model():
    paket = joblib.load(cari_file("model_kmeans"))
    if "median_minpay" not in paket:  # median imputasi dari notebook data preparation
        artefak = joblib.load(cari_file("prep_artifacts"))
        paket["median_minpay"] = artefak["median_minpay"]
        paket["median_limit"] = artefak["median_limit"]
    paket["nama_segmen"] = {int(k): v for k, v in paket["nama_segmen"].items()}
    return paket


paket = muat_model()
model = paket["model"]
scaler = paket["scaler"]
FITUR = list(paket["fitur"])
LOG_COLS = list(paket["log_cols"])
NAMA_SEGMEN = paket["nama_segmen"]

KOLOM_FREKUENSI = [
    "BALANCE_FREQUENCY", "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES_FREQUENCY",
    "PURCHASES_INSTALLMENTS_FREQUENCY", "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT",
]
BOLEH_KOSONG = ["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]

# label singkat, keterangan (tooltip)
INFO_FITUR = {
    "BALANCE": ("Saldo (BALANCE)", "Sisa saldo pada akun yang dapat dipakai untuk berbelanja."),
    "CREDIT_LIMIT": ("Limit kredit", "Batas maksimal pemakaian kartu."),
    "BALANCE_FREQUENCY": ("Frekuensi saldo diperbarui", "0 = hampir tidak pernah, 1 = setiap bulan."),
    "ONEOFF_PURCHASES": ("Belanja sekali bayar", "Nilai pembelian maksimum yang dilakukan sekali bayar."),
    "INSTALLMENTS_PURCHASES": ("Belanja cicilan", "Total belanja yang dicicil."),
    "PURCHASES_FREQUENCY": ("Semua belanja", "Seberapa sering kartu dipakai belanja apa pun."),
    "ONEOFF_PURCHASES_FREQUENCY": ("Sekali bayar", "Seberapa sering belanja sekali bayar."),
    "PURCHASES_INSTALLMENTS_FREQUENCY": ("Cicilan", "Seberapa sering belanja dengan cicilan."),
    "CASH_ADVANCE": ("Total tarik tunai", "Total uang tunai yang ditarik memakai kartu."),
    "CASH_ADVANCE_FREQUENCY": ("Frekuensi tarik tunai", "0 = tidak pernah, 1 = setiap bulan."),
    "PAYMENTS": ("Total pembayaran", "Total uang yang dibayarkan ke tagihan."),
    "MINIMUM_PAYMENTS": ("Pembayaran minimum", "Total pembayaran minimum yang dilakukan."),
    "PRC_FULL_PAYMENT": ("Tagihan dilunasi penuh", "0 = tidak pernah lunas penuh, 1 = selalu lunas penuh."),
}

INFO_SEGMEN = {
    "VIP / Big Spender": ("Nilai belanja paling besar, limit dan pembayaran tertinggi.",
                          "Tawarkan kenaikan limit, reward atau cashback premium, dan program loyalitas eksklusif."),
    "Pembelanja Cicilan": ("Sangat sering belanja dan sebagian besar dicicil; paling sering melunasi penuh.",
                           "Tawarkan promo cicilan 0% bersama merchant dan kenaikan limit bertahap."),
    "Pengguna Uang Tunai": ("Hampir tidak belanja, sering tarik tunai, dan saldonya tinggi.",
                            "Beri edukasi biaya tarik tunai, ajak beralih ke belanja atau cicilan, dan pantau risikonya."),
    "Pengguna Pasif": ("Aktivitas sangat rendah: saldo hampir nol, belanja kecil dan jarang.",
                       "Jalankan kampanye aktivasi, promo transaksi pertama, dan pengingat manfaat kartu."),
}
URUTAN_SEGMEN = ["VIP / Big Spender", "Pembelanja Cicilan", "Pengguna Uang Tunai", "Pengguna Pasif"]

# Contoh buatan (bukan data nasabah asli)
CONTOH = {
    "Pembelanja cicilan": dict(
        BALANCE=500, BALANCE_FREQUENCY=1.0, ONEOFF_PURCHASES=0, INSTALLMENTS_PURCHASES=1200,
        CASH_ADVANCE=0, PURCHASES_FREQUENCY=1.0, ONEOFF_PURCHASES_FREQUENCY=0.0,
        PURCHASES_INSTALLMENTS_FREQUENCY=1.0, CASH_ADVANCE_FREQUENCY=0.0, CREDIT_LIMIT=2500,
        PAYMENTS=1300, MINIMUM_PAYMENTS=200, PRC_FULL_PAYMENT=0.5),
    "Big spender": dict(
        BALANCE=1500, BALANCE_FREQUENCY=1.0, ONEOFF_PURCHASES=2500, INSTALLMENTS_PURCHASES=800,
        CASH_ADVANCE=0, PURCHASES_FREQUENCY=0.9, ONEOFF_PURCHASES_FREQUENCY=0.6,
        PURCHASES_INSTALLMENTS_FREQUENCY=0.6, CASH_ADVANCE_FREQUENCY=0.0, CREDIT_LIMIT=7000,
        PAYMENTS=3000, MINIMUM_PAYMENTS=400, PRC_FULL_PAYMENT=0.2),
    "Pengguna uang tunai": dict(
        BALANCE=2500, BALANCE_FREQUENCY=1.0, ONEOFF_PURCHASES=0, INSTALLMENTS_PURCHASES=0,
        CASH_ADVANCE=2000, PURCHASES_FREQUENCY=0.0, ONEOFF_PURCHASES_FREQUENCY=0.0,
        PURCHASES_INSTALLMENTS_FREQUENCY=0.0, CASH_ADVANCE_FREQUENCY=0.4, CREDIT_LIMIT=3000,
        PAYMENTS=1000, MINIMUM_PAYMENTS=800, PRC_FULL_PAYMENT=0.0),
    "Pengguna pasif": dict(
        BALANCE=20, BALANCE_FREQUENCY=0.3, ONEOFF_PURCHASES=100, INSTALLMENTS_PURCHASES=0,
        CASH_ADVANCE=0, PURCHASES_FREQUENCY=0.15, ONEOFF_PURCHASES_FREQUENCY=0.1,
        PURCHASES_INSTALLMENTS_FREQUENCY=0.0, CASH_ADVANCE_FREQUENCY=0.0, CREDIT_LIMIT=3000,
        PAYMENTS=250, MINIMUM_PAYMENTS=80, PRC_FULL_PAYMENT=0.0),
}
KOSONGKAN = "Isi sendiri"


# ----------------------------------------------------------------------------
# 2. Prediksi (langkah sama dengan data preparation)
# ----------------------------------------------------------------------------
def siapkan(df: pd.DataFrame) -> pd.DataFrame:
    kurang = [c for c in FITUR if c not in df.columns]
    if kurang:
        raise ValueError(f"Kolom belum ada: {', '.join(kurang)}")
    d = df[FITUR].apply(pd.to_numeric, errors="coerce").astype(float)

    kosong = d.drop(columns=BOLEH_KOSONG).isna()
    if kosong.values.any():
        raise ValueError("Kolom ini tidak boleh kosong dan harus berupa angka: "
                         + ", ".join(kosong.columns[kosong.any()]))
    if (d.fillna(0) < 0).values.any():
        raise ValueError("Nilai tidak boleh negatif.")

    mp_kosong = d["MINIMUM_PAYMENTS"].isna()
    d.loc[mp_kosong & (d["PAYMENTS"] == 0), "MINIMUM_PAYMENTS"] = 0
    d.loc[mp_kosong & (d["PAYMENTS"] != 0), "MINIMUM_PAYMENTS"] = paket["median_minpay"]
    d["CREDIT_LIMIT"] = d["CREDIT_LIMIT"].fillna(paket["median_limit"])

    d[KOLOM_FREKUENSI] = d[KOLOM_FREKUENSI].clip(upper=1)
    d[LOG_COLS] = np.log1p(d[LOG_COLS])
    return pd.DataFrame(scaler.transform(d), columns=FITUR, index=df.index)


def prediksi(df: pd.DataFrame):
    x = siapkan(df)
    jarak = model.transform(x)
    urut = np.argsort(jarak, axis=1)
    k1, k2 = urut[:, 0], urut[:, 1]
    baris = np.arange(len(x))
    keyakinan = 1 - jarak[baris, k1] / jarak[baris, k2]
    hasil = pd.DataFrame({
        "Cluster_prediksi": k1,
        "Segmen_prediksi": [NAMA_SEGMEN[int(k)] for k in k1],
        "Keyakinan": np.round(keyakinan, 2),
        "Segmen_terdekat_kedua": [NAMA_SEGMEN[int(k)] for k in k2],
        "Di_luar_rentang_training": (np.abs(x.values) > 4).any(axis=1),
    }, index=df.index)
    return hasil, jarak


def koma(v: float, desimal: int = 2) -> str:
    return f"{v:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def tingkat(v: float):
    if v >= 0.3:
        return "Tinggi", "pil-tinggi", "Profil nasabah jelas mengarah ke segmen ini."
    if v >= 0.1:
        return "Sedang", "pil-sedang", "Cukup jelas, tetapi mirip juga dengan segmen lain."
    return "Rendah", "pil-rendah", "Nasabah berada di perbatasan dua segmen."


def grafik_batang(data, kategori, nilai, judul_x, sorot=None, format_nilai=",.0f"):
    """Batang horizontal; satu batang bisa disorot dengan warna aksen."""
    data = data.copy()
    data["_sorot"] = data[kategori] == sorot if sorot else False
    dasar = alt.Chart(data).encode(
        y=alt.Y(f"{kategori}:N", sort=alt.SortField(nilai, order="ascending" if sorot else "descending"),
                title=None, axis=alt.Axis(labelLimit=200, labelColor=NAVY, labelFontSize=12, ticks=False,
                                          domain=False, labelPadding=8)),
        x=alt.X(f"{nilai}:Q", title=judul_x,
                axis=alt.Axis(grid=True, gridColor=GARIS, domain=False, ticks=False, labelColor=REDUP,
                              titleColor=REDUP, titleFontWeight=500, tickCount=4)),
        tooltip=[alt.Tooltip(f"{kategori}:N", title="Segmen"),
                 alt.Tooltip(f"{nilai}:Q", title=judul_x, format=format_nilai)],
    )
    batang = dasar.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.condition(alt.datum._sorot, alt.value(EMAS), alt.value(BATANG_NETRAL if sorot else NAVY)))
    label = dasar.mark_text(align="left", dx=6, color=NAVY, fontSize=12, fontWeight=600).encode(
        text=alt.Text(f"{nilai}:Q", format=format_nilai))
    return ((batang + label).properties(height=alt.Step(36))
            .configure(font=HURUF, background="transparent").configure_view(stroke=None))


# ----------------------------------------------------------------------------
# 3. Sidebar (navy = 30%)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Segmentasi kartu kredit")
    st.caption("Prototipe project Machine Learning")

    st.markdown("### Cara pakai")
    st.markdown("1. Isi data nasabah atau pilih contoh\n"
                "2. Pilih **Tentukan segmen**\n"
                "3. Baca segmen dan saran strateginya")

    st.markdown("### Empat segmen")
    st.markdown("".join(
        f"<div class='seg-side'><b>{s}</b><br>{INFO_SEGMEN[s][0]}</div>" for s in URUTAN_SEGMEN),
        unsafe_allow_html=True)

    st.markdown("### Batasan")
    st.caption("Angka nominal memakai skala dataset Kaggle yang tidak menyebutkan mata uangnya, jadi jangan "
               "diisi dalam rupiah. Hasil hanya gambaran perilaku nasabah, bukan penilaian risiko kredit.")
    st.divider()
    st.caption("Model K-Means dengan 4 segmen dan 13 fitur (Silhouette 0,2421).\n\n"
               "Dibuat oleh Juwan Andoko (2455301087), 3TIC Politeknik Caltex Riau.")


# ----------------------------------------------------------------------------
# 4. Konten utama
# ----------------------------------------------------------------------------
st.markdown("""
<div class="kepala">
  <h1>Segmentasi pemegang kartu kredit</h1>
  <p>Masukkan ringkasan perilaku kartu selama enam bulan untuk melihat segmen nasabah
  dan strategi yang cocok untuknya.</p>
</div>""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Satu nasabah", "Banyak nasabah (CSV)"])

# ---------------- Tab 1: satu nasabah ----------------
with tab1:
    for k in FITUR:
        st.session_state.setdefault(k, 0.0)

    def isi_contoh():
        pilih = st.session_state["pilih_contoh"]
        st.session_state.pop("hasil_satu", None)
        if pilih in CONTOH:
            for k, v in CONTOH[pilih].items():
                st.session_state[k] = float(v)
            st.session_state["mp_kosong"] = False
            st.session_state["limit_kosong"] = False

    def nominal(kolom):
        label, ket = INFO_FITUR[kolom]
        st.number_input(label, min_value=0.0, step=50.0, format="%.2f", key=kolom, help=ket)

    def frekuensi(kolom):
        label, ket = INFO_FITUR[kolom]
        st.slider(label, 0.0, 1.0, step=0.05, key=kolom, help=ket)

    def judul(teks, ket=None, sub=False):
        st.markdown(f"<p class='{'subjudul' if sub else 'judul'}'>{teks}</p>" + (f"<p class='ket'>{ket}</p>" if ket else ""),
                    unsafe_allow_html=True)

    kiri, kanan = st.columns([3, 2], gap="medium")

    with kiri:
        with st.container(key="panel_contoh"):
            st.selectbox("Isi dengan contoh nasabah", [KOSONGKAN, *CONTOH], key="pilih_contoh",
                         on_change=isi_contoh,
                         help="Mengisi semua kolom dengan data buatan. Angkanya tetap bisa diubah.")

        with st.form("form_nasabah", border=False):
            with st.container(key="panel_saldo"):
                judul("Saldo dan limit")
                a, b = st.columns(2)
                with a:
                    nominal("BALANCE")
                    frekuensi("BALANCE_FREQUENCY")
                with b:
                    nominal("CREDIT_LIMIT")
                    st.toggle("Limit tidak diketahui", key="limit_kosong",
                              help="Limit diisi otomatis dengan median data training.")

            with st.container(key="panel_belanja"):
                judul("Belanja")
                a, b = st.columns(2)
                with a:
                    nominal("ONEOFF_PURCHASES")
                with b:
                    nominal("INSTALLMENTS_PURCHASES")
                judul("Seberapa sering belanja", "0 berarti tidak pernah, 1 berarti setiap bulan.", sub=True)
                a, b, c = st.columns(3)
                with a:
                    frekuensi("PURCHASES_FREQUENCY")
                with b:
                    frekuensi("ONEOFF_PURCHASES_FREQUENCY")
                with c:
                    frekuensi("PURCHASES_INSTALLMENTS_FREQUENCY")

            with st.container(key="panel_tunai"):
                judul("Tarik tunai")
                a, b = st.columns(2)
                with a:
                    nominal("CASH_ADVANCE")
                with b:
                    frekuensi("CASH_ADVANCE_FREQUENCY")

            with st.container(key="panel_bayar"):
                judul("Pembayaran")
                a, b = st.columns(2)
                with a:
                    nominal("PAYMENTS")
                    frekuensi("PRC_FULL_PAYMENT")
                with b:
                    nominal("MINIMUM_PAYMENTS")
                    st.toggle("Pembayaran minimum tidak diketahui", key="mp_kosong",
                              help="Diisi 0 bila total pembayaran 0, selain itu diisi median data training.")

            kirim = st.form_submit_button("Tentukan segmen", type="primary", width="stretch")

        if kirim:
            data = {k: st.session_state[k] for k in FITUR}
            if st.session_state["mp_kosong"]:
                data["MINIMUM_PAYMENTS"] = np.nan
            if st.session_state["limit_kosong"]:
                data["CREDIT_LIMIT"] = np.nan
            try:
                hasil, jarak = prediksi(pd.DataFrame([data]))
                st.session_state["hasil_satu"] = (hasil.iloc[0].to_dict(), jarak[0])
            except ValueError as e:
                st.session_state.pop("hasil_satu", None)
                st.error(str(e))

    with kanan:
        st.markdown("<div class='penanda-hasil'></div>", unsafe_allow_html=True)

        if "hasil_satu" not in st.session_state:
            st.markdown("""
            <div class="kk kosong">
              <div class="kk-atas"><span>Kartu segmen</span><span>Belum ada hasil</span></div>
              <div class="kk-chip"></div>
              <div>
                <div class="kk-segmen">Segmen belum ditentukan</div>
                <small style="font-size:13px">Isi data nasabah di sebelah kiri, lalu pilih Tentukan segmen.</small>
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            h, jarak = st.session_state["hasil_satu"]
            seg, kedua = h["Segmen_prediksi"], h["Segmen_terdekat_kedua"]
            ciri, strategi = INFO_SEGMEN[seg]
            nama_tk, kelas_tk, arti_tk = tingkat(h["Keyakinan"])
            lebar = max(int(np.clip(h["Keyakinan"], 0, 1) * 100), 2)

            # id unik agar animasi kartu diputar ulang setiap hasil baru
            st.markdown(f"""
            <div class="kk" id="kk-{abs(hash(tuple(np.round(jarak, 4))))}">
              <div class="kk-atas"><span>Kartu segmen</span><span>Klaster {int(h['Cluster_prediksi'])}</span></div>
              <div class="kk-chip"></div>
              <div class="kk-bawah">
                <div class="kk-segmen">{seg}</div>
                <div style="text-align:right; white-space:nowrap">
                  <small>Keyakinan</small><b>{koma(h['Keyakinan'])}</b>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

            if h["Di_luar_rentang_training"]:
                st.warning("Sebagian angka jauh di luar rentang data training. Periksa satuannya: "
                           "isi dengan skala dataset, bukan rupiah.", icon="⚠️")

            with st.container(key="panel_rinci"):
                st.markdown(f"""
                <div class="rinci"><div class="blok">
                  <div class="yakin-baris">
                    <p class="rinci-label">Tingkat keyakinan</p>
                    <span class="pil {kelas_tk}">{nama_tk}</span>
                  </div>
                  <div class="bar"><div style="width:{lebar}%"></div></div>
                  <p class="ket" style="margin:0">{arti_tk} Segmen terdekat berikutnya:
                     <b style="color:{NAVY}">{kedua}</b>.</p>
                </div>
                <div class="blok">
                  <p class="rinci-label">Ciri segmen</p>
                  <p class="rinci-isi">{ciri}</p>
                </div>
                <div class="blok">
                  <p class="rinci-label">Saran strategi</p>
                  <p class="rinci-isi">{strategi}</p>
                </div></div>""", unsafe_allow_html=True)

                with st.expander("Lihat kemiripan dengan tiap segmen"):
                    st.caption("Makin pendek batang, makin mirip. Batang emas adalah segmen terpilih.")
                    df_jarak = pd.DataFrame({"Segmen": [NAMA_SEGMEN[i] for i in range(len(jarak))],
                                             "Jarak": np.round(jarak, 2)})
                    st.altair_chart(grafik_batang(df_jarak, "Segmen", "Jarak", "Jarak ke pusat segmen",
                                                  sorot=seg, format_nilai=".2f"), width="stretch")

# ---------------- Tab 2: banyak nasabah ----------------
with tab2:
    with st.container(key="panel_csv"):
        a, b = st.columns(2, gap="medium")
        with a:
            st.markdown("<p class='judul'><span class='no'>1</span>Unduh template</p>"
                        "<p class='ket'>Template berisi 13 kolom yang dibutuhkan model. Kolom lain seperti "
                        "CUST_ID boleh ada dan akan diabaikan.</p>", unsafe_allow_html=True)
            template = pd.DataFrame(list(CONTOH.values()))[FITUR]
            st.download_button("Unduh template CSV", template.to_csv(index=False), "template_nasabah.csv",
                               "text/csv", width="stretch")
        with b:
            st.markdown("<p class='judul'><span class='no'>2</span>Unggah file</p>"
                        "<p class='ket'>Gunakan nama kolom yang sama persis seperti dataset.</p>",
                        unsafe_allow_html=True)
            file = st.file_uploader("Pilih file CSV", type="csv", label_visibility="collapsed")

    if file is not None:
        try:
            df_in = pd.read_csv(file)
            hasil, _ = prediksi(df_in)
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"File tidak bisa dibaca. Pastikan formatnya CSV. Detail: {e}")
        else:
            gabung = pd.concat([df_in, hasil], axis=1)
            stat = [
                ("Nasabah diproses", koma(len(gabung), 0)),
                ("Keyakinan rendah", koma((hasil["Keyakinan"] < 0.1).mean() * 100, 1) + "%"),
                ("Di luar rentang training", koma(hasil["Di_luar_rentang_training"].sum(), 0)),
            ]
            if "Segmen" in df_in.columns:
                stat.append(("Sesuai kolom Segmen di file",
                             koma((df_in["Segmen"] == hasil["Segmen_prediksi"]).mean() * 100, 2) + "%"))
            st.markdown("<div class='stat-grid'>" + "".join(
                f"<div class='stat'><small>{n}</small><b>{v}</b></div>" for n, v in stat) + "</div>",
                unsafe_allow_html=True)

            a, b = st.columns([2, 3], gap="medium")
            with a, st.container(key="panel_sebaran"):
                st.markdown("<p class='judul'>Jumlah nasabah per segmen</p>", unsafe_allow_html=True)
                jumlah = (hasil["Segmen_prediksi"].value_counts().rename_axis("Segmen")
                          .reset_index(name="Jumlah"))
                st.altair_chart(grafik_batang(jumlah, "Segmen", "Jumlah", "Jumlah nasabah"), width="stretch")
            with b, st.container(key="panel_tabel"):
                st.markdown("<p class='judul'>Hasil per nasabah</p>", unsafe_allow_html=True)
                st.dataframe(gabung, width="stretch", height=280)
                st.download_button("Unduh hasil (CSV)", gabung.to_csv(index=False),
                                   "hasil_prediksi_segmen.csv", "text/csv", type="primary", width="stretch")
