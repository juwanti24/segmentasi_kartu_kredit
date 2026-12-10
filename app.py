"""
Prototipe Web Segmentasi Pemegang Kartu Kredit
Project Machine Learning - Juwan Andoko (2455301087) - 3TIC Politeknik Caltex Riau

Model: K-Means k = 4, 13 fitur (log1p + StandardScaler), disimpan di model_kmeans.joblib
Jalankan lokal: streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Segmentasi Kartu Kredit", page_icon="💳", layout="wide")


# ----------------------------------------------------------------------------
# 1. Memuat model
# ----------------------------------------------------------------------------
@st.cache_resource
def muat_model():
    paket = joblib.load(BASE / "model_kmeans.joblib")

    # Median imputasi: dipakai dari model_kmeans.joblib bila sudah disimpan ulang,
    # jika belum, diambil dari prep_artifacts.joblib (hasil notebook data preparation).
    if "median_minpay" not in paket:
        artefak = joblib.load(BASE / "prep_artifacts.joblib")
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

LABEL = {
    "BALANCE": "Saldo terutang (BALANCE)",
    "BALANCE_FREQUENCY": "Frekuensi saldo diperbarui (0–1)",
    "ONEOFF_PURCHASES": "Total belanja sekali bayar",
    "INSTALLMENTS_PURCHASES": "Total belanja cicilan",
    "CASH_ADVANCE": "Total tarik tunai (cash advance)",
    "PURCHASES_FREQUENCY": "Frekuensi belanja (0–1)",
    "ONEOFF_PURCHASES_FREQUENCY": "Frekuensi belanja sekali bayar (0–1)",
    "PURCHASES_INSTALLMENTS_FREQUENCY": "Frekuensi belanja cicilan (0–1)",
    "CASH_ADVANCE_FREQUENCY": "Frekuensi tarik tunai (0–1)",
    "CREDIT_LIMIT": "Limit kredit",
    "PAYMENTS": "Total pembayaran",
    "MINIMUM_PAYMENTS": "Total pembayaran minimum",
    "PRC_FULL_PAYMENT": "Persentase tagihan dilunasi penuh (0–1)",
}

INFO_SEGMEN = {
    "VIP / Big Spender": (
        "Nilai pembelian paling besar (sekali bayar dan cicilan), limit dan pembayaran tertinggi.",
        "Kenaikan limit, reward/cashback premium, program loyalitas eksklusif.",
    ),
    "Pembelanja Cicilan": (
        "Sangat sering berbelanja, sebagian besar dengan cicilan; saldo dan limit rendah; paling sering melunasi penuh.",
        "Promo cicilan 0% bersama merchant, penawaran kenaikan limit bertahap.",
    ),
    "Pengguna Uang Tunai": (
        "Hampir tidak berbelanja, sering menarik uang tunai, saldo terutang tinggi, jarang melunasi penuh.",
        "Edukasi biaya tarik tunai, ajakan beralih ke belanja/cicilan, pemantauan risiko.",
    ),
    "Pengguna Pasif": (
        "Aktivitas sangat rendah: saldo hampir nol, belanja kecil dan jarang, tidak tarik tunai.",
        "Kampanye aktivasi, promo transaksi pertama, pengingat manfaat kartu.",
    ),
}

# Contoh buatan (bukan data nasabah asli) agar pengguna bisa langsung mencoba
CONTOH = {
    "Contoh: pembelanja cicilan": dict(
        BALANCE=500, BALANCE_FREQUENCY=1.0, ONEOFF_PURCHASES=0, INSTALLMENTS_PURCHASES=1200,
        CASH_ADVANCE=0, PURCHASES_FREQUENCY=1.0, ONEOFF_PURCHASES_FREQUENCY=0.0,
        PURCHASES_INSTALLMENTS_FREQUENCY=1.0, CASH_ADVANCE_FREQUENCY=0.0, CREDIT_LIMIT=2500,
        PAYMENTS=1300, MINIMUM_PAYMENTS=200, PRC_FULL_PAYMENT=0.5),
    "Contoh: big spender": dict(
        BALANCE=1500, BALANCE_FREQUENCY=1.0, ONEOFF_PURCHASES=2500, INSTALLMENTS_PURCHASES=800,
        CASH_ADVANCE=0, PURCHASES_FREQUENCY=0.9, ONEOFF_PURCHASES_FREQUENCY=0.6,
        PURCHASES_INSTALLMENTS_FREQUENCY=0.6, CASH_ADVANCE_FREQUENCY=0.0, CREDIT_LIMIT=7000,
        PAYMENTS=3000, MINIMUM_PAYMENTS=400, PRC_FULL_PAYMENT=0.2),
    "Contoh: pengguna uang tunai": dict(
        BALANCE=2500, BALANCE_FREQUENCY=1.0, ONEOFF_PURCHASES=0, INSTALLMENTS_PURCHASES=0,
        CASH_ADVANCE=2000, PURCHASES_FREQUENCY=0.0, ONEOFF_PURCHASES_FREQUENCY=0.0,
        PURCHASES_INSTALLMENTS_FREQUENCY=0.0, CASH_ADVANCE_FREQUENCY=0.4, CREDIT_LIMIT=3000,
        PAYMENTS=1000, MINIMUM_PAYMENTS=800, PRC_FULL_PAYMENT=0.0),
    "Contoh: pengguna pasif": dict(
        BALANCE=20, BALANCE_FREQUENCY=0.3, ONEOFF_PURCHASES=100, INSTALLMENTS_PURCHASES=0,
        CASH_ADVANCE=0, PURCHASES_FREQUENCY=0.15, ONEOFF_PURCHASES_FREQUENCY=0.1,
        PURCHASES_INSTALLMENTS_FREQUENCY=0.0, CASH_ADVANCE_FREQUENCY=0.0, CREDIT_LIMIT=3000,
        PAYMENTS=250, MINIMUM_PAYMENTS=80, PRC_FULL_PAYMENT=0.0),
}


# ----------------------------------------------------------------------------
# 2. Fungsi prediksi (langkah sama dengan data preparation)
# ----------------------------------------------------------------------------
def siapkan(df: pd.DataFrame) -> pd.DataFrame:
    """Validasi + imputasi + clip + log1p + scaling. Input: nilai asli, kolom = FITUR."""
    kurang = [c for c in FITUR if c not in df.columns]
    if kurang:
        raise ValueError(f"Kolom belum ada: {', '.join(kurang)}")

    d = df[FITUR].apply(pd.to_numeric, errors="coerce").astype(float)

    kosong = d.drop(columns=BOLEH_KOSONG).isna()
    if kosong.values.any():
        kolom = kosong.columns[kosong.any()].tolist()
        raise ValueError(f"Kolom ini tidak boleh kosong / harus angka: {', '.join(kolom)}")
    if (d.fillna(0) < 0).values.any():
        raise ValueError("Nilai tidak boleh negatif.")

    # Imputasi sesuai aturan data preparation
    mp_kosong = d["MINIMUM_PAYMENTS"].isna()
    d.loc[mp_kosong & (d["PAYMENTS"] == 0), "MINIMUM_PAYMENTS"] = 0
    d.loc[mp_kosong & (d["PAYMENTS"] != 0), "MINIMUM_PAYMENTS"] = paket["median_minpay"]
    d["CREDIT_LIMIT"] = d["CREDIT_LIMIT"].fillna(paket["median_limit"])

    d[KOLOM_FREKUENSI] = d[KOLOM_FREKUENSI].clip(upper=1)
    d[LOG_COLS] = np.log1p(d[LOG_COLS])
    return pd.DataFrame(scaler.transform(d), columns=FITUR, index=df.index)


def prediksi(df: pd.DataFrame) -> pd.DataFrame:
    x = siapkan(df)
    jarak = model.transform(x)                   # jarak ke 4 pusat segmen
    urut = np.argsort(jarak, axis=1)
    k1, k2 = urut[:, 0], urut[:, 1]
    baris = np.arange(len(x))
    keyakinan = 1 - jarak[baris, k1] / jarak[baris, k2]
    di_luar = (np.abs(x.values) > 4).any(axis=1)  # z-score > 4 = jauh dari data training

    return pd.DataFrame({
        "Cluster_prediksi": k1,
        "Segmen_prediksi": [NAMA_SEGMEN[int(k)] for k in k1],
        "Keyakinan": np.round(keyakinan, 2),
        "Segmen_terdekat_kedua": [NAMA_SEGMEN[int(k)] for k in k2],
        "Di_luar_rentang_training": di_luar,
    }, index=df.index), jarak


def label_keyakinan(v: float) -> str:
    if v >= 0.3:
        return "tinggi"
    if v >= 0.1:
        return "sedang"
    return "rendah (nasabah berada di perbatasan dua segmen)"


# ----------------------------------------------------------------------------
# 3. Tampilan
# ----------------------------------------------------------------------------
st.title("💳 Segmentasi Pemegang Kartu Kredit")
st.caption(
    "Prototipe project Machine Learning · K-Means (k = 4, 13 fitur) · "
    "Juwan Andoko – 3TIC Politeknik Caltex Riau"
)

with st.expander("ℹ️ Cara pakai dan batasan", expanded=False):
    st.markdown(
        "- Isi data perilaku kartu kredit **selama 6 bulan** seorang nasabah, lalu tekan **Tentukan segmen**.\n"
        "- Nilai nominal harus memakai **skala yang sama dengan dataset Kaggle** (ratusan–ribuan). "
        "Mata uang dataset tidak disebutkan, jadi **jangan memasukkan nilai rupiah** seperti 1.200.000.\n"
        "- Kolom frekuensi bernilai 0–1 (0 = tidak pernah, 1 = setiap bulan).\n"
        "- *Pembayaran minimum* dan *limit kredit* boleh dikosongkan; nilainya diisi otomatis seperti saat data preparation.\n"
        "- Hasil hanya gambaran perilaku nasabah, **bukan** penilaian risiko kredit atau keputusan resmi bank."
    )

tab1, tab2 = st.tabs(["Satu nasabah", "Banyak nasabah (unggah CSV)"])

# ---------------- Tab 1: satu nasabah ----------------
with tab1:
    def isi_contoh():
        pilih = st.session_state["pilih_contoh"]
        if pilih in CONTOH:
            for k, v in CONTOH[pilih].items():
                st.session_state[k] = float(v)
            st.session_state["mp_kosong"] = False
            st.session_state["limit_kosong"] = False

    st.selectbox("Isi cepat dengan contoh (data buatan)", ["— isi sendiri —", *CONTOH],
                 key="pilih_contoh", on_change=isi_contoh)

    for k in FITUR:
        st.session_state.setdefault(k, 0.0)

    def angka(col, kolom, frek=False, disabled=False):
        if frek:
            return col.number_input(LABEL[kolom], min_value=0.0, max_value=1.0, step=0.05,
                                    format="%.2f", key=kolom, disabled=disabled)
        return col.number_input(LABEL[kolom], min_value=0.0, step=50.0, format="%.2f",
                                key=kolom, disabled=disabled)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.subheader("Saldo & limit")
        angka(c1, "BALANCE")
        angka(c1, "BALANCE_FREQUENCY", frek=True)
        limit_kosong = c1.checkbox("Limit kredit tidak diketahui", key="limit_kosong")
        angka(c1, "CREDIT_LIMIT", disabled=limit_kosong)
    with c2:
        st.subheader("Belanja")
        angka(c2, "ONEOFF_PURCHASES")
        angka(c2, "INSTALLMENTS_PURCHASES")
        angka(c2, "PURCHASES_FREQUENCY", frek=True)
        angka(c2, "ONEOFF_PURCHASES_FREQUENCY", frek=True)
        angka(c2, "PURCHASES_INSTALLMENTS_FREQUENCY", frek=True)
    with c3:
        st.subheader("Tarik tunai")
        angka(c3, "CASH_ADVANCE")
        angka(c3, "CASH_ADVANCE_FREQUENCY", frek=True)
    with c4:
        st.subheader("Pembayaran")
        angka(c4, "PAYMENTS")
        mp_kosong = c4.checkbox("Pembayaran minimum tidak diketahui", key="mp_kosong")
        angka(c4, "MINIMUM_PAYMENTS", disabled=mp_kosong)
        angka(c4, "PRC_FULL_PAYMENT", frek=True)

    if st.button("Tentukan segmen", type="primary"):
        data = {k: st.session_state[k] for k in FITUR}
        if mp_kosong:
            data["MINIMUM_PAYMENTS"] = np.nan
        if limit_kosong:
            data["CREDIT_LIMIT"] = np.nan

        try:
            hasil, jarak = prediksi(pd.DataFrame([data]))
        except ValueError as e:
            st.error(str(e))
        else:
            h = hasil.iloc[0]
            ciri, strategi = INFO_SEGMEN[h["Segmen_prediksi"]]
            st.success(f"### Segmen: **{h['Segmen_prediksi']}**")
            m1, m2 = st.columns(2)
            m1.metric("Tingkat keyakinan", f"{h['Keyakinan']:.2f}", label_keyakinan(h["Keyakinan"]),
                      delta_color="off")
            m2.metric("Segmen terdekat kedua", h["Segmen_terdekat_kedua"])
            st.markdown(f"**Ciri segmen:** {ciri}\n\n**Saran strategi:** {strategi}")

            if h["Di_luar_rentang_training"]:
                st.warning("Sebagian nilai jauh di luar rentang data training. "
                           "Periksa kembali satuan angka (bukan rupiah) — hasil bisa kurang tepat.")

            with st.expander("Jarak ke pusat tiap segmen (makin kecil makin mirip)"):
                st.bar_chart(pd.Series(jarak[0], index=[NAMA_SEGMEN[i] for i in range(len(jarak[0]))],
                                       name="jarak"))

# ---------------- Tab 2: banyak nasabah ----------------
with tab2:
    st.markdown(
        "Unggah file CSV dengan 13 kolom berikut (nama kolom sama persis seperti dataset). "
        "Kolom lain seperti `CUST_ID` atau `TENURE` boleh ada dan akan diabaikan."
    )
    st.code(", ".join(FITUR), language=None)
    template = pd.DataFrame(list(CONTOH.values()))[FITUR]
    st.download_button("Unduh template CSV", template.to_csv(index=False), "template_nasabah.csv", "text/csv")

    file = st.file_uploader("Pilih file CSV", type="csv")
    if file is not None:
        try:
            df_in = pd.read_csv(file)
            hasil, _ = prediksi(df_in)
        except ValueError as e:
            st.error(str(e))
        except Exception as e:  # file rusak / format salah
            st.error(f"File tidak bisa dibaca: {e}")
        else:
            gabung = pd.concat([df_in, hasil], axis=1)
            st.write(f"{len(gabung):,} nasabah diproses.")
            if "Segmen" in df_in.columns:  # mis. hasil_segmentasi.csv dari notebook
                cocok = (df_in["Segmen"] == hasil["Segmen_prediksi"]).mean()
                st.info(f"Kesesuaian dengan kolom Segmen di file: {cocok:.2%}")
            st.bar_chart(gabung["Segmen_prediksi"].value_counts())
            st.dataframe(gabung, width="stretch")
            st.download_button("Unduh hasil", gabung.to_csv(index=False), "hasil_prediksi_segmen.csv",
                               "text/csv")
