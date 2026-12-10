# Segmentasi Pemegang Kartu Kredit – Prototipe Web

Prototipe project Machine Learning (Juwan Andoko, 2455301087, 3TIC Politeknik Caltex Riau).
Aplikasi menentukan segmen seorang pemegang kartu kredit (VIP / Big Spender, Pembelanja Cicilan,
Pengguna Uang Tunai, Pengguna Pasif) memakai model K-Means (k = 4, 13 fitur) yang dilatih pada
dataset Kaggle *Credit Card Dataset for Clustering*.

## Isi repository
| File | Fungsi |
|---|---|
| `app.py` | Aplikasi web Streamlit |
| `model_kmeans.joblib` | Model K-Means, scaler 13 fitur, daftar fitur, kolom log, nama segmen |
| `prep_artifacts.joblib` | Median imputasi dari tahap data preparation |
| `requirements.txt` | Library yang dipasang server |
| `.streamlit/config.toml` | Tema warna 60:30:10 (latar terang 60%, navy 30%, emas 10%) dan huruf Plus Jakarta Sans |

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Batasan
- Nilai nominal memakai skala dataset Kaggle (mata uang tidak disebutkan), bukan rupiah.
- Hasil hanya gambaran perilaku nasabah, bukan penilaian risiko kredit atau keputusan resmi bank.
