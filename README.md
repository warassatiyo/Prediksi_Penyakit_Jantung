# Prediksi Penyakit Jantung

Aplikasi terpisah: Streamlit sebagai frontend dan Flask/Gunicorn sebagai REST API.

## Struktur

```text
prediksi_penyakit_jantung/
├── app.py
├── requirements.txt
├── heart_pipeline.py
├── heart_model.joblib
├── README.md
├── .gitignore
├── api/
│   ├── __init__.py
│   ├── app.py
│   └── requirements.txt
├── .streamlit/
│   └── config.toml
├── logs/
│   └── .gitkeep
├── render.yaml
└── tests/
    └── test_api.py
```

Model dan preprocessing tidak diganti atau dilatih ulang. Model bundle memerlukan versi scikit-learn yang kompatibel dengan file yang tersimpan; backend saat ini dikunci ke `scikit-learn==1.9.1`.

## Jalankan lokal

Terminal 1 — backend:

```powershell
py -3.13 -m pip install -r api/requirements.txt
$env:MODEL_PATH="heart_model.joblib"
$env:PRED_LOG="logs/predictions.jsonl"
py -3.13 -m flask --app "api.app:create_app()" run --port 8000
```

Terminal 2 — frontend:

```powershell
py -3.13 -m pip install -r requirements.txt
$env:API_URL="http://127.0.0.1:8000"
py -3.13 -m streamlit run app.py
```

Frontend tersedia di `http://localhost:8501`. Gunicorn produksi:

```bash
gunicorn -w 1 -b 0.0.0.0:$PORT "api.app:create_app()"
```

## Endpoint API

- `GET /health`
- `GET /schema`
- `POST /predict`

Log prediksi berisi request ID, timestamp, risiko, kategori, dan versi model; tidak berisi fitur atau identitas pasien.

## Streamlit Community Cloud

1. Push repository ke GitHub, branch `main`.
2. Buat aplikasi Streamlit dengan Main file `app.py`.
3. Tambahkan secret:

```toml
API_URL = "https://nama-api.onrender.com"
```

Jangan mengaktifkan Flask di Streamlit Cloud.

## Render

`render.yaml` menyediakan konfigurasi web service:

- Build: `python -m pip install -r api/requirements.txt`
- Start: `gunicorn -w 1 -b 0.0.0.0:$PORT "api.app:create_app()"`
- Health check: `/health`
- `MODEL_PATH=heart_model.joblib`
- `PRED_LOG=logs/predictions.jsonl`

Pastikan root repository berisi `heart_model.joblib` dan `heart_pipeline.py`, lalu deploy Blueprint atau buat Web Service manual. Gunakan URL Render sebagai `API_URL` pada Streamlit.

## Pengujian

```powershell
py -3.13 -m pip install pytest
py -3.13 -m pytest -q
```

## Catatan keamanan dan medis

Frontend tidak memuat model atau pipeline, API tidak menyimpan fitur kesehatan pada log, dan semua respons model harus diperlakukan sebagai alat bantu keputusan, bukan diagnosis medis.
