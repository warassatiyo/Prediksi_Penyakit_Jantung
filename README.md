# Prediksi Penyakit Jantung — CRISP-DM (Cleveland, 303 pasien)

| File | Isi |
|---|---|
| `Heart_Disease_CRISP-DM.ipynb` | Notebook lengkap 6 fase (sudah berisi output & grafik) |
| `Final_Report.md` | Final report: dokumentasi 6 fase + hasil |
| `heart_pipeline.py` | Preprocessing (imputasi → clip IQR → one-hot → VIF → scaling) + bundle model + penjelasan per pasien |
| `app.py` | API Flask `POST /predict`, `GET /health` |
| `monitoring.py` | Log prediksi, drift PSI, aturan re-training (CLI) |
| `heart_model.joblib` | Model yang siap dipakai API |

## Menjalankan
```bash
# Windows (Python 3.13)
py -3.13 -m pip install -r requirements.txt
jupyter notebook Heart_Disease_CRISP-DM.ipynb    # atau unggah ke Google Colab -> Run all (~3-4 menit, 1 CPU)

py -3.13 app.py                                    # API di http://localhost:8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"age":63,"sex":1,"cp":4,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'
py -3.13 monitoring.py --model heart_model.joblib --log logs/predictions.jsonl
```
Produksi: `gunicorn -w 2 -b 0.0.0.0:8000 "app:create_app()"`.

## Catatan penting
- `ca` dan `thal` boleh dikosongkan (null) pada request → diimputasi persis seperti saat training, dan dilaporkan di `imputed_fields`.
- Kodifikasi UCI: `cp` 1–4, `restecg` 0–2, `slope` 1–3, `thal` ∈ {3, 6, 7}, `ca` 0–3.
- Notebook menulis ulang `heart_pipeline.py`, `app.py`, `monitoring.py` lewat `%%writefile` agar self-contained (Colab).
- Hasil grid search di-cache di `cache/` saat notebook dijalankan; hapus folder itu untuk menghitung ulang.
- **Alat bantu keputusan klinis, bukan pengganti diagnosis dokter.** Belum divalidasi pada populasi Indonesia.
