# Final Report — Prediksi Penyakit Jantung dengan CRISP-DM

**Dataset:** Heart Disease UCI, subset Cleveland (303 pasien, 13 fitur + target) · **Bahasa:** Python · **Model versi:** 1.0.0 · **Tanggal:** 20 Desember 2026

---

## Ringkasan Eksekutif

| | |
|---|---|
| **Model final** | Logistic Regression ter-tuning (L1, C = 1) + threshold keputusan **0,37** |
| **Test set (n = 46)** | F1 **0,833** · AUC **0,943** · Recall **0,952** · Precision 0,741 |
| **Nested CV (n = 303)** | F1 **0,821** · AUC **0,905** · Recall **0,856** · Precision 0,788 |
| **KPI** | AUC ≥ 0,90 ✅ · Recall ≥ 0,85 ✅ · **F1 ≥ 0,85 ❌** (≈ 0,82–0,83) |
| **Latensi API** | rata-rata 20 ms, p95 25 ms (target < 1000 ms ✅) |
| **Keputusan** | **Belum layak deploy penuh/otomatis.** Layak untuk **pilot terbatas sebagai alat bantu keputusan** (dokter tetap memutuskan, mulai dari *shadow mode*), sambil mengumpulkan data lokal. |

Tiga hal yang perlu dipahami pembaca:
1. **Target F1 ≥ 0,85 belum tercapai**, baik pada test set maupun nested CV. Recall dan AUC memenuhi target.
2. **Selisih antar model tidak bermakna secara statistik.** Empat model berada pada CV AUC 0,904–0,913 dengan simpangan baku 0,03–0,04. Model yang lebih kompleks (RF, XGBoost) **tidak** terbukti lebih baik dari Logistic Regression sederhana.
3. **Dengan 46 pasien test, CI sangat lebar** (F1: 0,70–0,93; AUC: 0,86–1,00). Angka test jangan dibaca sebagai kinerja pasti; nested CV pada 303 pasien lebih andal.

> **Sumber data:** server UCI tidak dapat dijangkau dari lingkungan pengembangan, sehingga data diambil dari *mirror* GitHub berisi data Cleveland yang sama (303 baris; baris pertama identik dengan `processed.cleveland.data`: 63,1,1,145,233,1,2,150,0,2.3,3,0,6) lalu dikonversi ke kodifikasi UCI. Notebook otomatis memakai file UCI asli bila tersedia (`data/processed.cleveland.data`).

---

## Fase 1 — Business Understanding

- **Tujuan:** membantu dokter mendeteksi risiko penyakit jantung lebih awal dari data pemeriksaan rutin, agar pasien berisiko segera dirujuk ke pemeriksaan lanjutan.
- **Tujuan data mining:** klasifikasi biner (0 = sehat, 1 = sakit) dengan keluaran probabilitas risiko yang dapat dijelaskan.
- **KPI sukses:** F1 ≥ 0,85 · AUC-ROC ≥ 0,90 · Recall ≥ 0,85.
- **Stakeholder:** dokter (pengguna utama), tim medis, tim sistem informasi RS (integrasi), manajemen RS.
- **Constraint:** model *explainable*; latensi < 1 detik; log tanpa identitas pasien.
- **Risiko utama:** *false negative* (pasien sakit diprediksi sehat). Karena itu threshold dipilih untuk menjaga recall ≥ 0,85, bukan memakai 0,5 secara default.

## Fase 2 — Data Understanding

Laporan lengkap: `figures/eda_01…05`, `models/data_quality_report.csv`, `models/outlier_report.csv`.

| Pemeriksaan | Temuan |
|---|---|
| Ukuran | 303 baris × 14 kolom |
| Missing value | **6 sel**: `ca` 4, `thal` 2 (masing-masing di baris berbeda) |
| Nilai tidak valid | **0** (domain UCI: `cp` 1–4, `restecg` 0–2, `slope` 1–3, `ca` 0–3, `thal` ∈ {3,6,7}; rentang numerik wajar) |
| Duplikat | 0 |
| Distribusi kelas | sehat 164 (54,1%) vs sakit 139 (45,9%) → rasio minoritas/mayoritas 0,85, **relatif seimbang** |
| Outlier (IQR) | `trestbps` 9, `chol` 5, `oldpeak` 5, `thalach` 1, `age` 0 (Z > 3: 2, 4, 2, 1, 0) |
| Korelasi tertinggi dengan target | `thal` 0,53 · `ca` 0,46 · `exang` 0,43 · `oldpeak` 0,43 · `thalach` −0,42 · `cp` 0,41 |
| Korelasi antar-fitur tertinggi | `oldpeak`–`slope` (0,58); tidak ada pasangan > 0,8 |

Catatan: contoh `thal = 0` pada brief berasal dari kodifikasi versi Kaggle; pada kodifikasi UCI domain `thal` adalah {3, 6, 7}, dan tidak ditemukan nilai di luar domain.

## Fase 3 — Data Preparation

| Langkah | Keputusan | Alasan |
|---|---|---|
| Split | 70/15/15 stratified → train 212 / val 45 / test 46 (sakit 97 / 21 / 21) | dilakukan **sebelum** transformasi apa pun |
| Imputasi | median (`age, trestbps, chol, thalach, oldpeak, ca`), modus (kategorikal/biner) — dari train | hanya 6 sel hilang |
| Outlier | clip (winsorize) pada batas IQR × 1,5 dari train | nilai klinis masih wajar; menghapus baris akan membuang data dari 303 yang sudah kecil |
| Encoding | one-hot `sex, cp, restecg, slope, thal` (drop-first) | menghindari dummy-variable trap |
| Multikolinearitas | VIF iteratif, hapus bila > 10 → **tidak ada fitur dibuang** (VIF maks 5.28) | |
| Scaling | `StandardScaler` pada 5 fitur kontinu, fit di train | dummy tidak perlu di-scale |
| Dimensi | **18 fitur akhir**, rasio sampel:fitur = 11.8:1 ✅ (≥ 10:1) | |

**Pencegahan data leakage:** seluruh statistik (median, modus, batas IQR, VIF, mean/std scaler) dipelajari hanya oleh `HeartPreprocessor.fit()` pada data train. Kelas yang sama dibungkus dalam `Pipeline` sehingga **setiap fold cross-validation** juga mem-fit ulang preprocessing dari awal (bukan hanya sekali di awal), dan dipakai identik oleh API (tidak ada *training/serving skew*). Notebook memuat pemeriksaan otomatis (`scaler.n_samples_seen_ == len(train)`).

## Fase 4 — Modeling

Stratified 5-fold, `GridSearchCV` (refit pada AUC), preprocessing di dalam pipeline.

| Model | Hiperparameter terbaik | CV AUC (train) | CV F1 | CV Recall | Val AUC | Val F1 | Val Recall |
|---|---|---|---|---|---|---|---|
| Baseline: Logistic Regression | C=1, penalty=l2 (default) | 0,904 ± 0,038 | 0,797 | 0,764 | 0,913 | 0,750 | 0,714 |
| Logistic Regression (tuned) | {'C': 1, 'penalty': 'l1'} | 0,905 ± 0,037 | 0,803 | 0,774 | 0,905 | 0,750 | 0,714 |
| Random Forest | {'max_depth': 5, 'min_samples_split': 10, 'n_estimators': 100} | 0,905 ± 0,028 | 0,795 | 0,743 | 0,909 | 0,750 | 0,714 |
| XGBoost | {'learning_rate': 0.05, 'max_depth': 2, 'min_child_weight': 3, 'n_estimators': 100} | 0,913 ± 0,031 | 0,813 | 0,764 | 0,887 | 0,722 | 0,619 |

*Val = 45 pasien, threshold 0,5. Grid: LR `C` × `penalty`; RF `n_estimators` × `max_depth` × `min_samples_split`; XGBoost `n_estimators` × `max_depth` × `learning_rate` × `min_child_weight`.*

**Pemilihan model.** Kriteria awal: CV AUC tertinggi → **XGBoost** (0,913). Namun keempat model berada dalam satu simpangan baku satu sama lain, sehingga perbedaannya tidak bermakna. Lihat iterasi di Fase 5.

## Fase 5 — Evaluation

**Protokol:** model di-refit pada train + val (257) → threshold dari prediksi *out-of-fold* (F1 tertinggi dengan recall ≥ 0,85) → evaluasi di test (46) → CI bootstrap → nested CV pada 303 pasien.

### 5.1 Iterasi (KPI tidak tercapai → kembali ke Fase 4)

| Model | Test F1 | Test AUC | Test Recall | Nested F1 | Nested AUC | Nested Recall |
|---|---|---|---|---|---|---|
| Baseline LR (thr 0,50) | 0,905 | 0,943 | 0,905 | 0,837 | 0,913 | 0,813 |
| Iterasi 1: XGBoost (thr 0,30) | 0,840 | 0,922 | 1,000 | 0,785 | 0,891 | 0,856 |
| **Iterasi 2: Logistic Regression (thr 0,37)** | 0,833 | 0,943 | 0,952 | 0,821 | 0,905 | 0,856 |

Iterasi 1 (XGBoost) gagal pada F1 (test dan nested) dan pada AUC nested (0,891). Iterasi 2 memakai **aturan 1-SE**: model dengan CV AUC dalam 1 simpangan baku dari yang terbaik dianggap setara, lalu dipilih yang paling sederhana dan *explainable* → Logistic Regression. Aturan ini ditetapkan dari CV pada train, bukan dari test.

> **Catatan integritas:** iterasi 2 dipicu setelah test set dilihat sekali, sehingga angka test iterasi 2 sedikit optimistik. Dasar keputusan yang dipakai adalah **nested CV**. Perlu dicatat pula bahwa angka test yang tinggi pada baseline (F1 0,905) kemungkinan besar sebagian merupakan fluktuasi sampel kecil: pada nested CV baseline justru recall-nya hanya 0,813, di bawah target 0,85.

### 5.2 Hasil model final pada test set (n = 46)

| Model | Accuracy | Precision | Recall | Specificity | F1 | AUC | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline LR (thr 0,50) | 0,913 | 0,905 | 0,905 | 0,920 | 0,905 | 0,943 | 19 | 23 | 2 | 2 |
| LR ter-tuning (thr 0,50) | 0,891 | 0,864 | 0,905 | 0,880 | 0,884 | 0,943 | 19 | 22 | 3 | 2 |
| **FINAL: LR (thr 0,37)** | 0,826 | 0,741 | 0,952 | 0,720 | 0,833 | 0,943 | 20 | 18 | 7 | 1 |

Grafik: `figures/eval_02_confusion_matrix.png`, `eval_03_roc.png`, `eval_01_threshold.png`.

**Final vs baseline — jujur:** model final **tidak terbukti lebih baik** dari baseline. Yang benar-benar berubah adalah **titik operasi**: threshold diturunkan dari 0,50 ke 0,37 untuk menekan *false negative* (test: FN 2 → 1; nested recall 0,820 → 0,856), dengan harga lebih banyak *false positive* (test FP 2 → 7) dan F1 lebih rendah. Itu pertukaran yang disengaja sesuai risiko utama pada Fase 1.

### 5.3 Ketidakpastian estimasi

| Metrik | Test (thr 0,37) | CI 95% bootstrap (test) | Nested CV (303) | Target | Lulus |
|---|---|---|---|---|---|
| F1 | 0,833 | 0,70–0,93 | 0,821 | ≥ 0,85 | ❌ |
| AUC-ROC | 0,943 | 0,86–1,00 | 0,905 | ≥ 0,90 | ✅ |
| Recall | 0,952 | 0,85–1,00 | 0,856 | ≥ 0,85 | ✅ (tipis pada nested) |

Pada nested CV, recall 0,856 dan AUC 0,905 hanya sedikit di atas ambang; dengan CI selebar ini, **lulus pada AUC/Recall bukan jaminan**.

### 5.4 Explainability

- **SHAP (mean |SHAP|), seluruh pasien:** `ca` (0,904), `cp_4` (0,585), `thal_7` (0,534), `sex_1` (0,399), `oldpeak` (0,344), `thalach` (0,284).
- **Permutation importance (turunnya AUC di test):** `ca` (0,041), `thal` (0,031), `cp` (0,020), `slope` (0,009).
- Arah efek sesuai pengetahuan klinis: jumlah pembuluh darah utama yang lebih banyak pada fluoroskopi, nyeri dada asimtomatik, defek thalassemia reversibel, dan ST depression yang lebih besar menaikkan risiko; detak jantung maksimum yang tinggi menurunkan risiko.
- Grafik: `figures/xai_01…04` (termasuk penjelasan per pasien).
- Catatan: L1 menolkan beberapa dummy (mis. `thal_6`, `cp_2`); permutation importance pada 46 pasien berisik.

### 5.5 Keputusan

**Belum layak deploy penuh** (F1 belum mencapai 0,85). Jalur yang direkomendasikan: **pilot terbatas, human-in-the-loop**, kumpulkan data lokal RS, validasi eksternal, lalu re-train.

## Fase 6 — Deployment

**Artefak:** `models/heart_model.joblib` (7 KB; pipeline + threshold + metadata + statistik referensi drift), `app.py`, `monitoring.py`.

**API (`POST /predict`):**
```json
// Request: 13 fitur (ca & thal boleh null -> diimputasi)
{"age":63,"sex":1,"cp":4,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}
// Response
{"risk":0.xxx, "prediction":"sakit", "threshold":0,37,
  "top_factors":[{"feature":"ca","label":"Jumlah pembuluh darah utama (fluoroskopi)","value":"3 pembuluh","contribution":2.68,"effect":"meningkatkan risiko"}, ...],
  "imputed_fields":[], "request_id":"…", "model_version":"1.0.0", "latency_ms":…, "note":"Alat bantu keputusan klinis, bukan pengganti diagnosis dokter."}
```
Validasi input (tipe, domain kategori, rentang wajar) menghasilkan HTTP 422 dengan daftar kesalahan. `top_factors` = kontribusi per variabel asli (dijumlahkan dari dummy-nya), langsung dalam bahasa klinis.

**Latensi (100 request, end-to-end termasuk penjelasan & logging):** rata-rata 19.8 ms · p95 25.2 ms · maks 26.2 ms → memenuhi < 1 detik. Model di-*warm-up* saat startup.

**Monitoring**
- **Log prediksi:** `logs/predictions.jsonl` (JSON Lines: waktu, `request_id`, input, risiko, prediksi, versi model). **Tanpa identitas pasien.**
- **Data drift:** PSI per fitur terhadap distribusi training (< 0,10 stabil · 0,10–0,25 waspada · > 0,25 drift) + perbandingan rata-rata risiko. Simulasi: lalu lintas normal PSI maks 0.23 (n = 46, berisik); populasi bergeser (usia +12, kolesterol +70, TD +20, detak maks −30) PSI maks 2.79 → terdeteksi pada `thalach`, `chol`, `age`, `trestbps`.
- **Performa:** `performance_check()` membandingkan akurasi hasil diagnosis akhir (umpan balik) dengan akurasi acuan 0,828.
- **Aturan re-training:** (a) setiap **6 bulan**, atau (b) akurasi turun **> 5 poin persentase**, atau (c) drift signifikan. Diuji pada notebook (`should_retrain()`).
- Jalankan: `python monitoring.py --model models/heart_model.joblib --log logs/predictions.jsonl`.

---

## Keterbatasan & Risiko

1. **Data kecil dan satu pusat** (Cleveland, era 1980-an): CI lebar; populasi Indonesia (profil risiko, ras, pola nyeri dada, standar pemeriksaan) berbeda → **validasi eksternal wajib** sebelum penggunaan klinis.
2. **Target F1 belum tercapai**; lulusnya AUC/Recall pada nested CV tipis.
3. **`ca` dan `thal`** butuh fluoroskopi/tes thallium yang tidak rutin di semua fasilitas — padahal merupakan prediktor paling kuat. Model tanpa keduanya akan lebih lemah; API mengimputasi nilai kosong, yang menurunkan keandalan.
4. **Threshold rendah** menghasilkan lebih banyak *false positive* (rujukan/pemeriksaan tambahan yang mungkin tidak perlu).
5. **Bukan alat diagnosis.** Hasil harus selalu ditinjau dokter.
6. Pemilihan threshold dan aturan 1-SE dilakukan pada data yang sama dengan data yang akhirnya turut dipakai estimasi nested CV (bias optimistik kecil).

## Rekomendasi Langkah Berikutnya

1. Kumpulkan data lokal RS (≥ 1.000 pasien) dan lakukan validasi eksternal/temporal.
2. Kalibrasi probabilitas (Platt/isotonic) agar `risk` dapat dibaca sebagai peluang.
3. Tambahkan fitur yang tersedia rutin (riwayat keluarga, diabetes, merokok, BMI) sebagai pengganti `ca`/`thal`.
4. Pilot *shadow mode* 3–6 bulan: catat prediksi vs diagnosis akhir, hitung ulang metrik, baru putuskan go-live.
5. Siapkan kontrol privasi/keamanan (autentikasi API, HTTPS, audit log, kepatuhan regulasi data kesehatan) sebelum integrasi ke SIMRS.
