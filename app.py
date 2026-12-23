"""
app.py  --  API prediksi risiko penyakit jantung (Flask)

Jalankan (dev)  :  python app.py
Jalankan (prod) :  gunicorn -w 2 -b 0.0.0.0:8000 "app:create_app()"

POST /predict   body JSON: 13 fitur pasien (kodifikasi UCI)
GET  /health
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from heart_pipeline import RAW_FEATURES, FEATURE_SPECS, HeartRiskBundle  # noqa: F401  (dibutuhkan joblib)

NOTE = "Alat bantu keputusan klinis, bukan pengganti diagnosis dokter."
OPTIONAL = {"ca", "thal"}     # butuh fluoroskopi / tes thallium -> boleh kosong (diimputasi seperti saat training)


def validate(payload):
    """Kembalikan (data_bersih, daftar_error)."""
    if not isinstance(payload, dict):
        return None, ["Body harus berupa objek JSON"]
    clean, errors = {}, []
    for f in RAW_FEATURES:
        v = payload.get(f)
        if v is None:
            if f in OPTIONAL:
                clean[f] = float("nan")
            else:
                errors.append(f"'{f}' wajib diisi")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
            errors.append(f"'{f}' harus berupa angka")
            continue
        spec = FEATURE_SPECS[f]
        if "values" in spec:
            if v not in spec["values"]:
                errors.append(f"'{f}' harus salah satu dari {list(spec['values'])}")
        elif not (spec["min"] <= v <= spec["max"]):
            errors.append(f"'{f}' di luar rentang wajar [{spec['min']}, {spec['max']}]")
        clean[f] = float(v)
    return (clean if not errors else None), errors


def create_app(model_path: str | None = None, log_path: str | None = None) -> Flask:
    model_path = model_path or os.getenv("MODEL_PATH", "heart_model.joblib")
    log_path = Path(log_path or os.getenv("PRED_LOG", "logs/predictions.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    bundle: HeartRiskBundle = joblib.load(model_path)
    version = bundle.metadata["version"]
    # warm-up: bangun explainer & jalankan sekali agar request pertama tidak lambat
    warm = pd.DataFrame([{f: (list(s["values"])[0] if "values" in s else s["min"]) for f, s in FEATURE_SPECS.items()}])
    bundle.predict_proba(warm); bundle.explain(warm, top_k=1)

    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=bundle.model_name, version=version, threshold=bundle.threshold)

    @app.post("/predict")
    def predict():
        t0 = time.perf_counter()
        data, errors = validate(request.get_json(silent=True))
        if errors:
            return jsonify(error="input tidak valid", details=errors), 422
        X = pd.DataFrame([data])[RAW_FEATURES]
        imputed = [f for f in RAW_FEATURES if math.isnan(data[f])]
        risk = float(bundle.predict_proba(X)[0])
        prediction = "sakit" if risk >= bundle.threshold else "sehat"
        factors = bundle.explain(X, top_k=5)[0]
        rid = uuid.uuid4().hex[:12]
        with log_path.open("a", encoding="utf-8") as fh:        # log tanpa identitas pasien
            fh.write(json.dumps({"request_id": rid, "timestamp": datetime.now(timezone.utc).isoformat(),
                                 "inputs": {k: (None if math.isnan(v) else v) for k, v in data.items()}, "risk": round(risk, 4), "prediction": prediction,
                                 "model_version": version}) + "\n")
        return jsonify(risk=round(risk, 3), prediction=prediction, top_factors=factors, imputed_fields=imputed,
                       threshold=bundle.threshold, request_id=rid, model_version=version,
                       latency_ms=round((time.perf_counter() - t0) * 1000, 1), note=NOTE)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
