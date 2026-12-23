from __future__ import annotations

import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from heart_pipeline import FEATURE_SPECS, RAW_FEATURES, HeartRiskBundle  # noqa: E402

NOTE = "Alat bantu keputusan klinis, bukan pengganti diagnosis dokter."
OPTIONAL = {"ca", "thal"}


def _schema_feature(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"label": spec["label"]}
    if "values" in spec:
        result["values"] = {str(k): v for k, v in spec["values"].items()}
        result["default"] = str(next(iter(spec["values"])))
    else:
        result["min"] = spec["min"]
        result["max"] = spec["max"]
        result["default"] = spec["min"]
    return result


def validate(payload: Any):
    if not isinstance(payload, dict):
        return None, ["Body harus berupa objek JSON"]

    unknown = sorted(set(payload) - set(RAW_FEATURES))
    errors = [f"Fitur tidak dikenal: {name}" for name in unknown]
    clean: dict[str, float] = {}

    for name in RAW_FEATURES:
        value = payload.get(name)
        if name in OPTIONAL and (name not in payload or value is None):
            clean[name] = float("nan")
            continue
        if name not in payload or value is None:
            errors.append(f"'{name}' wajib diisi")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"'{name}' harus berupa angka")
            continue
        if not math.isfinite(float(value)):
            errors.append(f"'{name}' harus berupa angka berhingga")
            continue

        spec = FEATURE_SPECS[name]
        numeric_value = float(value)
        if "values" in spec:
            allowed = [float(key) for key in spec["values"]]
            if numeric_value not in allowed:
                values = sorted(int(k) for k in spec["values"])
                errors.append(f"'{name}' harus salah satu dari {values}")
        elif not (spec["min"] <= numeric_value <= spec["max"]):
            errors.append(f"'{name}' di luar rentang wajar [{spec['min']}, {spec['max']}]")
        clean[name] = numeric_value

    return (clean if not errors else None), errors


def create_app(model_path: str | None = None, log_path: str | None = None) -> Flask:
    app = Flask(__name__)
    model_setting = model_path or os.getenv("MODEL_PATH")
    resolved_model = Path(model_setting) if model_setting else PROJECT_ROOT / "heart_model.joblib"
    if not resolved_model.is_absolute():
        resolved_model = PROJECT_ROOT / resolved_model
    log_setting = log_path or os.getenv("PRED_LOG")
    resolved_log = Path(log_setting) if log_setting else PROJECT_ROOT / "logs" / "predictions.jsonl"
    if not resolved_log.is_absolute():
        resolved_log = PROJECT_ROOT / resolved_log
    resolved_log.parent.mkdir(parents=True, exist_ok=True)

    bundle: HeartRiskBundle | None = None
    try:
        if not resolved_model.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {resolved_model}")
        bundle = joblib.load(resolved_model)
        if not hasattr(bundle, "predict_proba") or not hasattr(bundle, "explain"):
            raise TypeError("Format bundle model tidak valid")
    except Exception as exc:
        app.logger.error("Gagal memuat model: %s", exc)

    @app.get("/health")
    def health():
        if bundle is None:
            return jsonify(status="error", error="Model tidak tersedia"), 503
        return jsonify(
            status="ok",
            model=bundle.model_name,
            version=bundle.metadata["version"],
            threshold=bundle.threshold,
        )

    @app.get("/schema")
    def schema():
        return jsonify(
            raw_features=RAW_FEATURES,
            optional=sorted(OPTIONAL),
            features={name: _schema_feature(name, FEATURE_SPECS[name]) for name in RAW_FEATURES},
            note=NOTE,
        )

    @app.post("/predict")
    def predict():
        started = time.perf_counter()
        if bundle is None:
            return jsonify(error="Model tidak tersedia"), 503
        data, errors = validate(request.get_json(silent=True))
        if errors:
            return jsonify(error="input tidak valid", details=errors), 422

        try:
            X = pd.DataFrame([data])[RAW_FEATURES]
            imputed = [name for name in RAW_FEATURES if math.isnan(data[name])]
            risk = float(bundle.predict_proba(X)[0])
            factors = bundle.explain(X, top_k=5)[0]
        except Exception:
            app.logger.exception("Prediksi gagal")
            return jsonify(error="Prediksi gagal diproses"), 500

        request_id = uuid.uuid4().hex[:12]
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        prediction = "sakit" if risk >= bundle.threshold else "sehat"
        try:
            with resolved_log.open("a", encoding="utf-8") as log_file:
                log_file.write(
                    json.dumps(
                        {
                            "request_id": request_id,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "risk": round(risk, 4),
                            "prediction": prediction,
                            "model_version": bundle.metadata["version"],
                        }
                    )
                    + "\n"
                )
        except OSError:
            app.logger.exception("Gagal menulis log prediksi")

        return jsonify(
            risk=round(risk, 3),
            prediction=prediction,
            top_factors=factors,
            imputed_fields=imputed,
            threshold=bundle.threshold,
            request_id=request_id,
            model_version=bundle.metadata["version"],
            latency_ms=latency_ms,
            note=NOTE,
        )

    return app
