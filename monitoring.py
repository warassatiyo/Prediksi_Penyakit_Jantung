"""
monitoring.py
- Log prediksi (JSON Lines) dibaca kembali sebagai DataFrame
- Deteksi data drift dengan PSI (Population Stability Index)
- Aturan re-training: tiap 6 bulan ATAU akurasi turun > 5 poin persentase ATAU drift signifikan

CLI:  python monitoring.py --model heart_model.joblib --log logs/predictions.jsonl
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from heart_pipeline import RAW_FEATURES, FEATURE_SPECS   # noqa: F401  (juga dibutuhkan saat unpickle)

PSI_WARN, PSI_ALERT = 0.10, 0.25     # <0.10 stabil | 0.10-0.25 waspada | >0.25 drift signifikan
MIN_SAMPLES = 30                     # PSI tidak andal untuk sampel yang terlalu sedikit
RETRAIN_MONTHS = 6
MAX_ACC_DROP = 0.05                  # 5 poin persentase


# ----------------------------------------------------------------------------- #
def build_reference_stats(X_ref: pd.DataFrame, risk_ref=None, n_bins: int = 5) -> dict:
    """Ringkasan distribusi data training (tanpa menyimpan data pasien mentah)."""
    ref = {"n": int(len(X_ref)), "features": {}}
    for col in RAW_FEATURES:
        s = X_ref[col].dropna().astype(float)
        if "values" in FEATURE_SPECS[col]:
            cats = list(FEATURE_SPECS[col]["values"])
            props = [float((s == c).mean()) for c in cats]
            ref["features"][col] = {"kind": "categorical", "cats": cats, "props": props}
        else:
            edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)[1:-1])).tolist()
            idx = np.digitize(s, edges)
            props = [float((idx == k).mean()) for k in range(len(edges) + 1)]
            ref["features"][col] = {"kind": "numeric", "edges": edges, "props": props}
    if risk_ref is not None:
        ref["risk_mean"] = float(np.mean(risk_ref))
    return ref


def psi(ref_props, cur_props, eps: float = 1e-4) -> float:
    r = np.clip(np.asarray(ref_props, float), eps, None)
    c = np.clip(np.asarray(cur_props, float), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def compute_drift(ref: dict, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, f in ref["features"].items():
        s = cur[col].dropna().astype(float)
        if f["kind"] == "categorical":
            cp = [float((s == c).mean()) for c in f["cats"]]
        else:
            idx = np.digitize(s, f["edges"])
            cp = [float((idx == k).mean()) for k in range(len(f["edges"]) + 1)]
        v = psi(f["props"], cp)
        status = "DRIFT" if v > PSI_ALERT else "waspada" if v > PSI_WARN else "stabil"
        rows.append({"feature": col, "psi": round(v, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- #
def load_log(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame([{**r["inputs"], "request_id": r["request_id"], "timestamp": r["timestamp"],
                        "risk": r["risk"], "prediction": r["prediction"],
                        "model_version": r["model_version"]} for r in recs])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def performance_check(log_df: pd.DataFrame, feedback: pd.DataFrame, baseline_accuracy: float) -> dict:
    """feedback: kolom request_id, outcome (1=sakit, 0=sehat) hasil diagnosis akhir."""
    m = log_df.merge(feedback, on="request_id")
    if m.empty:
        return {"n_labeled": 0, "accuracy": None, "drop": None, "alert": False}
    acc = float(((m["prediction"] == "sakit").astype(int) == m["outcome"]).mean())
    drop = baseline_accuracy - acc
    return {"n_labeled": int(len(m)), "accuracy": round(acc, 4), "drop": round(drop, 4),
            "alert": bool(drop > MAX_ACC_DROP)}


def should_retrain(trained_at: str, today: datetime | None = None, current_accuracy: float | None = None,
                   baseline_accuracy: float | None = None, drift_df: pd.DataFrame | None = None) -> dict:
    today = today or datetime.now(timezone.utc)
    t0 = datetime.fromisoformat(trained_at)
    if t0.tzinfo is None:
        t0 = t0.replace(tzinfo=timezone.utc)
    months = (today - t0).days / 30.44
    reasons = []
    if months >= RETRAIN_MONTHS:
        reasons.append(f"model berumur {months:.1f} bulan (>= {RETRAIN_MONTHS} bulan)")
    if current_accuracy is not None and baseline_accuracy is not None:
        if baseline_accuracy - current_accuracy > MAX_ACC_DROP:
            reasons.append(f"akurasi turun {baseline_accuracy - current_accuracy:.1%} (> {MAX_ACC_DROP:.0%})")
    if drift_df is not None and (drift_df["status"] == "DRIFT").any():
        feats = ", ".join(drift_df.loc[drift_df["status"] == "DRIFT", "feature"])
        reasons.append(f"data drift signifikan pada: {feats}")
    return {"retrain": bool(reasons), "reasons": reasons, "model_age_months": round(months, 1)}


# ----------------------------------------------------------------------------- #
def main():
    import joblib
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="heart_model.joblib")
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--feedback", default=None, help="CSV: request_id,outcome")
    a = ap.parse_args()
    bundle = joblib.load(a.model)
    log = load_log(a.log)
    print(f"Prediksi tercatat: {len(log)}")
    drift = None
    if len(log) >= MIN_SAMPLES:
        drift = compute_drift(bundle.reference_stats, log)
        print(drift.to_string(index=False))
        print(f"Rata-rata risiko: log={log['risk'].mean():.3f} vs training={bundle.reference_stats.get('risk_mean', float('nan')):.3f}")
    else:
        print(f"Data < {MIN_SAMPLES} baris: drift belum dapat dinilai secara andal.")
    acc = None
    base = bundle.metadata.get("baseline_accuracy")
    if a.feedback and len(log):
        perf = performance_check(log, pd.read_csv(a.feedback), base)
        print("Performa:", perf)
        acc = perf["accuracy"]
    print("Keputusan re-training:", should_retrain(bundle.metadata["trained_at"], current_accuracy=acc,
                                                   baseline_accuracy=base, drift_df=drift))


if __name__ == "__main__":
    main()
