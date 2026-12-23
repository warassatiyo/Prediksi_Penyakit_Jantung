"""
heart_pipeline.py
Preprocessing (sklearn-compatible) + bundle model untuk prediksi penyakit jantung (Cleveland).

Satu-satunya sumber kebenaran untuk preprocessing: dipakai di notebook (training)
DAN di API (inference) sehingga tidak ada training/serving skew.
Semua statistik (median, modus, batas IQR, VIF, mean/std scaler) hanya dipelajari
dari data yang diberikan ke .fit()  ->  tidak ada data leakage.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --------------------------------------------------------------------------- #
# Definisi fitur (kodifikasi UCI)
# --------------------------------------------------------------------------- #
RAW_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]   # imputasi median + clip IQR + scaling
ORDINAL_NUM = ["ca"]                                             # imputasi median (0-3)
BINARY = ["fbs", "exang"]                                        # imputasi modus
CATEGORICAL = {"sex": [0, 1], "cp": [1, 2, 3, 4], "restecg": [0, 1, 2],
               "slope": [1, 2, 3], "thal": [3, 6, 7]}            # imputasi modus + one-hot

FEATURE_SPECS = {
    "age":      {"label": "Usia (tahun)", "min": 1, "max": 120},
    "sex":      {"label": "Jenis kelamin", "values": {0: "perempuan", 1: "laki-laki"}},
    "cp":       {"label": "Tipe nyeri dada", "values": {1: "angina tipikal", 2: "angina atipikal",
                                                       3: "nyeri non-anginal", 4: "asimtomatik"}},
    "trestbps": {"label": "Tekanan darah istirahat (mmHg)", "min": 50, "max": 300},
    "chol":     {"label": "Kolesterol serum (mg/dl)", "min": 50, "max": 700},
    "fbs":      {"label": "Gula darah puasa > 120 mg/dl", "values": {0: "tidak", 1: "ya"}},
    "restecg":  {"label": "EKG istirahat", "values": {0: "normal", 1: "kelainan gelombang ST-T",
                                                      2: "hipertrofi ventrikel kiri"}},
    "thalach":  {"label": "Detak jantung maksimum", "min": 40, "max": 250},
    "exang":    {"label": "Angina akibat olahraga", "values": {0: "tidak", 1: "ya"}},
    "oldpeak":  {"label": "ST depression (oldpeak)", "min": 0, "max": 10},
    "slope":    {"label": "Kemiringan segmen ST", "values": {1: "menanjak", 2: "datar", 3: "menurun"}},
    "ca":       {"label": "Jumlah pembuluh darah utama (fluoroskopi)",
                 "values": {0: "0 pembuluh", 1: "1 pembuluh", 2: "2 pembuluh", 3: "3 pembuluh"}},
    "thal":     {"label": "Thalassemia", "values": {3: "normal", 6: "defek tetap", 7: "defek reversibel"}},
}


def _vif(D: pd.DataFrame) -> pd.Series:
    """VIF tiap kolom (dengan intercept). Kolom konstan / kolinear sempurna -> inf."""
    A = np.column_stack([np.ones(len(D)), D.values.astype(float)])
    out = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for i in range(D.shape[1]):
            v = variance_inflation_factor(A, i + 1)
            out.append(np.inf if not np.isfinite(v) else v)
    return pd.Series(out, index=D.columns)


class HeartPreprocessor(BaseEstimator, TransformerMixin):
    """Imputasi -> clip outlier (IQR) -> one-hot -> seleksi VIF -> StandardScaler (fit di train saja)."""

    def __init__(self, iqr_k: float = 1.5, vif_threshold: float = 10.0, drop_first: bool = True):
        self.iqr_k = iqr_k
        self.vif_threshold = vif_threshold
        self.drop_first = drop_first

    # -- helpers ------------------------------------------------------------ #
    def _prep_raw(self, X):
        X = pd.DataFrame(X)[RAW_FEATURES].astype(float).copy()
        return X.fillna(self.fill_values_)

    def _clip(self, X):
        for c, (lo, hi) in self.clip_bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X

    def _encode(self, X):
        out = X[CONTINUOUS + ORDINAL_NUM + BINARY].copy()
        for col, cats in CATEGORICAL.items():
            for c in (cats[1:] if self.drop_first else cats):
                out[f"{col}_{c}"] = (X[col] == c).astype(float)
        return out

    # -- API sklearn -------------------------------------------------------- #
    def fit(self, X, y=None):
        X = pd.DataFrame(X)[RAW_FEATURES].astype(float)
        # 1) Imputasi: median (numerik), modus (kategorikal/biner) -- dari TRAIN saja
        self.fill_values_ = {c: float(X[c].median()) for c in CONTINUOUS + ORDINAL_NUM}
        self.fill_values_.update({c: float(X[c].mode().iloc[0]) for c in BINARY + list(CATEGORICAL)})
        Xi = X.fillna(self.fill_values_)
        # 2) Outlier: batas IQR dari TRAIN -> clip
        q1, q3 = Xi[CONTINUOUS].quantile(0.25), Xi[CONTINUOUS].quantile(0.75)
        iqr = q3 - q1
        self.clip_bounds_ = {c: (float(q1[c] - self.iqr_k * iqr[c]), float(q3[c] + self.iqr_k * iqr[c]))
                             for c in CONTINUOUS}
        Xc = self._clip(Xi.copy())
        # 3) One-hot (drop_first -> menghindari dummy-variable trap)
        D = self._encode(Xc)
        # 4) Multikolinearitas: hapus iteratif fitur dengan VIF tertinggi bila > threshold
        self.vif_initial_ = _vif(D)
        cols, self.dropped_ = list(D.columns), []
        while len(cols) > 2:
            v = _vif(D[cols])
            worst = v.idxmax()
            if v[worst] <= self.vif_threshold:
                break
            self.dropped_.append((worst, float(v[worst])))
            cols.remove(worst)
        self.vif_final_ = _vif(D[cols])
        self.feature_names_ = cols
        # 5) Scaling: hanya kolom kontinu yang tersisa, fit di TRAIN saja
        self.scale_cols_ = [c for c in CONTINUOUS if c in cols]
        self.scaler_ = StandardScaler().fit(D[self.scale_cols_])
        return self

    def transform(self, X):
        Xc = self._clip(self._prep_raw(X))
        D = self._encode(Xc)[self.feature_names_].copy()
        D[self.scale_cols_] = self.scaler_.transform(D[self.scale_cols_])
        return D

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


# --------------------------------------------------------------------------- #
# Bundle model untuk deployment
# --------------------------------------------------------------------------- #
def _base_col(feature_name: str) -> str:
    """'cp_4' -> 'cp', 'age' -> 'age'."""
    return feature_name.split("_")[0]


class HeartRiskBundle:
    """Pipeline (preprocessing + model) + threshold + metadata + penjelasan per pasien."""

    def __init__(self, pipeline, threshold, model_name, metadata, reference_stats=None):
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.model_name = model_name
        self.metadata = metadata
        self.reference_stats = reference_stats
        self._explainer = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_explainer"] = None          # explainer SHAP dibangun ulang saat dipakai
        return state

    # -- prediksi ------------------------------------------------------------ #
    def predict_proba(self, X_raw) -> np.ndarray:
        return self.pipeline.predict_proba(pd.DataFrame(X_raw)[RAW_FEATURES])[:, 1]

    def predict(self, X_raw) -> np.ndarray:
        return (self.predict_proba(X_raw) >= self.threshold).astype(int)

    # -- penjelasan ---------------------------------------------------------- #
    def contributions(self, Xt: pd.DataFrame) -> np.ndarray:
        """Kontribusi tiap fitur (ruang log-odds) terhadap kelas 'sakit'. Bentuk (n, n_fitur)."""
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "coef_"):                              # model linear: coef * (x - mean_train)
            mean = np.asarray(self.metadata["background_mean"], dtype=float)
            return (Xt.values - mean) * clf.coef_[0]
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(clf)
        sv = self._explainer.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        return sv[:, :, 1] if sv.ndim == 3 else sv

    @staticmethod
    def _describe(col, raw_value):
        spec = FEATURE_SPECS[col]
        if pd.isna(raw_value):
            return spec["label"], "tidak tersedia (diimputasi)"
        if "values" in spec:
            return spec["label"], spec["values"].get(int(round(raw_value)), str(raw_value))
        return spec["label"], round(float(raw_value), 2)

    def explain(self, X_raw, top_k: int = 5):
        """Faktor teratas per pasien (kontribusi dijumlahkan per variabel asli)."""
        X_raw = pd.DataFrame(X_raw)[RAW_FEATURES]
        Xt = self.pipeline.named_steps["prep"].transform(X_raw)
        contrib = self.contributions(Xt)
        names = list(Xt.columns)
        results = []
        for i in range(len(X_raw)):
            per_var: dict[str, float] = {}
            for j, n in enumerate(names):
                per_var[_base_col(n)] = per_var.get(_base_col(n), 0.0) + float(contrib[i, j])
            ranked = sorted(per_var.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
            row = []
            for col, val in ranked:
                label, shown = self._describe(col, X_raw.iloc[i][col])
                row.append({"feature": col, "label": label, "value": shown,
                            "contribution": round(val, 4),
                            "effect": "meningkatkan risiko" if val > 0 else "menurunkan risiko"})
            results.append(row)
        return results
