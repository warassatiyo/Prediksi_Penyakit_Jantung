from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st


NOTE = "Alat bantu keputusan klinis, bukan pengganti diagnosis dokter."


def get_api_url() -> str:
    url = os.getenv("API_URL", "").strip()
    if not url:
        try:
            url = str(st.secrets["API_URL"]).strip()
        except Exception:
            url = ""
    return url.rstrip("/")


@st.cache_data(ttl=30)
def api_get(api_url: str, path: str, timeout: float = 8.0):
    return requests.get(f"{api_url}{path}", timeout=timeout)


def api_status(api_url: str) -> dict[str, Any]:
    if not api_url:
        return {"ok": False, "message": "API_URL belum dikonfigurasi."}
    try:
        response = api_get(api_url, "/health")
        response.raise_for_status()
        return {"ok": True, "data": response.json()}
    except requests.RequestException as exc:
        return {"ok": False, "message": f"API tidak dapat dijangkau: {exc}"}
    except ValueError:
        return {"ok": False, "message": "API mengembalikan respons yang tidak valid."}


st.set_page_config(page_title="Prediksi Penyakit Jantung", page_icon="❤", layout="wide")
st.title("Dashboard Prediksi Penyakit Jantung")
st.caption(NOTE)

api_url = get_api_url()
status = api_status(api_url)
with st.sidebar:
    st.header("Status API")
    if status["ok"]:
        st.success("Terhubung")
        st.json(status["data"])
    else:
        st.error(status["message"])

if not api_url:
    st.info("Atur API_URL pada Streamlit Secrets atau environment variable.")
    st.stop()

try:
    schema_response = api_get(api_url, "/schema")
    schema_response.raise_for_status()
    schema = schema_response.json()
except requests.RequestException as exc:
    st.error(f"Tidak dapat mengambil spesifikasi fitur dari API: {exc}")
    st.stop()
except ValueError:
    st.error("Respons /schema dari API tidak valid.")
    st.stop()

features = schema["features"]
payload: dict[str, Any] = {}

st.subheader("Data pasien")
cols = st.columns(2)
for index, name in enumerate(schema["raw_features"]):
    spec = features[name]
    container = cols[index % 2]
    optional = name in schema.get("optional", [])
    with container:
        if "values" in spec:
            choices = [(str(value), int(value), spec["values"][str(value)]) for value in spec["values"]]
            labels = [f"{value} - {label}" for _, value, label in choices]
            if optional:
                labels = ["Tidak diketahui"] + labels
                selected = st.selectbox(spec["label"], labels, key=name)
                payload[name] = None if selected == "Tidak diketahui" else int(selected.split(" - ", 1)[0])
            else:
                selected = st.selectbox(spec["label"], labels, key=name)
                payload[name] = int(selected.split(" - ", 1)[0])
        else:
            payload[name] = st.number_input(
                spec["label"],
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                value=float(spec["default"]),
                key=name,
            )

if st.button("Prediksi risiko", type="primary", use_container_width=True):
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=12)
    except requests.RequestException as exc:
        st.error(f"API tidak tersedia: {exc}")
    else:
        if response.status_code == 422:
            try:
                st.error(response.json().get("details", "Input tidak valid"))
            except ValueError:
                st.error("Input tidak valid.")
        elif response.status_code >= 500:
            try:
                st.error(response.json().get("error", "Terjadi kesalahan pada API"))
            except ValueError:
                st.error("Terjadi kesalahan pada API")
        elif not response.ok:
            st.error(f"API mengembalikan HTTP {response.status_code}.")
        else:
            try:
                result = response.json()
            except ValueError:
                st.error("Respons prediksi tidak valid.")
            else:
                risk = float(result["risk"])
                left, right = st.columns([1, 2])
                with left:
                    st.metric("Skor risiko", f"{risk:.3f}")
                    st.metric("Kategori", result["prediction"].upper())
                    st.progress(min(max(risk, 0.0), 1.0))
                with right:
                    st.subheader("Faktor berpengaruh")
                    factors = result.get("top_factors", [])
                    if factors:
                        chart_data = {item["label"]: abs(float(item["contribution"])) for item in factors}
                        st.bar_chart(chart_data)
                        for item in factors:
                            st.write(f"{item['label']}: {item['effect']} ({item['contribution']})")
                st.caption(
                    f"Versi model: {result.get('model_version', '-')} | "
                    f"Latency: {result.get('latency_ms', '-')} ms | "
                    f"Request ID: {result.get('request_id', '-')}"
                )
                imputed = result.get("imputed_fields", [])
                if imputed:
                    st.info("Fitur diimputasi: " + ", ".join(imputed))
                st.warning(NOTE)
