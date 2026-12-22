import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Global Earthquake Severity Prediction System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Load artefacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    model = tf.keras.models.load_model("model.keras")
    return preprocessor, model

try:
    preprocessor, model = load_artifacts()
    ohe = preprocessor.named_transformers_["Encoding"]
    boundary_options = list(ohe.categories_[0])
    crust_options = list(ohe.categories_[1])
    month_options = list(ohe.categories_[2])
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ── Default values ─────────────────────────────────────────────────────────────
p = {
    "c1": 2, "m1": 4.5, "x1": 4.8, "e1": 12.0,
    "c7": 10, "m7": 4.6, "x7": 5.2, "e7": 13.5,
    "c30": 35, "m30": 4.5, "x30": 5.5, "e30": 14.2,
    "c90": 90, "m90": 4.6, "x90": 6.0, "e90": 15.0,
    "days": 1.5, "rate": 1.0, "dist": 120.0, "elev": -250.0,
}

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🌍 Global Earthquake Severity Prediction")
st.caption("Seismic Risk Screening • Rolling-Window & Tectonic ANN Classifier")

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Keep `preprocessor.pkl` and `model.keras` in this folder.\n\n`{load_error}`"
    )
    st.stop()

st.divider()

# ── Input Form ─────────────────────────────────────────────────────────────────
with st.form("earthquake_form"):
    st.subheader("1. Rolling Seismic Activity Windows")
    w1, w2, w3, w4 = st.columns(4)

    with w1:
        with st.container(border=True):
            st.markdown("**Last 1 Day**")
            count_prev_1d = st.number_input("Event Count", min_value=0, value=p["c1"], step=1, key="c1")
            meanmag_prev_1d = st.number_input("Mean Magnitude", min_value=0.0, value=p["m1"], format="%.2f", key="m1")
            maxmag_prev_1d = st.number_input("Max Magnitude", min_value=0.0, value=p["x1"], format="%.2f", key="x1")
            log_energy_prev_1d = st.number_input("Log Energy", min_value=0.0, value=p["e1"], format="%.2f", key="e1")

    with w2:
        with st.container(border=True):
            st.markdown("**Last 7 Days**")
            count_prev_7d = st.number_input("Event Count", min_value=0, value=p["c7"], step=1, key="c7")
            meanmag_prev_7d = st.number_input("Mean Magnitude", min_value=0.0, value=p["m7"], format="%.2f", key="m7")
            maxmag_prev_7d = st.number_input("Max Magnitude", min_value=0.0, value=p["x7"], format="%.2f", key="x7")
            log_energy_prev_7d = st.number_input("Log Energy", min_value=0.0, value=p["e7"], format="%.2f", key="e7")

    with w3:
        with st.container(border=True):
            st.markdown("**Last 30 Days**")
            count_prev_30d = st.number_input("Event Count", min_value=0, value=p["c30"], step=1, key="c30")
            meanmag_prev_30d = st.number_input("Mean Magnitude", min_value=0.0, value=p["m30"], format="%.2f", key="m30")
            maxmag_prev_30d = st.number_input("Max Magnitude", min_value=0.0, value=p["x30"], format="%.2f", key="x30")
            log_energy_prev_30d = st.number_input("Log Energy", min_value=0.0, value=p["e30"], format="%.2f", key="e30")

    with w4:
        with st.container(border=True):
            st.markdown("**Last 90 Days**")
            count_prev_90d = st.number_input("Event Count", min_value=0, value=p["c90"], step=1, key="c90")
            meanmag_prev_90d = st.number_input("Mean Magnitude", min_value=0.0, value=p["m90"], format="%.2f", key="m90")
            maxmag_prev_90d = st.number_input("Max Magnitude", min_value=0.0, value=p["x90"], format="%.2f", key="x90")
            log_energy_prev_90d = st.number_input("Log Energy", min_value=0.0, value=p["e90"], format="%.2f", key="e90")

    st.subheader("2. Tectonic Context & Timing")
    with st.container(border=True):
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            days_since_last_event = st.number_input("Days Since Last Event", min_value=0.0, value=p["days"], format="%.2f", key="days")
            rate_change_7d_vs_30d = st.number_input("Rate Change (7d vs 30d)", value=p["rate"], format="%.3f", key="rate")
        with t2:
            dist_to_boundary_km = st.number_input("Distance to Boundary (km)", min_value=0.0, value=p["dist"], format="%.2f", key="dist")
            elevation_m = st.number_input("Elevation (m)", value=p["elev"], format="%.2f", key="elev")
        with t3:
            boundary_type = st.selectbox("Plate Boundary Type", boundary_options, index=0)
            crust_type = st.selectbox("Crust Type", crust_options, index=0)
        with t4:
            month = st.selectbox("Month", month_options, index=0)
            threshold = st.slider("Alert Threshold", 0.1, 0.9, 0.5, 0.05)

    submitted = st.form_submit_button("Predict Seismic Severity", type="primary", use_container_width=True)

# ── Prediction Output ──────────────────────────────────────────────────────────
if submitted:
    row = pd.DataFrame([{
        "count_prev_1d":         count_prev_1d,
        "meanmag_prev_1d":       meanmag_prev_1d,
        "maxmag_prev_1d":        maxmag_prev_1d,
        "log_energy_prev_1d":    log_energy_prev_1d,
        "count_prev_7d":         count_prev_7d,
        "meanmag_prev_7d":       meanmag_prev_7d,
        "maxmag_prev_7d":        maxmag_prev_7d,
        "log_energy_prev_7d":    log_energy_prev_7d,
        "count_prev_30d":        count_prev_30d,
        "meanmag_prev_30d":      meanmag_prev_30d,
        "maxmag_prev_30d":       maxmag_prev_30d,
        "log_energy_prev_30d":   log_energy_prev_30d,
        "count_prev_90d":        count_prev_90d,
        "meanmag_prev_90d":      meanmag_prev_90d,
        "maxmag_prev_90d":       maxmag_prev_90d,
        "log_energy_prev_90d":   log_energy_prev_90d,
        "days_since_last_event": days_since_last_event,
        "rate_change_7d_vs_30d": rate_change_7d_vs_30d,
        "dist_to_boundary_km":   dist_to_boundary_km,
        "boundary_type":         boundary_type,
        "elevation_m":           elevation_m,
        "crust_type":            crust_type,
        "month":                 month,
    }])

    try:
        X_transformed = preprocessor.transform(row)
        prob = float(model.predict(X_transformed, verbose=0)[0][0])
        prediction = int(prob >= threshold)

        st.divider()
        with st.container(border=True):
            r1, r2, r3 = st.columns([1.2, 1.2, 1.6])
            r1.metric("Severity Probability", f"{prob * 100:.2f}%")
            r2.metric("Classification", "SEVERE (Class 1)" if prediction == 1 else "MODERATE / LOW (Class 0)")
            with r3:
                st.write("**Risk Meter**")
                st.progress(min(max(prob, 0.0), 1.0))
                if prediction == 1:
                    st.error(f"Elevated risk above {threshold:.0%} threshold.")
                else:
                    st.success(f"Below {threshold:.0%} alert threshold.")

        with st.expander("Inspect Submitted Feature Vector"):
            st.dataframe(row, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Global Earthquake Severity Prediction System • Keras Sequential ANN • "
    "124,506 rows, 23 engineered features (`stage_4_earthquake_dataset.csv`)."
)
