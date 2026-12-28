import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Prediksi Dropout Mahasiswa", page_icon="🎓", layout="wide")

NOMINAL_COLS = ['Marital status', 'Application mode', 'Course',
                'Previous qualification', 'Nacionality',
                "Mother's qualification", "Father's qualification",
                "Mother's occupation", "Father's occupation"]


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("ann_binary_model.keras")
    scaler = joblib.load("scaler.pkl")
    raw_cols = joblib.load("raw_cols.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
    feature_info = joblib.load("feature_info.pkl")
    return model, scaler, raw_cols, feature_cols, feature_info


def predict_student(data, model, scaler, raw_cols, feature_cols):
    row = pd.DataFrame([data])[raw_cols]
    row = pd.get_dummies(row, columns=NOMINAL_COLS, dtype=float)
    row = row.reindex(columns=feature_cols, fill_value=0.0)
    x = scaler.transform(row)
    prob = float(model.predict(x, verbose=0)[0][0])
    return prob


model, scaler, raw_cols, feature_cols, feature_info = load_artifacts()

st.title("🎓 Prediksi Status Mahasiswa")
st.write(
    "Masukkan data mahasiswa di bawah ini. Model Artificial Neural Network "
    "akan memperkirakan apakah mahasiswa cenderung **Graduate** (lulus) "
    "atau **Dropout** (keluar)."
)

with st.form("form_mahasiswa"):
    values = {}
    cols = st.columns(3)
    for i, col_name in enumerate(raw_cols):
        info = feature_info[col_name]
        container = cols[i % 3]
        with container:
            if info["type"] == "cat":
                values[col_name] = st.selectbox(
                    col_name,
                    options=info["options"],
                    index=info["options"].index(info["default"]),
                    key=col_name,
                )
            elif info["is_float"]:
                values[col_name] = st.number_input(
                    col_name,
                    min_value=float(info["min"]),
                    max_value=float(info["max"]),
                    value=float(info["default"]),
                    key=col_name,
                )
            else:
                values[col_name] = st.number_input(
                    col_name,
                    min_value=int(info["min"]),
                    max_value=int(info["max"]),
                    value=int(info["default"]),
                    step=1,
                    key=col_name,
                )
    submitted = st.form_submit_button("Prediksi", type="primary")

if submitted:
    prob = predict_student(values, model, scaler, raw_cols, feature_cols)
    label = "Dropout" if prob >= 0.5 else "Graduate"

    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Peluang Dropout", f"{prob * 100:.1f}%")
    c2.metric("Prediksi", label)
    st.progress(prob, text=f"Peluang Dropout: {prob:.3f}")

    if label == "Dropout":
        st.warning("Mahasiswa ini diprediksi berisiko **Dropout**.")
    else:
        st.success("Mahasiswa ini diprediksi akan **Graduate**.")

    st.caption(
        "Hasil ini adalah estimasi probabilistik dari model dan bukan keputusan "
        "pasti. Gunakan sebagai bahan pertimbangan, bukan satu-satunya dasar."
    )
