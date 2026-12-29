from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Walmart Sales Predictor", page_icon="🛒", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "RFSales.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.pkl"


def _load_file(path: Path):
    """Load a joblib or pickle artifact with clear error reporting."""
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")

    joblib_err = None
    try:
        return joblib.load(path)
    except Exception as exc:
        joblib_err = exc

    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as pickle_err:
        raise RuntimeError(
            f"Failed to load {path.name} | "
            f"joblib: {type(joblib_err).__name__}: {joblib_err} | "
            f"pickle: {type(pickle_err).__name__}: {pickle_err}"
        ) from joblib_err


@st.cache_resource
def load_artifacts():
    model = _load_file(MODEL_PATH)
    scaler = _load_file(SCALER_PATH)
    feature_columns = _load_file(FEATURES_PATH)
    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_artifacts()
except RuntimeError as err:
    if "__cinit__" in str(err) and "Tree" in str(err):
        st.error(
            "**Model version mismatch detected.** `RFSales.pkl` was saved with an older "
            "version of `scikit-learn` than what is installed on Streamlit Cloud.\n\n"
            "Fix this by either:\n"
            "1. Pinning the exact `scikit-learn` version used during training in `requirements.txt`, or\n"
            "2. Retraining and re-saving `RFSales.pkl` with the current `scikit-learn` version."
        )
    else:
        st.error(f"Could not load model files: {err}")
    st.stop()
except Exception as err:
    st.error(f"Could not load model files: {err}")
    st.stop()

st.title("Walmart Weekly Sales Predictor")
st.write("Enter feature values below to predict weekly sales.")

# Build inputs dynamically from your saved feature_columns
input_values = {}
cols = st.columns(2)
for idx, col_name in enumerate(feature_columns):
    with cols[idx % 2]:
        input_values[col_name] = st.number_input(
            label=str(col_name),
            value=0.0,
            format="%.4f",
        )

if st.button("Predict Sales", type="primary"):
    input_df = pd.DataFrame([input_values], columns=feature_columns)
    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        st.success(f"Predicted Weekly Sales: **${prediction:,.2f}**")
    except Exception as err:
        st.error(f"Prediction failed: {err}")
