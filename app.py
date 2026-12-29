import pickle
import traceback
from pathlib import Path
import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "RFSales.pkl"
SCALER_PATH = BASE_DIR / "sales_scaler.pkl"
COLUMNS_PATH = BASE_DIR / "Sales_columns.pkl"


def _load_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    # Catch Git LFS pointer files
    if path.stat().st_size < 200:
        header = path.read_text(errors="ignore")
        if header.startswith("version https://git-lfs.github.com"):
            raise ValueError(f"{path.name} is a Git LFS pointer file, not the actual model.")

    # Try joblib first, then standard pickle
    try:
        return joblib.load(path)
    except Exception as joblib_err:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as pickle_err:
            raise RuntimeError(
                f"Failed to load {path.name} | "
                f"joblib: {type(joblib_err).__name__}: {joblib_err} | "
                f"pickle: {type(pickle_err).__name__}: {pickle_err}"
            ) from pickle_err


@st.cache_resource
def load_artifacts():
    model = _load_file(MODEL_PATH)
    scaler = _load_file(SCALER_PATH)
    columns = list(_load_file(COLUMNS_PATH))
    return model, scaler, columns


try:
    model, scaler, feature_columns = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model files: {type(exc).__name__}: {exc}")
    with st.expander("Full traceback"):
        st.code(traceback.format_exc())
    st.stop()
