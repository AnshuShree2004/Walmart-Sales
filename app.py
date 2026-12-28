import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import date

# ----------------------------- Page Setup -----------------------------
st.set_page_config(page_title="Walmart Sales Predictor", page_icon="🛒", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "RFSales.pkl"
SCALER_PATH = BASE_DIR / "sales_scaler.pkl"
COLUMNS_PATH = BASE_DIR / "Sales_columns.pkl"

# ----------------------------- Load Artifacts -----------------------------
@st.cache_resource
def load_artifacts():
    for path in (MODEL_PATH, SCALER_PATH, COLUMNS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    columns = list(joblib.load(COLUMNS_PATH))
    return model, scaler, columns


try:
    model, scaler, feature_columns = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model files: {exc}")
    st.stop()

# Validate feature consistency
model_n_features = getattr(model, "n_features_in_", None)
scaler_n_features = getattr(scaler, "n_features_in_", None)
scaler_feature_names = getattr(scaler, "feature_names_in_", None)

if model_n_features is not None and model_n_features != len(feature_columns):
    st.error(f"Model expects {model_n_features} features, but Sales_columns.pkl has {len(feature_columns)}.")
    st.stop()

if scaler_n_features is not None and scaler_n_features != len(feature_columns):
    st.error(f"Scaler expects {scaler_n_features} features, but Sales_columns.pkl has {len(feature_columns)}.")
    st.stop()

if scaler_feature_names is not None and list(scaler_feature_names) != feature_columns:
    st.error("Scaler feature names/order do not match Sales_columns.pkl.")
    st.stop()

# ----------------------------- Helper Functions -----------------------------
def build_features(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment):
    feature_set = set(feature_columns)
    row = {col: 0.0 for col in feature_columns}

    values = {
        "Holiday_Flag": int(holiday),
        "Temperature": float(temperature),
        "Fuel_Price": float(fuel_price),
        "CPI": float(cpi),
        "Unemployment": float(unemployment),
        "day": selected_date.day,
        "month": selected_date.month,
        "year": selected_date.year,
    }

    missing_base = [col for col in values if col not in feature_set]
    if missing_base:
        raise ValueError(f"Missing base columns in Sales_columns.pkl: {missing_base}")

    store_col = f"Store_{store}"
    if store_col not in feature_set:
        raise ValueError(f"Store column '{store_col}' not found in Sales_columns.pkl.")

    row.update(values)
    row[store_col] = 1.0

    return pd.DataFrame([[row[col] for col in feature_columns]], columns=feature_columns)


def predict_sales(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment):
    features = build_features(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment)
    scaled = scaler.transform(features)
    return float(model.predict(scaled)[0])


# ----------------------------- Simple UI -----------------------------
st.title("🛒 Walmart Weekly Sales Predictor")
st.write("Enter store and weekly details to estimate sales using your trained Random Forest model.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        store = st.selectbox("Store Number", list(range(1, 46)), index=0)
        selected_date = st.date_input(
            "Week Date",
            value=date(2012, 10, 26),
            min_value=date(2010, 1, 1),
            max_value=date(2035, 12, 31),
        )
        holiday = st.checkbox("Holiday Week", value=False)
        temperature = st.number_input("Temperature (°F)", min_value=-30.0, max_value=120.0, value=60.0, step=1.0)

    with col2:
        fuel_price = st.number_input("Fuel Price ($)", min_value=0.0, max_value=10.0, value=3.50, step=0.05, format="%.2f")
        cpi = st.number_input("CPI", min_value=0.0, max_value=500.0, value=220.0, step=0.1)
        unemployment = st.number_input("Unemployment (%)", min_value=0.0, max_value=50.0, value=7.0, step=0.1)

    submitted = st.form_submit_button("Predict Weekly Sales", type="primary", use_container_width=True)

if submitted:
    try:
        prediction = predict_sales(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment)

        if selected_date.year < 2010 or selected_date.year > 2012:
            st.warning(
                f"Year {selected_date.year} may be outside the model's training range (2010–2012)."
            )

        st.success(f"Estimated Weekly Sales: **${prediction:,.2f}**")
        st.caption(f"Store #{store} | Date: {selected_date.strftime('%d %b %Y')} | Holiday: {'Yes' if holiday else 'No'}")

        csv_data = pd.DataFrame(
            [
                {
                    "Store": store,
                    "Week_Date": selected_date,
                    "Holiday_Flag": int(holiday),
                    "Temperature": temperature,
                    "Fuel_Price": fuel_price,
                    "CPI": cpi,
                    "Unemployment": unemployment,
                    "Predicted_Weekly_Sales": prediction,
                }
            ]
        ).to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction (CSV)",
            data=csv_data,
            file_name="walmart_sales_prediction.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("Model Details"):
    num_trees = len(getattr(model, "estimators_", []))
    st.write(f"**Model Path:** `{MODEL_PATH}`")
    st.write(f"**Algorithm:** Random Forest Regressor ({num_trees} trees)" if num_trees else "**Algorithm:** Random Forest Regressor")
    st.write(f"**Expected Features:** {len(feature_columns)}")
