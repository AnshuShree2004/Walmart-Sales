import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import date

# ----------------------------- Page setup -----------------------------
st.set_page_config(
    page_title="Walmart Sales Studio",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "RFSales.pkl"
SCALER_PATH = BASE_DIR / "sales_scaler.pkl"
COLUMNS_PATH = BASE_DIR / "Sales_columns.pkl"

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1440px; }
    [data-testid="stSidebar"] { background: #10251c; }
    [data-testid="stSidebar"] * { color: #f4f8f5 !important; }
    .hero {
        background: linear-gradient(120deg,#10251c 0%,#174b35 62%,#27764e 100%);
        padding: 30px 34px; border-radius: 22px; color: white; margin-bottom: 22px;
        box-shadow: 0 12px 30px rgba(16,37,28,.12);
    }
    .hero h1 { font-family: Manrope,sans-serif; font-size: 2.1rem; margin: 0 0 7px 0; color:white; }
    .hero p { margin:0; color:#d6e9dc; font-size:1rem; }
    .eyebrow { color:#b8e4c8; text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:800; }
    .section-title { font-family:Manrope,sans-serif; font-size:1.18rem; font-weight:800; color:#183629; margin: 8px 0 3px; }
    .section-sub { color:#718078; font-size:.88rem; margin-bottom:14px; }
    .metric-card {
        background:white; border:1px solid #e7eee9; border-radius:16px; padding:18px 20px;
        box-shadow:0 4px 16px rgba(21,55,38,.035); min-height:116px;
    }
    .metric-label { color:#718078; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }
    .metric-value { color:#183629; font-family:Manrope,sans-serif; font-size:1.65rem; font-weight:800; margin-top:7px; }
    .metric-note { color:#8a9690; font-size:.76rem; margin-top:3px; }
    .result-panel {
        background:linear-gradient(135deg,#e8f5ec,#f7fbf8); border:1px solid #d5eadb;
        border-radius:18px; padding:24px; margin:12px 0 18px;
    }
    .result-label { color:#48745a; font-size:.8rem; font-weight:800; letter-spacing:1px; text-transform:uppercase; }
    .result-value { color:#123d28; font-family:Manrope,sans-serif; font-size:2.35rem; font-weight:800; margin:5px 0; }
    .tip {
        background:#fff8e7; border:1px solid #f3e3b8; padding:13px 16px;
        border-radius:12px; color:#6b5521; font-size:.86rem;
    }
    div.stButton > button[kind="primary"] {
        background:#167044; border:0; border-radius:11px; padding:.65rem 1.2rem;
        font-weight:800; color:white; width:100%;
    }
    div.stButton > button[kind="primary"]:hover { background:#105a36; border:0; color:white; }
    div[data-testid="stForm"] { background:white; border:1px solid #e7eee9; border-radius:16px; padding:20px; }
    div[data-testid="stMetric"] { background:white; padding:15px; border:1px solid #e7eee9; border-radius:14px; }
    hr { border-color:#e6ece8; }
    .small-muted { color:#819087; font-size:.8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Load artifacts -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    columns = list(joblib.load(COLUMNS_PATH))
    return model, scaler, columns


try:
    model, scaler, feature_columns = load_artifacts()
except Exception as exc:
    st.error(
        "The model files could not be loaded. Keep RFSales.pkl, sales_scaler.pkl "
        "and Sales_columns.pkl in the same folder as app.py."
    )
    st.exception(exc)
    st.stop()

model_n_features = getattr(model, "n_features_in_", None)
scaler_n_features = getattr(scaler, "n_features_in_", None)

if model_n_features is not None and model_n_features != len(feature_columns):
    st.error(
        f"Model expects {model_n_features} features, but Sales_columns.pkl has "
        f"{len(feature_columns)}. Check that all three pickle files came from the same training run."
    )
    st.stop()

if scaler_n_features is not None and scaler_n_features != len(feature_columns):
    st.error(
        f"Scaler expects {scaler_n_features} features, but Sales_columns.pkl has "
        f"{len(feature_columns)}. Check that all three pickle files came from the same training run."
    )
    st.stop()

scaler_feature_names = getattr(scaler, "feature_names_in_", None)
if scaler_feature_names is not None and list(scaler_feature_names) != feature_columns:
    st.error(
        "Scaler feature names/order do not match Sales_columns.pkl. "
        "Re-save the scaler and column list from the same training run."
    )
    st.stop()

# ----------------------------- Helpers -----------------------------
def money(value: float) -> str:
    return f"${value:,.2f}"


def build_features(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment):
    feature_set = set(feature_columns)
    row = {column: 0.0 for column in feature_columns}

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
        raise ValueError(f"Missing expected base columns in Sales_columns.pkl: {missing_base}")

    store_col = f"Store_{store}"
    if store_col not in feature_set:
        raise ValueError(
            f"Store column '{store_col}' not found in Sales_columns.pkl. "
            "Verify your one-hot encoding naming (e.g., Store_1..Store_45)."
        )

    row.update(values)
    row[store_col] = 1.0

    # Preserve the exact training feature order.
    return pd.DataFrame([[row[col] for col in feature_columns]], columns=feature_columns)


def predict_sales(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment):
    features = build_features(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment)
    scaled = scaler.transform(features)
    return float(model.predict(scaled)[0])


# ----------------------------- Sidebar -----------------------------
num_trees = len(getattr(model, "estimators_", []))

with st.sidebar:
    st.markdown("## 🛒 Walmart")
    st.markdown("### Sales Studio")
    st.caption("Machine learning • Weekly sales")
    st.divider()
    page = st.radio("WORKSPACE", ["Sales Predictor", "Model Insights", "About"], label_visibility="visible")
    st.divider()
    st.markdown("**Model loaded**")
    st.success("Random Forest Regressor")
    st.caption(f"{num_trees:,} decision trees" if num_trees else "Ensemble model")
    st.markdown("---")
    st.caption("Built with Python + Streamlit")

# ----------------------------- Header -----------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Walmart • Retail intelligence</div>
        <h1>Sales Studio</h1>
        <p>Explore weekly sales predictions with a clean, simple machine-learning workspace.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Sales Predictor":
    st.markdown('<div class="section-title">Forecast a store’s weekly sales</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Choose a store and enter the conditions for the week. '
        'Your trained Random Forest model will estimate weekly sales.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.12, 0.88], gap="large")

    with left:
        with st.form("sales_prediction_form"):
            st.markdown("#### 01 · Store & calendar")
            c1, c2 = st.columns(2)
            with c1:
                store = st.selectbox("Store number", list(range(1, 46)), index=0)
            with c2:
                selected_date = st.date_input(
                    "Week date",
                    value=date(2012, 10, 26),
                    min_value=date(2010, 1, 1),
                    max_value=date(2035, 12, 31),
                )
            holiday = st.toggle(
                "Holiday week",
                value=False,
                help="Turn on if the selected week is marked as a holiday week.",
            )

            st.divider()
            st.markdown("#### 02 · Economic & weather conditions")
            c3, c4 = st.columns(2)
            with c3:
                temperature = st.number_input("Temperature (°F)", min_value=-30.0, max_value=120.0, value=60.0, step=1.0)
                fuel_price = st.number_input("Fuel price ($)", min_value=0.0, max_value=10.0, value=3.5, step=0.05, format="%.2f")
            with c4:
                cpi = st.number_input("CPI", min_value=0.0, max_value=500.0, value=220.0, step=0.1)
                unemployment = st.number_input("Unemployment (%)", min_value=0.0, max_value=50.0, value=7.0, step=0.1)

            submitted = st.form_submit_button("✨ Predict weekly sales", type="primary", use_container_width=True)

    with right:
        st.markdown("#### Prediction")

        if submitted:
            try:
                prediction = predict_sales(store, selected_date, holiday, temperature, fuel_price, cpi, unemployment)
                st.session_state["last_prediction"] = {
                    "value": prediction,
                    "store": store,
                    "date": selected_date,
                    "holiday": holiday,
                    "temperature": temperature,
                    "fuel": fuel_price,
                    "cpi": cpi,
                    "unemployment": unemployment,
                }
            except Exception as exc:
                st.error("Prediction failed. Please check the input values and model files.")
                st.exception(exc)

        result = st.session_state.get("last_prediction")
        required_keys = {"value", "store", "date", "holiday", "temperature", "fuel", "cpi", "unemployment"}

        if isinstance(result, dict) and required_keys.issubset(result.keys()):
            if result["date"].year < 2010 or result["date"].year > 2012:
                st.warning(
                    f"Year {result['date'].year} may be outside the model's training range (typically 2010–2012). "
                    "Tree-based models cannot extrapolate trends beyond training years."
                )

            st.markdown(
                f"""
                <div class="result-panel">
                    <div class="result-label">Estimated weekly sales</div>
                    <div class="result-value">{money(result['value'])}</div>
                    <div style="color:#52745e;font-size:.86rem;">
                        Store {result['store']} · Week of {result['date'].strftime('%d %b %Y')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            m1.metric("Store", f"#{result['store']}")
            m2.metric("Holiday week", "Yes" if result["holiday"] else "No")

            st.markdown("**Conditions used**")
            st.write(f"Temperature: {result['temperature']:.1f} °F")
            st.write(f"Fuel price: ${result['fuel']:.2f}")
            st.write(f"CPI: {result['cpi']:.1f}")
            st.write(f"Unemployment: {result['unemployment']:.1f}%")

            st.download_button(
                "Download prediction as CSV",
                data=pd.DataFrame(
                    [
                        {
                            "Store": result["store"],
                            "Week_Date": result["date"],
                            "Holiday_Flag": int(result["holiday"]),
                            "Temperature": result["temperature"],
                            "Fuel_Price": result["fuel"],
                            "CPI": result["cpi"],
                            "Unemployment": result["unemployment"],
                            "Predicted_Weekly_Sales": result["value"],
                        }
                    ]
                ).to_csv(index=False).encode("utf-8"),
                file_name="walmart_sales_prediction.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.markdown(
                """
                <div class="result-panel">
                    <div class="result-label">Your forecast will appear here</div>
                    <div class="result-value">— — —</div>
                    <div style="color:#52745e;font-size:.86rem;">
                        Complete the form and run your first prediction.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="tip">💡 <b>Tip:</b> Use values that are consistent with the period and location '
            'represented in your training data. Predictions outside the training range may be less reliable.</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### How this prediction works")
    steps = st.columns(3)
    steps[0].info("**1 · Input**\n\nEnter store, date, holiday, weather and economic details.")
    steps[1].info("**2 · Transform**\n\nThe saved StandardScaler applies the same feature scaling used during training.")
    steps[2].info("**3 · Predict**\n\nThe Random Forest model estimates weekly sales.")

elif page == "Model Insights":
    st.markdown('<div class="section-title">Inside the model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">A quick look at the saved model and the features it expects.</div>',
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)
    a.metric("Algorithm", "Random Forest")
    b.metric("Trees", f"{num_trees:,}" if num_trees else "N/A")
    c.metric("Input features", f"{len(feature_columns)}")

    st.markdown("#### Most influential features")
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame(
            {"Feature": feature_columns, "Importance": model.feature_importances_}
        )
        importance = importance.sort_values("Importance", ascending=False).head(15)
        st.bar_chart(importance.set_index("Feature"), horizontal=True)
        st.caption(
            "Feature importance shows how the fitted forest used features to reduce prediction error. "
            "It does not establish cause and effect."
        )

    st.markdown("#### Expected input columns")
    st.dataframe(pd.DataFrame({"Feature": feature_columns}), use_container_width=True, hide_index=True)
    st.caption(
        f"The app creates all {len(feature_columns)} columns in the saved training order, "
        "including one-hot encoded store fields."
    )

else:
    st.markdown('<div class="section-title">About this project</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        This dashboard wraps a trained **Random Forest Regressor** in a Streamlit interface.

        **Model pipeline**
        - User enters store, date, holiday flag, temperature, fuel price, CPI and unemployment.
        - The app creates the {len(feature_columns)} model features in the saved training order.
        - The saved StandardScaler transforms the feature row.
        - The Random Forest model returns the weekly sales estimate.

        **Files required**
        - `RFSales.pkl` — trained Random Forest model
        - `sales_scaler.pkl` — fitted StandardScaler
        - `Sales_columns.pkl` — exact feature order used during training

        **Important:** This app assumes the model was trained to predict weekly sales and that the
        scaler and feature list belong to the same training pipeline. Validate predictions against
        held-out data before using the forecast for business decisions.
        """
    )
    st.warning(
        "The pickle files were created with scikit-learn 1.6.1. This project pins that version in "
        "requirements.txt to reduce model-loading compatibility issues."
    )
