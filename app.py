"""Streamlit interface for the House Price Prediction System."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction System")
st.write("Enter property details to estimate a house price using a trained Linear Regression model.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["features"]

loaded = load_model()
if loaded is None:
    st.error("Trained model not found. Run `python train_model.py` first.")
    st.stop()

model, features = loaded
st.subheader("Property details")
col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (sq. ft.)", min_value=300, max_value=6000, value=1200, step=50)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
with col2:
    age = st.number_input("Property age (years)", min_value=0, max_value=100, value=5)
    distance = st.number_input("Distance to city centre (km)", min_value=0.0, max_value=100.0, value=8.0, step=0.5)
    parking = st.selectbox("Parking spaces", [0, 1, 2], index=1)

if st.button("Predict house price", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        "Area_sqft": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age_years": age,
        "Distance_to_city_km": distance,
        "Parking": parking
    }])[features]
    prediction = float(model.predict(input_data)[0])
    st.success(f"Estimated house price: ₹{prediction:,.0f}")
    st.caption("This is an estimate from an illustrative training dataset, not a real property valuation.")
