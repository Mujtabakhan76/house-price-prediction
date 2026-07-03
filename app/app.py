"""
app.py
------
Week 1 Project: House Price Prediction System
A polished Streamlit app that loads the trained model and lets the
user predict a house price from input features.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "results.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_results():
    return joblib.load(RESULTS_PATH)

model = load_model()
results = load_results()

# ---------------- HEADER ----------------
st.title("🏠 House Price Prediction System")
st.markdown(
    "Predict house prices using **Machine Learning** (Linear Regression & "
    "Random Forest Regressor), trained on cleaned & feature-engineered housing data."
)

with st.expander("📊 Model Performance (on test data)"):
    perf_df = pd.DataFrame(results).T.rename(
        columns={"MAE": "MAE (Rs.)", "RMSE": "RMSE (Rs.)", "R2": "R² Score"}
    )
    st.dataframe(perf_df.style.format({"MAE (Rs.)": "{:,.0f}", "RMSE (Rs.)": "{:,.0f}", "R² Score": "{:.3f}"}))

st.divider()

# ---------------- INPUT FORM ----------------
st.subheader("Enter House Details")

col1, col2 = st.columns(2)

with col1:
    area_sqft = st.number_input("Area (sqft)", min_value=300, max_value=8000, value=1800, step=50)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
    stories = st.selectbox("Stories", [1, 2, 3], index=0)

with col2:
    age_years = st.slider("House Age (years)", 0, 50, 5)
    garage = st.selectbox("Garage Spaces", [0, 1, 2, 3], index=1)
    location = st.selectbox("Location", ["Downtown", "Suburb", "Rural", "Commercial Zone", "Uptown"])
    main_road = st.selectbox("Facing Main Road?", ["yes", "no"])

furnished_status = st.radio(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"],
    horizontal=True
)

st.divider()

# ---------------- PREDICTION ----------------
if st.button("🔮 Predict Price", use_container_width=True, type="primary"):
    rooms_total = bedrooms + bathrooms
    is_new = 1 if age_years <= 5 else 0
    area_per_room = area_sqft / rooms_total if rooms_total else area_sqft

    input_df = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "age_years": age_years,
        "garage": garage,
        "rooms_total": rooms_total,
        "is_new": is_new,
        "area_per_room": area_per_room,
        "location": location,
        "main_road": main_road,
        "furnished_status": furnished_status
    }])

    prediction = model.predict(input_df)[0]

    st.success(f"### Estimated Price: Rs. {prediction:,.0f}")
    st.caption(
        "This is a model estimate based on synthetic training data — "
        "for demonstration purposes as part of a Week 1 AI/ML learning project."
    )

st.divider()
st.caption("Built by Ghulam Mujtaba Khan • Week 1 AI/ML Project • scikit-learn + Streamlit")
