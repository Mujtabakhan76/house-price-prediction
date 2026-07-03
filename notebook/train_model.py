"""
train_model.py
---------------
Week 1 Project: House Price Prediction System
Author: Ghulam Mujtaba Khan

Pipeline:
1. Load raw data
2. Clean data (missing values, duplicates, outliers)
3. Feature engineering
4. Train/test split
5. Train Linear Regression + Random Forest Regressor
6. Evaluate & compare models
7. Save the best model + preprocessing objects for the Streamlit app
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.width", 120)

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
df = pd.read_csv("../data/house_data_raw.csv")
print(f"Raw data shape: {df.shape}")

# ------------------------------------------------------------------
# 2. DATA CLEANING
# ------------------------------------------------------------------
# Remove exact duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# Handle missing values -> fill numeric columns with median (robust to outliers)
numeric_cols = ["area_sqft", "bathrooms", "garage"]
for col in numeric_cols:
    missing = df[col].isna().sum()
    if missing > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"Filled {missing} missing values in '{col}' with median = {median_val}")

# Handle outliers in area_sqft using IQR method
Q1 = df["area_sqft"].quantile(0.25)
Q3 = df["area_sqft"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outliers = df[(df["area_sqft"] < lower) | (df["area_sqft"] > upper)]
print(f"Capping {len(outliers)} outliers in 'area_sqft' to [{lower:.0f}, {upper:.0f}]")
df["area_sqft"] = df["area_sqft"].clip(lower, upper)

print(f"Cleaned data shape: {df.shape}\n")

# ------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ------------------------------------------------------------------
# Price per sqft is not usable as an input (it uses target), skip that.
# Create meaningful engineered features instead:
df["rooms_total"] = df["bedrooms"] + df["bathrooms"]
df["is_new"] = (df["age_years"] <= 5).astype(int)
df["area_per_room"] = df["area_sqft"] / df["rooms_total"].replace(0, 1)

numeric_features = ["area_sqft", "bedrooms", "bathrooms", "stories",
                     "age_years", "garage", "rooms_total", "is_new", "area_per_room"]
categorical_features = ["location", "main_road", "furnished_status"]

X = df[numeric_features + categorical_features]
y = df["price"]

# ------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}\n")

# ------------------------------------------------------------------
# 5. PREPROCESSING PIPELINE
# ------------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# ------------------------------------------------------------------
# 6. TRAIN MODELS
# ------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
    )
}

results = {}
trained_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    trained_pipelines[name] = pipe

    print(f"--- {name} ---")
    print(f"  MAE  : {mae:,.0f}")
    print(f"  RMSE : {rmse:,.0f}")
    print(f"  R2   : {r2:.4f}\n")

# ------------------------------------------------------------------
# 7. SELECT BEST MODEL (highest R2) AND SAVE
# ------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["R2"])
best_pipeline = trained_pipelines[best_name]
print(f"Best model: {best_name} (R2 = {results[best_name]['R2']:.4f})")

joblib.dump(best_pipeline, "../models/best_model.pkl")
joblib.dump(results, "../models/results.pkl")

# Save cleaned dataset too (useful for the app / reporting)
df.to_csv("../data/house_data_cleaned.csv", index=False)

print("\nSaved: models/best_model.pkl, models/results.pkl, data/house_data_cleaned.csv")
