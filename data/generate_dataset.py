"""
generate_dataset.py
--------------------
Generates a realistic synthetic housing dataset for the House Price
Prediction project. Mimics real-world housing data (with some noise,
missing values, and outliers) so that data cleaning is meaningful.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 1200

# ---- Core features ----
area_sqft = np.random.normal(1800, 650, N).clip(400, 6000)
bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], N, p=[0.05, 0.20, 0.35, 0.25, 0.10, 0.05])
bathrooms = np.random.choice([1, 2, 3, 4], N, p=[0.25, 0.40, 0.25, 0.10])
stories = np.random.choice([1, 2, 3], N, p=[0.45, 0.40, 0.15])
age_years = np.random.randint(0, 45, N)
garage = np.random.choice([0, 1, 2, 3], N, p=[0.20, 0.35, 0.35, 0.10])

locations = ["Downtown", "Suburb", "Rural", "Commercial Zone", "Uptown"]
location_weights = [0.25, 0.35, 0.15, 0.10, 0.15]
location = np.random.choice(locations, N, p=location_weights)

location_premium = {
    "Downtown": 45000, "Uptown": 30000, "Suburb": 10000,
    "Commercial Zone": 5000, "Rural": -15000
}

main_road = np.random.choice(["yes", "no"], N, p=[0.7, 0.3])
furnished = np.random.choice(["furnished", "semi-furnished", "unfurnished"], N, p=[0.25, 0.35, 0.40])

# ---- Price formula (with realistic relationships + noise) ----
base_price = (
    area_sqft * 95
    + bedrooms * 12000
    + bathrooms * 9000
    + stories * 7000
    + garage * 6000
    - age_years * 1200
    + np.array([location_premium[l] for l in location])
    + np.where(main_road == "yes", 15000, 0)
    + np.where(furnished == "furnished", 10000,
               np.where(furnished == "semi-furnished", 4000, 0))
)

noise = np.random.normal(0, 18000, N)
price = (base_price + noise).clip(25000, None).round(-2)

df = pd.DataFrame({
    "area_sqft": area_sqft.round(0),
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "age_years": age_years,
    "garage": garage,
    "location": location,
    "main_road": main_road,
    "furnished_status": furnished,
    "price": price
})

# ---- Inject realistic messiness for the cleaning step ----
# 1. Missing values
for col in ["area_sqft", "bathrooms", "garage"]:
    missing_idx = df.sample(frac=0.03, random_state=1).index
    df.loc[missing_idx, col] = np.nan

# 2. A few outliers
outlier_idx = df.sample(n=6, random_state=2).index
df.loc[outlier_idx, "area_sqft"] = df.loc[outlier_idx, "area_sqft"] * 4

# 3. Duplicate rows
df = pd.concat([df, df.sample(n=10, random_state=3)], ignore_index=True)

df.to_csv("/home/claude/house_price_project/data/house_data_raw.csv", index=False)
print("Dataset generated:", df.shape)
print(df.head())
