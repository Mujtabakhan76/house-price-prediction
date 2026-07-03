# 🏠 House Price Prediction System — Week 1 AI/ML Project

**Author:** Ghulam Mujtaba Khan
**Objective:** Predict house prices using regression techniques.

## Project Structure

```
house_price_project/
├── data/
│   ├── generate_dataset.py     # Creates the synthetic raw dataset
│   ├── house_data_raw.csv      # Raw data (with missing values, outliers, duplicates)
│   └── house_data_cleaned.csv  # Cleaned data after preprocessing
├── notebook/
│   └── train_model.py          # Full training pipeline (cleaning → training → evaluation)
├── models/
│   ├── best_model.pkl          # Saved best-performing model (full sklearn Pipeline)
│   └── results.pkl             # Evaluation metrics for all trained models
├── app/
│   └── app.py                  # Streamlit web app for live predictions
└── requirements.txt
```

## Concepts Covered

- **Data Cleaning** — handling missing values (median imputation), removing
  duplicate rows, capping outliers using the IQR method.
- **Feature Engineering** — created `rooms_total`, `is_new`, and
  `area_per_room` as new predictive features.
- **Regression Models** — Linear Regression and Random Forest Regressor,
  trained inside a single `sklearn.Pipeline` (preprocessing + model together)
  so the exact same steps apply at prediction time.
- **Model Evaluation** — compared models using MAE, RMSE, and R² on a held-out
  test set (80/20 split).
- **Deployment** — an interactive Streamlit app that loads the saved model
  and predicts price from user input in real time.

## How to Run

1. **Regenerate the dataset (optional — already included):**
   ```bash
   cd data
   python3 generate_dataset.py
   ```

2. **Train the model:**
   ```bash
   cd notebook
   python3 train_model.py
   ```
   This prints cleaning steps, evaluation metrics for both models, and saves
   the best one to `models/best_model.pkl`.

3. **Run the Streamlit app:**
   ```bash
   cd app
   streamlit run app.py
   ```

## Results (Test Set)

| Model              | MAE     | RMSE    | R²    |
|--------------------|---------|---------|-------|
| Linear Regression  | ~17,241 | ~24,974 | 0.888 |
| Random Forest      | ~23,060 | ~31,887 | 0.817 |

Linear Regression performed best here because the underlying price relationship
was mostly linear in the (synthetic) data — a good reminder that a simpler
model can beat a more complex one when the data doesn't need extra complexity.

## Notes

- The dataset is **synthetic** (generated programmatically) so the project is
  fully reproducible without needing an external Kaggle dataset. It's built
  to intentionally include real-world messiness (missing values, duplicates,
  outliers) so the cleaning step is meaningful.
- To use a real dataset instead (e.g. a Kaggle housing dataset), just replace
  `data/house_data_raw.csv` with your own file — keep the same column names,
  or update `train_model.py` accordingly.
