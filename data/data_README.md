# Data

The dataset used in this project is the **Stroke Prediction Dataset** from Kaggle, originally compiled by fedesoriano.

## How to get it

1. Go to: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
2. Click **Download** (requires a free Kaggle account)
3. Extract and place `healthcare-dataset-stroke-data.csv` in this `data/` folder

## Dataset Summary

| Field | Value |
|---|---|
| File | `healthcare-dataset-stroke-data.csv` |
| Rows | 5,110 |
| Columns | 12 (`id` + 10 features + `stroke` target) |
| Source | Kaggle (public domain) |

## Column Reference

| Column | Type | Description |
|---|---|---|
| `id` | int | Unique patient identifier (dropped before modelling) |
| `gender` | categorical | Male / Female / Other |
| `age` | float | Patient age in years |
| `hypertension` | binary | 1 = has hypertension |
| `heart_disease` | binary | 1 = has heart disease |
| `ever_married` | categorical | Yes / No |
| `work_type` | categorical | Children / Govt_job / Never_worked / Private / Self-employed |
| `Residence_type` | categorical | Rural / Urban |
| `avg_glucose_level` | float | Average blood glucose level |
| `bmi` | float | Body Mass Index (201 missing values — see notebook §3.1) |
| `smoking_status` | categorical | formerly smoked / never smoked / smokes / Unknown |
| `stroke` | binary | **Target** — 1 = had stroke, 0 = no stroke |
