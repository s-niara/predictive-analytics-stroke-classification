# 🧠 Stroke Risk Prediction — End-to-End ML Classification Project

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Predicting stroke risk from 11 clinical features using five classification algorithms, with a focus on handling severe class imbalance in a healthcare setting.

---

## 📌 Project Overview

Stroke is the **2nd leading cause of death globally**, responsible for ~11% of all deaths (WHO). Early identification of at-risk patients enables preventive intervention and reduces mortality.

This project builds and compares **5 supervised ML classifiers** on the [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (5,110 patient records). The primary challenge is **severe class imbalance**: only 4.9% of records represent stroke events (19.5:1 ratio), which renders standard accuracy meaningless and requires specialised handling.

---

## 🗂️ Repository Structure

```
predictive-analytics-stroke-classification/
│
├── notebook/
│   └── Stroke_Prediction_Notebook_v6_Final_Submission.ipynb   # Main analysis notebook (123 cells)
│
├── report/
│   └── Stroke_Prediction_Report_v2.pdf                        # Written report (~2,500 words)
│
├── images/                                                     # Pre-exported chart outputs
│   ├── 01_class_imbalance.png
│   ├── 02_stroke_rate_by_age.png
│   ├── 03_model_comparison.png
│   ├── 04_confusion_matrices.png
│   ├── 05_roc_curves.png
│   └── 06_feature_importance.png
│
├── data/
│   └── README.md                                              # Dataset instructions
│
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note on dataset:** The dataset is publicly available on Kaggle. Due to Kaggle's terms of service it is not redistributed here. Download it at: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset and place `healthcare-dataset-stroke-data.csv` in the `data/` folder.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) |
| Records | 5,110 patients |
| Features | 11 clinical & demographic |
| Target | `stroke` (binary: 0 = no stroke, 1 = stroke) |
| Class imbalance | 95.1% negative / 4.9% positive (19.5:1) |

**Features:** `age`, `gender`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`

---

## 🔬 Methodology

The project follows the **7-step Predictive Analytics Lifecycle**:

### 1. Data Cleaning
- Identified and handled 201 missing BMI values (3.9%)
- Discovered BMI missingness is **not random (MNAR)**: stroke rate was 19.9% when BMI was missing vs 4.3% when present — even after controlling for age
- Applied median imputation inside pipeline to prevent data leakage
- Removed 1 record with gender = "Other" (insufficient representation)

### 2. Exploratory Data Analysis

The target variable is severely imbalanced — a model predicting "no stroke" for every patient scores 95% accuracy while detecting zero actual cases.

![Class Imbalance](https://raw.githubusercontent.com/s-niara/predictive-analytics-stroke-classification/main/images/01_class_imbalance.png)

Age emerged as the dominant predictor, with stroke rate rising non-linearly from 0.2% below age 30 to 20.7% at ages 75–82.

![Stroke Rate by Age](https://raw.githubusercontent.com/s-niara/predictive-analytics-stroke-classification/main/images/02_stroke_rate_by_age.png)

Other key findings:
- **Heart disease** carries 4.1× baseline stroke risk (17.0% vs 4.2%)
- **Hypertension** carries 3.3× baseline risk (13.3% vs 4.0%)
- **Elevated glucose** (>200) triples stroke risk (12.9%)
- 30.2% of smoking status values are "Unknown" — retained as a separate category

### 3. Feature Engineering & Preprocessing
- Stratified 80/20 train/test split preserving 4.9% stroke rate
- `ColumnTransformer` pipeline: median imputation + `StandardScaler` for numeric; `OneHotEncoder` (drop first) for categorical
- No data leakage — all transformations fit only on training data

### 4. Imbalance Handling Strategy
Two approaches compared for each model:
- **Baseline**: no imbalance handling
- **Balanced**: `class_weight="balanced"` — inversely weights classes by frequency

Result: without handling, 3 of 5 models predicted **zero strokes** (95% accuracy, 0% recall).

### 5. Predictive Modelling
Five classifiers with `GridSearchCV` hyperparameter tuning (5-fold `StratifiedKFold`, F1 scoring):

| Model | Key Hyperparameters Tuned |
|---|---|
| Logistic Regression | `C` (regularisation) |
| K-Nearest Neighbours | `n_neighbors`, `weights`, `metric` |
| Support Vector Machine | `C`, `gamma` (RBF kernel) |
| Decision Tree | `max_depth`, `min_samples_split`, `criterion` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split` |

---

## 📈 Results

### Test Set Performance (tuned, balanced models)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.737 | 0.135 | **0.800** | **0.231** |
| KNN | ~0.950 | ~0.000 | 0.040 | 0.008 |
| **SVM** | 0.729 | 0.131 | **0.800** | 0.226 |
| **Decision Tree** | 0.811 | 0.166 | 0.520 | 0.251 |
| **Random Forest** | 0.887 | 0.244 | **0.800** | 0.374 |

> **Primary metric: Recall** — minimising false negatives is critical, as a missed stroke has life-threatening consequences.

![Model Comparison](https://raw.githubusercontent.com/s-niara/predictive-analytics-stroke-classification/main/images/03_model_comparison.png)

### Confusion Matrices

![Confusion Matrices](https://raw.githubusercontent.com/s-niara/predictive-analytics-stroke-classification/main/images/04_confusion_matrices.png)

### ROC Curves

![ROC Curves](https://raw.githubusercontent.com/s-niara/predictive-analytics-stroke-classification/main/images/05_roc_curves.png)

### ✅ Recommended Model: Logistic Regression
- **Recall: 80%** — detects 40 of 50 stroke patients in held-out test set
- **AUC: 0.855** — strongest probabilistic discrimination
- Interpretable, clinically explainable coefficients
- Computationally efficient for deployment in screening tools

### Feature Importances (Random Forest)

![Feature Importance](https://raw.githubusercontent.com/s-niara/predictive-analytics-stroke-classification/main/images/06_feature_importance.png)

1. `age` — **50.7%** of total decision-making power
2. `avg_glucose_level` — 14.2%
3. `bmi` — 13.1%
4. `hypertension` — 5.8%
5. `heart_disease` — 4.9%

### Ethics & Fairness Audit
Gender-stratified evaluation of the recommended model:
- Female recall: **82.8%** | Male recall: **76.2%** — 6.6pp disparity
- Finding documented as a model limitation requiring monitoring in deployment

---

## 🚀 Getting Started

### Prerequisites
```bash
python >= 3.9
```

### Installation
```bash
git clone https://github.com/s-niara/predictive-analytics-stroke-classification.git
cd predictive-analytics-stroke-classification
pip install -r requirements.txt
```

### Run the notebook
```bash
jupyter notebook notebook/Stroke_Prediction_Notebook_v6_Final_Submission.ipynb
```

Place `healthcare-dataset-stroke-data.csv` in the `data/` folder before running.

---

## 🛠️ Tech Stack

- **Python** — pandas, NumPy
- **scikit-learn** — preprocessing pipelines, classifiers, GridSearchCV, StratifiedKFold
- **Matplotlib / Seaborn** — EDA plots, confusion matrices, ROC curves, feature importance
- **Jupyter Notebook**

---

## 📁 Notebook Structure

| Section | Content |
|---|---|
| §1 | Problem Definition |
| §2 | Environment Setup & Data Loading |
| §3 | Data Cleaning, EDA & Feature Engineering (12 subsections) |
| §4 | Model Pipelines & Imbalance Handling |
| §5 | 5-Fold Cross-Validation (Baseline vs Balanced) |
| §6 | Hyperparameter Tuning (GridSearchCV, 5 models) |
| §7 | Final Test Set Evaluation |
| §8 | Results Summary, Bar Charts, Confusion Matrices, ROC Curves, Feature Importance |
| §9 | Discussion & Model Recommendation |
| §10 | Conclusion |

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 Author

**Seyed H Seyedi Niaragh**  
[LinkedIn](https://www.linkedin.com/in/seyedniaragh/) · [GitHub](https://github.com/s-niara)
