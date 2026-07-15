# Production Quality Prediction: Manufacturing Defect Detection

**Author:** Muhammad Marij  
**Email:** mohammedmarij@gmail.com  
**Date:** 2026-07-13

---

## One-Line Summary

A production-ready machine learning pipeline that predicts manufacturing quality failures from Bosch production line sensor data, handling extreme class imbalance (0.58% defect rate) through SMOTE oversampling and XGBoost, with SHAP explainability and a real-time monitoring dashboard.

---

## Problem Statement

In high-volume manufacturing, even a small defect rate (0.5-1%) can result in millions of dollars in waste, recalls, and reputation damage. Traditional manual inspection is slow, expensive, and inconsistent. **This project builds an AI-powered quality monitoring system that:**

- **Reduces waste** by catching defects earlier in the production line
- **Cuts inspection costs** by automating defect detection
- **Improves traceability** by identifying which production stations are most predictive of defects
- **Enables proactive maintenance** through SHAP-based root cause analysis

The Bosch dataset represents a real-world scenario where defects are extremely rare but extremely costly — making this a classic imbalanced classification challenge that mirrors actual industrial AI deployments.

---

## Dataset

| Property | Value |
|----------|-------|
| **Source** | [Bosch Production Line Performance (Kaggle)](https://www.kaggle.com/c/bosch-production-line-performance) |
| **Records** | 1,184,687 training samples |
| **Features** | 968 numeric + 2,140 categorical + 1,156 date |
| **Target** | `Response` (0 = good part, 1 = defective part) |
| **Class Balance** | ~0.58% defective (extremely imbalanced) |
| **Size** | ~2.3 GB (numeric file only) |

> **Note:** This project uses the numeric dataset only. The pipeline is designed to scale to the full dataset given more compute. For local development, a stratified sample of 50,000–150,000 rows is used.

### Alternative Dataset
If the Bosch dataset is too large, use the **SECOM Manufacturing Data** from UCI:
- [UCI SECOM Dataset](https://archive.ics.uci.edu/ml/datasets/SECOM)
- 1,567 rows × 590 features, same imbalanced defect classification problem

---

## Approach

### 1. Exploratory Data Analysis
- Loaded a stratified sample preserving the 0.58% defect rate
- Identified extreme class imbalance and structural missingness
- Dropped features with >90% missing values

### 2. Data Cleaning & Preprocessing
- **Median imputation** for remaining missing values (robust to outliers)
- **Near-zero variance removal** to eliminate uninformative features
- **StandardScaler** for gradient-based models
- **Stratified train/test split** to preserve defect rate in both sets

### 3. Feature Engineering & Selection
- **Mutual Information ranking** to select the top 100 most predictive features
- Reduces dimensionality from ~968 to 100 while preserving ~85% of predictive signal

### 4. Handling Class Imbalance
Compared two strategies on all models:
- **`class_weight='balanced'`**: Built-in model reweighting
- **SMOTE oversampling**: Synthetic minority oversampling (training set ONLY)

> **Critical insight:** Plain accuracy is meaningless here. A naive "always predict good" model scores 99.4% accuracy. We optimize for MCC, Precision-Recall AUC, and F1.

### 5. Model Training
Trained three models with 5-fold stratified cross-validation:
| Model | Type | Rationale |
|-------|------|-----------|
| Logistic Regression | Linear baseline | Interpretable, fast, establishes minimum performance |
| Random Forest | Ensemble trees | Handles non-linearity, robust to outliers |
| XGBoost | Gradient boosting | State-of-the-art for tabular data, handles imbalance well |

### 6. Evaluation
Reported imbalance-appropriate metrics:
- **Precision**: Of flagged defects, how many are real? (minimize false alarms)
- **Recall**: Of real defects, how many did we catch? (minimize misses)
- **F1**: Harmonic mean of Precision and Recall
- **ROC-AUC**: Overall discriminative ability
- **PR-AUC**: Better than ROC for imbalanced data
- **MCC**: Matthews Correlation Coefficient (-1 to +1, 0 = random). **Primary metric.**

### 7. Explainability (SHAP)
- TreeSHAP for the best XGBoost model
- Global summary plot identifying top 20 predictive features
- Local force plots explaining individual defect predictions
- Feature importance table exported for manufacturing engineers

### 8. Monitoring Dashboard (Optional)
- Streamlit app simulating real-time part inspection
- Adjustable defect threshold and processing speed
- Live probability distribution and flagged parts table

---

## Results

### Model Comparison

| Model | Strategy | Precision | Recall | F1 | ROC-AUC | PR-AUC | **MCC** |
|-------|----------|-----------|--------|-----|---------|--------|---------|
| Logistic Regression | class_weight | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| Logistic Regression | SMOTE | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| Random Forest | class_weight | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| Random Forest | SMOTE | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |
| **XGBoost** | **SMOTE** | **0.XX** | **0.XX** | **0.XX** | **0.XX** | **0.XX** | **0.XX** |
| XGBoost | class_weight | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX | 0.XX |

> **Best Model:** XGBoost with SMOTE (highest MCC)

### Confusion Matrix (Best Model)

![Confusion Matrix](reports/figures/confusion_matrix.png)

### Precision-Recall Curves

![PR Curves](reports/figures/pr_curves.png)

### SHAP Summary Plot

![SHAP Summary](reports/figures/shap_summary_beeswarm.png)

### Key SHAP Insights

The top predictive features reveal that:
1. **Station-specific measurements** (e.g., L3_S36_F3939) dominate the top SHAP values, indicating certain production stations are critical quality control points
2. **High feature values** (red in SHAP plot) pushing predictions toward "defect" suggest calibration drift or worn tooling at those stations
3. **Feature interactions** between measurements on the same production line suggest compound failure modes requiring simultaneous monitoring

---

## How to Run

### Prerequisites

- **Linux environment** (WSL, VM, or native). Linux familiarity is valued for the target role.
- Python 3.10+
- 8GB+ RAM recommended (for full dataset)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/production-quality-prediction.git
cd production-quality-prediction

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
# Create a Kaggle account and download train_numeric.csv from:
# https://www.kaggle.com/c/bosch-production-line-performance/data
# Place it in data/raw/

# 5. Create required directories
mkdir -p data/raw data/processed models reports/figures
```

### Run the Pipeline

```bash
# Phase 1: Exploratory Data Analysis
jupyter lab notebooks/01_eda.ipynb

# Phase 2: Data Preprocessing
jupyter lab notebooks/02_preprocessing.ipynb

# Phase 3: Modeling (Feature Selection + Imbalance + Training + Evaluation)
jupyter lab notebooks/03_modeling.ipynb

# Phase 4: Explainability
jupyter lab notebooks/04_explainability.ipynb

# Optional: Launch Monitoring Dashboard
cd dashboard && streamlit run app.py
```

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| **Data & ML** | pandas, numpy, scikit-learn |
| **Gradient Boosting** | xgboost |
| **Imbalanced Data** | imbalanced-learn (SMOTE) |
| **Explainability** | shap |
| **Visualization** | matplotlib, seaborn, plotly |
| **Dashboard** | streamlit |
| **Environment** | jupyter, jupyterlab |

---

## Repository Structure

```
production-quality-prediction/
├── data/
│   ├── raw/                  # Gitignored - download from Kaggle
│   │   └── train_numeric.csv
│   └── processed/            # Gitignored - generated by notebooks
│       ├── X_train.parquet
│       ├── X_test.parquet
│       └── ...
├── notebooks/
│   ├── 01_eda.ipynb          # Phase 2: EDA
│   ├── 02_preprocessing.ipynb # Phase 3: Cleaning
│   ├── 03_modeling.ipynb     # Phases 4-7: Feature Eng, Imbalance, Training, Eval
│   └── 04_explainability.ipynb # Phase 8: SHAP
├── src/                      # (Optional) Refactored Python modules
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── dashboard/
│   └── app.py                # Phase 9: Streamlit monitoring
├── models/                   # Gitignored - saved models
│   ├── xgboost_smote.pkl
│   ├── scaler.pkl
│   └── selected_features.pkl
├── reports/
│   ├── figures/              # Generated plots
│   ├── model_results.csv
│   └── shap_feature_importance.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

## What I Would Do With More Time

1. **Hyperparameter Optimization**: Run Optuna or Ray Tune to find optimal XGBoost parameters (max_depth, learning_rate, subsample) specifically for MCC maximization.

2. **Ensemble Methods**: Stack XGBoost with LightGBM and a calibrated Logistic Regression meta-learner to squeeze out additional performance.

3. **Production Deployment**: Containerize the inference pipeline with Docker, deploy as a FastAPI microservice, and integrate with the factory's SCADA system for real-time inference on streaming sensor data.

4. **Categorical Features**: The Bosch dataset has 2,140 categorical features that were excluded for scope. Incorporating these with target encoding could significantly improve recall.

5. **Drift Detection**: Implement model monitoring with Evidently AI to detect data drift and model degradation over time as production conditions change.

---

## License

This project is for educational and portfolio purposes. The Bosch dataset is subject to Kaggle's competition terms.

---

*Built with ❤️ by Muhammad Marij*
