# VitalScope – Healthcare Risk Intelligence

**VitalScope** is an educational healthcare data-analysis and machine learning prototype built for exploring diabetes-related health survey patterns across the **CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015** datasets.

The project pairs three strictly separated, leakage-safe Python/Scikit-learn pipelines and a Flask REST API with an interactive React + Recharts analytics dashboard featuring **Light & Dark Mode** and accessible survey-pattern exploration.

> **Responsible Healthcare Disclaimer:** VitalScope is an **educational data-analysis prototype only**. All outputs represent statistical pattern similarity learned from historical BRFSS 2015 survey responses. It does **not** diagnose diabetes, predict future diabetes, or provide medical advice.

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Proposed Solution](#2-proposed-solution)
3. [Key Features](#3-key-features)
4. [Technologies Used](#4-technologies-used)
5. [BRFSS 2015 Datasets](#5-brfss-2015-datasets)
6. [Preprocessing & Leakage-Safe Splitting](#6-preprocessing--leakage-safe-splitting)
7. [Machine Learning Algorithms](#7-machine-learning-algorithms)
8. [Model Performance & Evaluation Results](#8-model-performance--evaluation-results)
9. [System Architecture](#9-system-architecture)
10. [Windows Setup & Run Instructions](#10-windows-setup--run-instructions)
11. [API Endpoint Documentation](#11-api-endpoint-documentation)
12. [Project Limitations & Responsible Use](#12-project-limitations--responsible-use)
13. [Future Enhancements](#13-future-enhancements)

---

## 1. Problem Statement

Public health survey datasets such as BRFSS 2015 capture valuable relationships between lifestyle, chronic conditions, socioeconomic factors, and diabetes prevalence—but analyzing them naively introduces three common pitfalls:

1. **Incompatible Dataset Variants:** The BRFSS 2015 diabetes collection includes an imbalanced binary dataset (`86.07% / 13.93%`), a 50/50 balanced subsample, and a 3-class dataset (`No Diabetes / Prediabetes / Diabetes`). Merging them mixes incompatible class definitions and distorts population prevalence.
2. **Duplicate-Profile Data Leakage:** Because all 21 predictors are discrete survey brackets or binary flags, thousands of respondents share identical 21-feature profiles (~9.5% exact duplicates in the full cohorts, plus conflicting target labels for identical feature profiles). Standard random train/test splits leak identical profiles across training and test sets, artificially inflating evaluation metrics.
3. **Misleading Accuracy on Imbalanced Classes:** High overall accuracy on imbalanced or 3-class health surveys (such as 1.83% Prediabetes prevalence) can mask weak minority-class performance unless balanced accuracy, per-class metrics, and confusion matrices are reported transparently.

---

## 2. Proposed Solution

VitalScope addresses these challenges with an end-to-end, reproducible architecture:

- **Strict Dataset Isolation:** Keeps all three CSV files unmodified and runs independent quality audits, preprocessing pipelines, train/test splits, and model training for each dataset.
- **Zero-Leakage Splitting:** Groups rows by their exact 21-feature vector using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, guaranteeing **0 shared feature profiles** between training (80%) and test (20%) sets while preserving the original class distribution in every test set.
- **Train-Only Preprocessing:** Fits `RobustScaler` (on skewed numeric features) and `StandardScaler` (on ordinal scales) strictly on `X_train`, keeping binary flags unmodified.
- **Transparent Evaluation & Interactive Dashboard:** Serves all audit reports, 9 trained models, confusion matrices, and live survey-pattern probability estimates through a Flask API consumed by the VitalScope React dashboard.

---

## 3. Key Features

- **5 Interactive Dashboard Pages:**
  - **Overview:** Cohort KPIs, three dataset summaries, class-distribution charts, and top health-indicator correlations.
  - **Dataset Explorer:** Side-by-side comparison of original, balanced, and 3-class datasets, split preservation charts, duplicate audits, and searchable 21-indicator summary statistics.
  - **Model Performance:** Algorithm comparison charts (Accuracy, Balanced Accuracy, Precision, Recall, F1-Score), interactive confusion matrices, individual per-class metrics for `diabetes_012`, backend SVG comparison chart toggle, and an explicit warning highlighting weak Prediabetes classification.
  - **Health Pattern Analysis:** Interactive Recharts visualizations across all three cohorts for BMI categories, General Health (`1–5`), High Blood Pressure, High Cholesterol, Physical Activity, and all 13 Age brackets (`18–24` to `80+`).
  - **Interactive Analysis:** Dynamic 21-indicator form driven by `GET /api/schema`, clean **`Yes` / `No`** segmented radio controls (internally mapped to `1` / `0`) for medical and lifestyle binary indicators, dataset & algorithm selectors (including side-by-side 3-model comparison), and non-diagnostic probability charts.
- **Light Mode & Dark Mode:** Persistent theme toggle in the dashboard header (`localStorage` key `vitalscope-theme`) with tailored high-contrast green healthcare palettes and theme-aware Recharts styling.
- **Reproducible Scripts & Verification:** End-to-end scripts for preprocessing (`src/preprocess_datasets.py`), model training (`src/train_models.py`), API serving (`src/backend_app.py`), and automated endpoint testing (`src/verify_backend.py`).

---

## 4. Technologies Used

### Backend & Machine Learning
- **Python** `3.14.6`
- **Pandas** `3.0.5` & **NumPy** `2.5.1` — data auditing, type downcasting, correlation and group analysis
- **Scikit-learn** `1.9.0` — `StratifiedGroupKFold`, `ColumnTransformer`, `RobustScaler`, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, evaluation metrics
- **SciPy** `1.18.0` & **Joblib** `1.5.3` — model and preprocessor serialization
- **Flask** `3.1.3` & **Werkzeug** `3.1.9` — REST API server and CORS handling
- **Pydantic** `2.14.4` — strict request schema and range validation

### Frontend
- **React** `18.3.1` & **React DOM** `18.3.1`
- **Vite** `6.0.0` (`@vitejs/plugin-react` `4.3.4`)
- **Recharts** `2.15.0` — responsive Bar and Area visualizations
- **Lucide React** `0.475.0` — dashboard iconography
- **CSS** (`frontend/src/index.css`) — custom CSS variables for Light Mode and Dark Mode

---

## 5. BRFSS 2015 Datasets

All three original CSV files live in the project root and remain unmodified. Each file contains **22 columns** (21 health/demographic indicators + 1 target column) and **0 missing values**, with **0 invalid schema entries**.

| Dataset Key | CSV File | Rows | Target Column & Class Distribution | Exact Duplicates | Conflicting Feature Profiles | Train / Test Split (80% / 20%) |
|---|---|---:|---|---:|---:|---:|
| `diabetes_binary` | `diabetes_binary_health_indicators_BRFSS2015.csv` | 253,680 | `Diabetes_binary`: `0` No Diabetes incl. prediabetes (**86.07%**, 218,334) · `1` Diabetes (**13.93%**, 35,346) | 24,206 (9.54%) | 1,566 | 202,943 / 50,737 |
| `diabetes_binary_5050split` | `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` | 70,692 | `Diabetes_binary`: `0` No Diabetes incl. prediabetes (**50.00%**, 35,346) · `1` Diabetes (**50.00%**, 35,346) | 1,635 (2.31%) | 408 | 56,552 / 14,140 |
| `diabetes_012` | `diabetes_012_health_indicators_BRFSS2015.csv` | 253,680 | `Diabetes_012`: `0` No Diabetes (**84.24%**, 213,703) · `1` Prediabetes (**1.83%**, 4,631) · `2` Diabetes (**13.93%**, 35,346) | 23,899 (9.42%) | 1,834 | 202,945 / 50,735 |

### 21 Input Health Indicators
- **Medical Conditions & Body Metrics:** `HighBP`, `HighChol`, `CholCheck`, `BMI` (12–98), `Stroke`, `HeartDiseaseorAttack`
- **General & Physical/Mental Health:** `GenHlth` (1=Excellent to 5=Poor), `MentHlth` (0–30 days), `PhysHlth` (0–30 days), `DiffWalk`
- **Lifestyle Habits:** `Smoker`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`
- **Healthcare Access & Demographics:** `AnyHealthcare`, `NoDocbcCost`, `Sex`, `Age` (brackets 1–13), `Education` (levels 1–6), `Income` (levels 1–8)

---

## 6. Preprocessing & Leakage-Safe Splitting

Implemented in `src/preprocess_datasets.py`:

1. **Schema & Data-Quality Audit:** Verified `0` missing values, `0` non-integer values, and `0` out-of-range entries; safely downcast raw `float64` columns to `int8`.
2. **Leakage-Safe Group Stratified Split:** Assigned a group hash to every unique 21-feature profile and split 80/20 via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Verified **`train_test_feature_profile_overlap == 0`** and preserved original test class proportions within `0.002%`.
3. **Train-Only `ColumnTransformer`:**
   - `RobustScaler()` on skewed numeric/count columns: `BMI`, `MentHlth`, `PhysHlth`
   - `StandardScaler()` on bounded ordinal scales: `GenHlth`, `Age`, `Education`, `Income`
   - `passthrough` on all 14 binary `0/1` indicators
4. **Train-Only Class Weights:** Computed balanced class weights from `y_train` (`diabetes_binary`: `{0: 0.5809, 1: 3.5886}`; `diabetes_binary_5050split`: `{0: 1.0, 1: 1.0}`; `diabetes_012`: `{0: 0.3957, 1: 18.2587, 2: 2.3923}`).

---

## 7. Machine Learning Algorithms

Implemented in `src/train_models.py` (3 algorithms trained separately on each of the 3 datasets = **9 saved `.joblib` models**):

1. **Logistic Regression:** `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`
2. **Random Forest:** `RandomForestClassifier(n_estimators=120, max_depth=14, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42)`
3. **Gradient Boosting:** `HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.08, min_samples_leaf=20, class_weight="balanced", random_state=42)`

All 9 saved models were verified to reload via `joblib.load()` and run `predict()` and `predict_proba()` cleanly.

---

## 8. Model Performance & Evaluation Results

### Overall Comparison Across All 9 Models (Held-Out Leakage-Safe Test Sets)

| Dataset (Test Rows) | Algorithm | Accuracy | Balanced Accuracy | Precision | Recall | F1-Score | Mode | Train Time |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `diabetes_binary` (50,737) | Logistic Regression | 73.34% | 74.63% | 31.29% | 76.42% | 44.41% | binary | 3.27s |
| `diabetes_binary` (50,737) | Random Forest | **75.85%** | 74.24% | **33.13%** | 72.01% | **45.38%** | binary | 22.31s |
| `diabetes_binary` (50,737) | Gradient Boosting | 72.25% | **75.37%** | 30.82% | **79.69%** | 44.45% | binary | 9.46s |
| `diabetes_binary_5050split` (14,140) | Logistic Regression | 74.72% | 74.72% | **73.75%** | 76.75% | 75.22% | binary | 0.40s |
| `diabetes_binary_5050split` (14,140) | Random Forest | **74.84%** | **74.84%** | 72.75% | 79.42% | **75.94%** | binary | 3.18s |
| `diabetes_binary_5050split` (14,140) | Gradient Boosting | 74.78% | 74.78% | 72.67% | **79.43%** | 75.90% | binary | 1.32s |
| `diabetes_012` (50,735) | Logistic Regression | 64.25% | 51.74% | 44.39% | 51.74% | 42.41% | macro | 11.54s |
| `diabetes_012` (50,735) | Random Forest | **72.51%** | 50.33% | 43.17% | 50.33% | **43.75%** | macro | 30.79s |
| `diabetes_012` (50,735) | Gradient Boosting | 62.34% | **52.46%** | **44.52%** | **52.46%** | 42.06% | macro | 9.69s |

### 3-Class (`diabetes_012`) Per-Class Breakdown

| Algorithm | Class | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| Logistic Regression | No Diabetes (`0`) | 95.22% | 65.91% | 77.90% | 42,740 |
| Logistic Regression | Prediabetes (`1`) | 3.06% | 30.67% | 5.57% | 926 |
| Logistic Regression | Diabetes (`2`) | 34.90% | 58.65% | 43.76% | 7,069 |
| Random Forest | No Diabetes (`0`) | 93.85% | 73.92% | 82.70% | 42,740 |
| Random Forest | Prediabetes (`1`) | 3.09% | 4.10% | 3.53% | 926 |
| Random Forest | Diabetes (`2`) | 32.55% | 72.97% | 45.02% | 7,069 |
| Gradient Boosting | No Diabetes (`0`) | 95.70% | 62.97% | 75.96% | 42,740 |
| Gradient Boosting | Prediabetes (`1`) | 2.97% | 31.86% | 5.43% | 926 |
| Gradient Boosting | Diabetes (`2`) | 34.88% | 62.55% | 44.79% | 7,069 |

All evaluation metrics and confusion matrices are stored in `models/metrics_summary.json`, `models/metrics_comparison.csv`, `models/diabetes_012_per_class_metrics.csv`, `models/confusion_matrices.json`, and `models/model_comparison_chart.svg`.

---

## 9. System Architecture

```text
+-------------------------------------------------------------------+
|  BRFSS 2015 Raw CSVs (3 Separate Unmodified Datasets)             |
+-------------------------------------------------------------------+
                 |  src/preprocess_datasets.py
                 v  (Audit -> StratifiedGroupKFold -> Train-Only Scalers)
+-------------------------------------------------------------------+
|  processed/<dataset_key>/                                         |
|    X_train.csv, X_test.csv, X_train_preprocessed.csv,             |
|    X_test_preprocessed.csv, y_train.csv, y_test.csv,              |
|    preprocessor.joblib, quality_and_split_report.json             |
+-------------------------------------------------------------------+
                 |  src/train_models.py
                 v  (LogReg, RandomForest, HistGradientBoosting)
+-------------------------------------------------------------------+
|  models/<dataset_key>/                                            |
|    logistic_regression.joblib, random_forest.joblib,              |
|    gradient_boosting.joblib, *_confusion_matrix.csv               |
|  models/metrics_summary.json, confusion_matrices.json, *.csv/.svg |
+-------------------------------------------------------------------+
                 |  src/backend_app.py (Flask + Pydantic @ :5000)
                 v  JSON REST API + SVG Chart
+-------------------------------------------------------------------+
|  VitalScope React Dashboard (frontend/ @ Vite :5173)              |
|    Overview | Dataset Explorer | Model Performance |              |
|    Health Pattern Analysis | Interactive Analysis (Light/Dark)    |
+-------------------------------------------------------------------+
```

### Repository Structure
```text
Healthcare-Risk-Intelligence/
├── diabetes_012_health_indicators_BRFSS2015.csv
├── diabetes_binary_5050split_health_indicators_BRFSS2015.csv
├── diabetes_binary_health_indicators_BRFSS2015.csv
├── data/
├── src/
│   ├── preprocess_datasets.py
│   ├── train_models.py
│   ├── backend_app.py
│   └── verify_backend.py
├── processed/
│   ├── all_datasets_summary.json
│   ├── diabetes_binary/
│   ├── diabetes_binary_5050split/
│   └── diabetes_012/
├── models/
│   ├── metrics_summary.json
│   ├── metrics_comparison.csv
│   ├── diabetes_012_per_class_metrics.csv
│   ├── confusion_matrices.json
│   ├── model_comparison_chart.svg
│   ├── diabetes_binary/
│   ├── diabetes_binary_5050split/
│   └── diabetes_012/
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       ├── index.css
│       ├── theme.js
│       ├── api/client.js
│       ├── data/brfssHealthPatterns.json
│       ├── components/
│       │   ├── Layout.jsx
│       │   └── StateFeedback.jsx
│       └── pages/
│           ├── OverviewPage.jsx
│           ├── DatasetExplorerPage.jsx
│           ├── ModelPerformancePage.jsx
│           ├── HealthPatternsPage.jsx
│           └── InteractiveAnalysisPage.jsx
└── README.md
```

---

## 10. Windows Setup & Run Instructions

### Prerequisites
- Python `3.10+` (tested on `3.14.6`) with `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `flask`, and `pydantic`
- Node.js (`v26.2.0` tested) and `npm.cmd` (use `npm.cmd` in Windows PowerShell if `npm.ps1` execution policy is restricted)

### 1. (Optional) Re-run Preprocessing & Model Training
The preprocessed splits (`processed/`) and trained models (`models/`) are already generated. To regenerate them from scratch:
```powershell
cd c:\Users\manik\Healthcare-Risk-Intelligence
python src\preprocess_datasets.py
python src\train_models.py
```

### 2. Start the Flask Backend (`http://127.0.0.1:5000`)
```powershell
cd c:\Users\manik\Healthcare-Risk-Intelligence
python src\backend_app.py
```

### 3. Install Dependencies & Start the React Frontend (`http://127.0.0.1:5173`)
Open a second PowerShell terminal:
```powershell
cd c:\Users\manik\Healthcare-Risk-Intelligence\frontend
npm.cmd install
npm.cmd run dev
```
*(If port `5173` is already in use, Vite automatically selects the next available port such as `5174` and prints the exact local URL.)*

### 4. Verify Backend Endpoints
In a third PowerShell terminal:
```powershell
cd c:\Users\manik\Healthcare-Risk-Intelligence
python src\verify_backend.py
```

---

## 11. API Endpoint Documentation

Base URL: `http://127.0.0.1:5000`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Returns API status, loaded dataset keys (`3`), loaded model count (`9`), and disclaimer. |
| `GET` | `/api/schema` | Returns valid dataset keys, algorithm keys, and the 21-indicator input schema (types, min/max bounds, defaults, descriptions). |
| `GET` | `/api/datasets` | Returns the data-quality audits, duplicate counts, split sizes, class distributions, and train-only class weights from `processed/all_datasets_summary.json`. |
| `GET` | `/api/models` | Returns all 9 model evaluation metrics (including `diabetes_012` per-class metrics) and confusion matrices. |
| `GET` | `/api/chart/model-comparison` | Serves `models/model_comparison_chart.svg` (`image/svg+xml`). |
| `POST` | `/api/analyze` | Validates a 21-indicator profile with Pydantic, applies the selected dataset's fitted `preprocessor.joblib`, and returns class probabilities, risk-pattern similarity tier, indicator highlights, and educational disclaimer. |

### Example `POST /api/analyze` Request
```json
{
  "dataset": "diabetes_binary_5050split",
  "algorithm": "all",
  "features": {
    "HighBP": 1,
    "HighChol": 1,
    "CholCheck": 1,
    "BMI": 31,
    "Smoker": 0,
    "Stroke": 0,
    "HeartDiseaseorAttack": 0,
    "PhysActivity": 1,
    "Fruits": 1,
    "Veggies": 1,
    "HvyAlcoholConsump": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "GenHlth": 3,
    "MentHlth": 2,
    "PhysHlth": 3,
    "DiffWalk": 0,
    "Sex": 0,
    "Age": 9,
    "Education": 5,
    "Income": 6
  }
}
```

### Example `POST /api/analyze` Response (Truncated)
```json
{
  "dataset": "diabetes_binary_5050split",
  "dataset_label": "Binary (50/50 Split)",
  "results": {
    "logistic_regression": {
      "algorithm_label": "Logistic Regression",
      "predicted_class_index": 1,
      "predicted_group": "Diabetes",
      "class_probabilities": {
        "No Diabetes": 0.3012,
        "Diabetes": 0.6988
      },
      "elevated_risk_pattern_score": 0.6988,
      "risk_tier": "Elevated Pattern Similarity"
    }
  },
  "profile_indicators": [
    { "indicator": "HighBP", "status": "risk_factor", "detail": "High blood pressure reported" }
  ],
  "disclaimer": "Educational healthcare data-analysis prototype only. Outputs reflect statistical patterns from historical BRFSS 2015 survey data and do NOT diagnose diabetes, predict future diabetes, or replace medical advice."
}
```
Invalid payloads (e.g., `BMI` outside `12–98`) return HTTP `400` with Pydantic validation error details.

---

## 12. Project Limitations & Responsible Use

- **Not a Diagnostic or Predictive Clinical Tool:** BRFSS 2015 is a cross-sectional telephone survey. Trained models measure statistical similarity to past survey respondents and cannot diagnose diabetes, rule out disease, or predict future health outcomes.
- **Weak 3-Class Prediabetes Signal:** In `diabetes_012`, Prediabetes represents only `1.83%` of records (`4,631` total; `926` in test) and overlaps heavily in survey features with both No Diabetes and Diabetes—resulting in ~3% precision and `0.035–0.056` F1-scores across all three algorithms.
- **Self-Reported Survey Bias & Reverse Causality:** All indicators are self-reported. For example, `HvyAlcoholConsump` correlates negatively (`-0.057`) with diabetes in BRFSS 2015, likely reflecting lifestyle changes after diagnosis rather than a protective effect.
- **Discrete Profile Collisions:** Identical 21-indicator profiles occasionally carry opposing target labels (`1,566` conflicting profiles in `diabetes_binary`), capping achievable discrimination from survey questions alone without laboratory biomarkers (such as HbA1c or fasting glucose).

---

## 13. Future Enhancements

- **Probability Calibration:** Apply Platt scaling or isotonic calibration on validation folds for more reliable probability estimates on the imbalanced `diabetes_binary` dataset.
- **Local Explainability:** Add per-request feature contribution explanations (e.g., Logistic Regression log-odds contributions or SHAP values) to `/api/analyze`.
- **Subgroup Evaluation:** Report model metrics sliced by `Age`, `Sex`, and `Income` brackets to audit fairness across demographic cohorts.
- **Threshold Analysis Tools:** Add precision–recall trade-off views in Model Performance for imbalanced screening scenarios.
- **Production WSGI Deployment:** Serve `src/backend_app.py` behind a production WSGI server (such as Waitress on Windows) and serve the built `frontend/dist` bundle.
#   V i t a l S c o p e  
 