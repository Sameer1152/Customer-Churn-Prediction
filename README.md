# Customer Churn Prediction
### A Comparative Study of Machine Learning Algorithms

A B.Tech CSE minor project implementing a Streamlit application for customer churn analytics and binary classification. It supports suitable labeled tabular CSV datasets, including telecom and banking customer data.

## Features
- Demonstration admin login and logout
- Dynamic dashboard and customer analytics
- CSV upload, target selection and feature exclusion
- Training and comparison of Logistic Regression, Decision Tree, Random Forest and Gradient Boosting
- Accuracy, precision, recall, F1-score, cross-validation F1 and confusion matrices
- Automatic model selection by mean cross-validation F1
- Joblib model saving, single and bulk prediction, risk classification and CSV export

## Installation (Windows CMD)
Use a Python version compatible with the supplied requirements.txt. From the project directory, run:

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit.

## Demo login
Username: `admin`  
Password: `admin123`

These are demonstration credentials, not production-grade authentication.

## Project structure
```text
app.py                 # Login, navigation and homepage
dynamic_ui.py          # Dataset, analytics, training and prediction interface
dynamic_train.py       # ML preprocessing, training and inference
test_dynamic_train.py  # Backend tests
requirements.txt       # Environment dependencies
data/                  # Example datasets
models/                # Saved models
results/               # Experimental outputs
README.md
```

## Usage
1. Log in and open Dataset Upload.
2. Upload a labeled CSV, select the binary target and positive churn label, and exclude identifiers and outcome-derived features.
3. Explore Customer Analytics.
4. Open Train & Compare and train all four models. Review metrics and save the best model if needed.
5. Use Single Prediction or upload a compatible CSV in Bulk Prediction. Download predictions as CSV.

## Methodology
Numerical and categorical preprocessing is performed through scikit-learn pipelines. The application uses an approximately 80:20 stratified train/test split and stratified cross-validation on training data (five folds where supported). The selected model has the highest mean cross-validation F1, rather than the highest test accuracy. Users must exclude leakage features that would not be available at prediction time.

## Experimental results
Scores below are percentages from the demonstrated experiments.

| Dataset | Model | CV F1 | Accuracy | Precision | Recall | Test F1 |
|---|---|---:|---:|---:|---:|---:|
| Telecom | Logistic Regression | 62.86 | 73.74 | 50.34 | 78.34 | 61.30 |
| Telecom | Decision Tree | 61.52 | 75.51 | 52.69 | 75.94 | 62.21 |
| Telecom | Random Forest | 59.98 | 76.30 | 54.67 | 62.57 | 58.35 |
| Telecom | Gradient Boosting | 59.02 | 80.62 | 67.35 | 52.41 | 58.95 |
| Banking | Logistic Regression | 48.89 | 71.35 | 38.72 | 70.02 | 49.87 |
| Banking | Decision Tree | 56.21 | 77.05 | 46.15 | 76.66 | 57.62 |
| Banking | Random Forest | 59.68 | 84.10 | 61.68 | 57.74 | 59.64 |
| Banking | Gradient Boosting | 58.02 | 86.90 | 78.21 | 49.39 | 60.54 |

Telecom: 7,043 customers; selected model: Logistic Regression. Banking: 10,000 customers; selected model: Random Forest. Gradient Boosting achieved the highest test accuracy on both datasets.

## Risk classification
Low: probability below 0.33; Medium: 0.33 to below 0.66; High: 0.66 or above. Binary classification uses a 0.5 threshold. These are model estimates and heuristic risk bands, not guaranteed or necessarily calibrated probabilities.

## Limitations and future scope
Uploaded datasets and current training state are session-based. The application is a local academic prototype, not a production service. It requires suitable binary labeled training data and compatible prediction features. Future work includes persistent database storage, secure authentication, prediction history, explainability, hyperparameter tuning and deployment. Use only authorized datasets and trusted model files.
