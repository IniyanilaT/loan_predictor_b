# loan_predictor_b
# Loan Default Risk Prediction

Predicts whether a loan applicant is likely to default within 2 years, using the "Give Me Some Credit" Kaggle dataset. Deployed as a Flask web app.

## Problem
Banks need to identify risky borrowers before approving loans. This project builds and compares multiple ML models to predict loan default risk from applicant financial history.

## Key Challenge: Class Imbalance
Only ~7% of the dataset represents actual defaults. A naive model achieves 93% accuracy by simply predicting "no default" for everyone — but catches only 4% of real defaulters. This project addresses that with SMOTE and threshold tuning.

## Approach
1. **EDA & Cleaning** — handled missing values (MonthlyIncome, NumberOfDependents) via median imputation
2. **Imbalance Handling** — applied SMOTE to balance training data
3. **Model Comparison** — tested Logistic Regression, Random Forest, and XGBoost with different imbalance techniques
4. **Threshold Tuning** — explored precision-recall tradeoffs at different decision thresholds
5. **Explainability** — used SHAP to identify top risk drivers (payment history dominates, consistent with real-world credit risk intuition)
6. **Deployment** — built a Flask web app for real-time predictions

## Results

| Model | Precision (Default) | Recall (Default) |
|---|---|---|
| Logistic Regression | 0.52 | 0.04 |
| **Logistic Regression + SMOTE** | 0.16 | **0.65** |
| Random Forest + class_weight | 0.42 | 0.37 |
| XGBoost + SMOTE | 0.44 | 0.28 |

**Chosen model: Logistic Regression + SMOTE** — prioritized recall since missing an actual defaulter is costlier than a false alarm in credit risk.

## Tech Stack
Python, Pandas, Scikit-learn, imbalanced-learn (SMOTE), XGBoost, SHAP, Flask

## How to Run
1. `pip install -r requirements.txt`
2. `python app.py`
3. Visit `http://127.0.0.1:5000`
