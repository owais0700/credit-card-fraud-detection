# Credit Card Fraud Detection

A machine-learning pipeline that classifies credit-card transactions as **legitimate or potentially fraudulent**, with proper handling of the class imbalance that makes fraud detection tricky.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)

## Overview

Fraud is rare — in real transaction data, fraudulent rows are a tiny fraction of the total. A model that predicts "legitimate" for everything can look 99% accurate while catching **zero** fraud. This project focuses on the things that actually matter:

- **Class imbalance** — handled with `class_weight="balanced"` so the rare fraud class counts more during training
- **The right metrics** — precision, recall, F1-score, and a confusion matrix instead of accuracy alone
- **Threshold selection** — the decision threshold can be tuned, because catching more fraud (higher recall) usually means more false alarms (lower precision)

## Project structure

```
credit-card-fraud-detection/
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    └── fraud_detection.py
```

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

**Demo mode** (synthetic data generated with Scikit-learn's `make_classification` — clearly labelled, just to see the pipeline work end to end):

```bash
python src/fraud_detection.py --demo
```

**Your own data** — a CSV where the target column is `1` for fraud and `0` for legitimate (default column name: `Class`):

```bash
python src/fraud_detection.py --csv path/to/transactions.csv --target Class
```

Try a different decision threshold:

```bash
python src/fraud_detection.py --demo --threshold 0.3
```

## What the pipeline does

1. Loads the CSV (or generates labelled synthetic demo data)
2. Splits into train/test sets with stratification, so both sets keep the same fraud ratio
3. Scales features with `StandardScaler` inside a Scikit-learn `Pipeline` (no data leakage from the test set)
4. Trains a `LogisticRegression` model with `class_weight="balanced"`
5. Reports precision, recall, F1-score, ROC-AUC, and the confusion matrix at the chosen threshold

## What I learned

- Why accuracy is a misleading metric for imbalanced problems
- How precision and recall trade off, and why the "best" threshold depends on the business cost of missed fraud vs. false alarms
- How to build a leak-free pipeline with preprocessing inside the model pipeline

## Next steps

- Compare Logistic Regression with Random Forest and Gradient Boosting
- Add precision–recall curve plotting
- Wrap the model in a small Flask API for transaction scoring

## Author

**Raja Owais Khan** — final-year BSc Artificial Intelligence, IUST
[LinkedIn](https://www.linkedin.com/in/raja-owais-khan2005)
