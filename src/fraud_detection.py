"""
Credit card fraud detection pipeline.

Trains a Logistic Regression model to classify transactions as
legitimate (0) or fraudulent (1).

Key ideas this project demonstrates:
  * Class imbalance: fraud is rare, so we use class_weight="balanced"
    to make the model pay more attention to the minority (fraud) class.
  * Right metrics: accuracy is misleading here, so we report
    precision, recall, F1-score, ROC-AUC and the confusion matrix.
  * Threshold selection: lowering the decision threshold catches more
    fraud (higher recall) but raises more false alarms (lower precision).
  * No data leakage: scaling happens inside a Pipeline, so the scaler
    is fitted on training data only.

Usage:
    # Demo with synthetic data (clearly labelled, NOT real transactions)
    python src/fraud_detection.py --demo

    # Your own CSV (target column: 1 = fraud, 0 = legitimate)
    python src/fraud_detection.py --csv transactions.csv --target Class

    # Tune the decision threshold
    python src/fraud_detection.py --demo --threshold 0.3
"""

import argparse
import sys


def load_demo_data():
    """Generate synthetic, imbalanced demo data.

    This is NOT real transaction data. It only exists so the pipeline
    can be run end to end without a dataset. The weights=[0.98, 0.02]
    setting mimics the real-world situation where fraud is rare.
    """
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=12,
        n_redundant=4,
        weights=[0.98, 0.02],  # 98% legitimate, 2% fraud
        flip_y=0.01,           # a little label noise, like real data
        random_state=42,
    )
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    return X, y, feature_names


def load_csv_data(csv_path, target_column):
    """Load a transactions CSV. Target must be 1 (fraud) / 0 (legitimate)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    if target_column not in df.columns:
        raise SystemExit(
            f"Target column '{target_column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Keep only numeric feature columns for this simple pipeline.
    features = df.drop(columns=[target_column]).select_dtypes(include="number")
    if features.shape[1] == 0:
        raise SystemExit("No numeric feature columns found in the CSV.")

    X = features.to_numpy()
    y = df[target_column].to_numpy()
    return X, y, list(features.columns)


def train_and_evaluate(X, y, threshold):
    """Train the model and print evaluation metrics."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Stratify keeps the same fraud ratio in train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Pipeline = scaler + model together, so scaling is fitted on
    # training data only (prevents data leakage).
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",  # handle class imbalance
                    max_iter=1000,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    # Predicted probability of the fraud class (label 1).
    fraud_probability = model.predict_proba(X_test)[:, 1]

    # Apply the chosen decision threshold instead of the default 0.5.
    y_pred = (fraud_probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"Decision threshold : {threshold}")
    print(f"Test transactions  : {len(y_test)} "
          f"({int(y_test.sum())} fraudulent)")
    print()
    print("Confusion matrix")
    print(f"  True negatives  (legitimate, predicted legitimate): {tn}")
    print(f"  False positives (legitimate, flagged as fraud)    : {fp}")
    print(f"  False negatives (fraud, missed)                   : {fn}")
    print(f"  True positives  (fraud, caught)                   : {tp}")
    print()
    print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.3f}"
          "  (of flagged transactions, how many were really fraud)")
    print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.3f}"
          "  (of all fraud, how much we caught)")
    print(f"F1-score  : {f1_score(y_test, y_pred, zero_division=0):.3f}"
          "  (balance of precision and recall)")
    print(f"ROC-AUC   : {roc_auc_score(y_test, fraud_probability):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Credit card fraud detection pipeline"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="run on synthetic demo data (not real transactions)",
    )
    parser.add_argument("--csv", help="path to a transactions CSV file")
    parser.add_argument(
        "--target",
        default="Class",
        help="name of the target column in the CSV (default: Class)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="fraud probability threshold for flagging (default: 0.5)",
    )
    args = parser.parse_args()

    if not args.demo and not args.csv:
        parser.error("choose one: --demo or --csv PATH")

    try:
        import sklearn  # noqa: F401
    except ImportError:
        print(
            "Scikit-learn is not installed. Run:\n"
            "    pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    if args.demo:
        print("DEMO MODE: synthetic data generated by make_classification.")
        print("This is not real transaction data.\n")
        X, y, _ = load_demo_data()
    else:
        X, y, _ = load_csv_data(args.csv, args.target)

    train_and_evaluate(X, y, args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
