
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix
)

from preprocessing import load_data, split_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def prepare_features(df, include_age=True):
    """Separate features, labels, and sensitive groups."""

    y = df["y"]
    age_group = df["age_group"]

    X = df.drop(columns=["y", "age_group"])

    if not include_age:
        X = X.drop(columns=["age"])

    return X, y, age_group


def build_model(X):
    """Build the preprocessing and logistic regression pipeline."""

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    return model


def evaluate_model(y_true, y_pred, age_group, model_name):
    """Calculate predictive performance and fairness metrics."""

    results = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "overall_recall": recall_score(
            y_true, y_pred, zero_division=0
        )
    }

    for group, label in [
        ("Under 40", "under40"),
        ("40 or older", "40plus")
    ]:

        mask = age_group == group

        tn, fp, fn, tp = confusion_matrix(
            y_true[mask],
            y_pred[mask],
            labels=[0, 1]
        ).ravel()

        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)

        results[f"TPR_{label}"] = tpr
        results[f"FPR_{label}"] = fpr

        print(f"\n{group}:")
        print(f"TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
        print(f"TPR: {tpr:.4f}")
        print(f"FPR: {fpr:.4f}")

    results["TPR_gap"] = abs(
        results["TPR_under40"] - results["TPR_40plus"]
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(f"Accuracy:          {results['accuracy']:.4f}")
    print(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}")
    print(f"Overall Recall:    {results['overall_recall']:.4f}")
    print(f"TPR Gap:           {results['TPR_gap']:.4f}")

    return results


if __name__ == "__main__":

    # Load and split the dataset
    df = load_data()
    train, val, test = split_data(df)

    # Baseline model includes age
    X_train, y_train, age_train = prepare_features(train)
    X_val, y_val, age_val = prepare_features(val)

    # Train the model
    print("\nTraining Baseline Logistic Regression...")

    model = build_model(X_train)
    model.fit(X_train, y_train)

    # Predict on validation set
    y_pred = model.predict(X_val)

    # Evaluate model
    results = evaluate_model(
        y_val,
        y_pred,
        age_val,
        "Baseline Logistic Regression"
    )

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([results]).to_csv(
        RESULTS_DIR / "baseline_metrics.csv",
        index=False
    )

    print("\nResults saved to results/baseline_metrics.csv")
