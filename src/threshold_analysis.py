
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score, roc_auc_score, average_precision_score

from preprocessing import load_data, split_data
from baseline import (
    prepare_features,
    build_model,
    evaluate_model
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


if __name__ == "__main__":

    # 1. Load and split the dataset
    df = load_data()
    train, val, test = split_data(df)

    # 2. Prepare features (include age)
    X_train, y_train, age_train = prepare_features(train)
    X_val, y_val, age_val = prepare_features(val)

    # 3. Train the baseline model
    print("\nTraining Baseline Logistic Regression...")

    model = build_model(X_train)
    model.fit(X_train, y_train)

    # 4. Get predicted probabilities
    y_prob = model.predict_proba(X_val)[:, 1]

    # Threshold-independent metrics
    print("\nROC-AUC:", round(
        roc_auc_score(y_val, y_prob), 4
    ))

    print("Average Precision:", round(
        average_precision_score(y_val, y_prob), 4
    ))

    # 5. Test different thresholds
    thresholds = [0.50, 0.40, 0.30, 0.20, 0.10]

    all_results = []

    for threshold in thresholds:

        print("\n" + "=" * 60)
        print(f"THRESHOLD = {threshold}")
        print("=" * 60)

        # Convert probabilities into predictions
        y_pred = (y_prob >= threshold).astype(int)

        # Evaluate accuracy and fairness
        metrics = evaluate_model(
            y_val,
            y_pred,
            age_val,
            f"Baseline (threshold={threshold})"
        )

        metrics["threshold"] = threshold

        metrics["precision"] = precision_score(
            y_val, y_pred, zero_division=0
        )

        metrics["selection_rate"] = y_pred.mean()

        all_results.append(metrics)

    # 6. Create comparison table
    results_df = pd.DataFrame(all_results)

    columns = [
        "threshold",
        "accuracy",
        "balanced_accuracy",
        "overall_recall",
        "precision",
        "selection_rate",
        "TPR_under40",
        "TPR_40plus",
        "FPR_under40",
        "FPR_40plus",
        "TPR_gap"
    ]

    print("\n" + "=" * 100)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 100)

    print(
        results_df[columns].round(4).to_string(
            index=False
        )
    )

    # 7. Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df[columns].to_csv(
        RESULTS_DIR / "threshold_metrics.csv",
        index=False
    )

    print("\nResults saved to results/threshold_metrics.csv")
