
from pathlib import Path

import pandas as pd

from preprocessing import load_data, split_data

from baseline import (
    prepare_features,
    build_model,
    evaluate_model
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


if __name__ == "__main__":

    # Load and split the same dataset
    df = load_data()
    train, val, test = split_data(df)

    # Remove age from model inputs
    X_train, y_train, age_train = prepare_features(
        train,
        include_age=False
    )

    X_val, y_val, age_val = prepare_features(
        val,
        include_age=False
    )

    print("\nTraining Fairness Through Unawareness...")

    print(f"Number of input features: {X_train.shape[1]}")
    print(f"Age included: {'age' in X_train.columns}")

    # Train logistic regression without age
    model = build_model(X_train)
    model.fit(X_train, y_train)

    # Predict on the validation set
    y_pred = model.predict(X_val)

    # Evaluate performance and fairness
    results = evaluate_model(
        y_val,
        y_pred,
        age_val,
        "Fairness Through Unawareness"
    )

    # Save FTU metrics
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([results]).to_csv(
        RESULTS_DIR / "ftu_metrics.csv",
        index=False
    )

    print("\nResults saved to results/ftu_metrics.csv")

    # Compare with baseline
    baseline_path = RESULTS_DIR / "baseline_metrics.csv"

    if baseline_path.exists():

        baseline_results = pd.read_csv(baseline_path)

        comparison = pd.concat(
            [baseline_results, pd.DataFrame([results])],
            ignore_index=True
        )

        comparison.to_csv(
            RESULTS_DIR / "comparison_metrics.csv",
            index=False
        )

        print("\n" + "=" * 60)
        print("BASELINE VS FTU COMPARISON")
        print("=" * 60)

        columns = [
            "model",
            "accuracy",
            "balanced_accuracy",
            "overall_recall",
            "TPR_under40",
            "TPR_40plus",
            "TPR_gap"
        ]

        print(
            comparison[columns].round(4).to_string(
                index=False
            )
        )
