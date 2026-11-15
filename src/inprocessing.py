
from pathlib import Path

import pandas as pd
from scipy.sparse import issparse

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score

from fairlearn.reductions import (
    ExponentiatedGradient,
    TruePositiveRateParity
)

from preprocessing import load_data, split_data
from baseline import (
    prepare_features,
    build_model,
    evaluate_model
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


if __name__ == "__main__":

    # 1. Load and split the same dataset
    df = load_data()
    train, val, test = split_data(df)

    # 2. Prepare features (include age)
    X_train, y_train, age_train = prepare_features(train)
    X_val, y_val, age_val = prepare_features(val)

    # 3. Fit preprocessing on training data only
    pipeline = build_model(X_train)

    preprocessor = pipeline.named_steps["preprocessor"]

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    # Convert sparse matrices to dense arrays
    if issparse(X_train_processed):
        X_train_processed = X_train_processed.toarray()

    if issparse(X_val_processed):
        X_val_processed = X_val_processed.toarray()

    # 4. Define base classifier
    estimator = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    # 5. Define Equal Opportunity constraint
    constraint = TruePositiveRateParity(
        difference_bound=0.01
    )

    # 6. Create in-processing model
    model = ExponentiatedGradient(
        estimator=estimator,
        constraints=constraint,
        eps=0.01,
        max_iter=50
    )

    print("\nTraining ExponentiatedGradient...")
    print("Fairness constraint: TruePositiveRateParity")
    print("Difference bound: 0.01")

    # 7. Train with sensitive group information
    model.fit(
        X_train_processed,
        y_train.to_numpy(),
        sensitive_features=age_train.to_numpy()
    )

    # 8. Predict on validation set
    y_pred = model.predict(
        X_val_processed,
        random_state=42
    )

    # 9. Evaluate the model
    results = evaluate_model(
        y_val,
        y_pred,
        age_val,
        "ExponentiatedGradient"
    )

    results["difference_bound"] = 0.01

    results["precision"] = precision_score(
        y_val, y_pred, zero_division=0
    )

    results["selection_rate"] = y_pred.mean()

    # 10. Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([results]).to_csv(
        RESULTS_DIR / "inprocessing_metrics.csv",
        index=False
    )

    print("\nPrecision:", round(results["precision"], 4))
    print("Selection Rate:", round(
        results["selection_rate"], 4
    ))

    print("\nResults saved to results/inprocessing_metrics.csv")
