"""Limits of fairness through unawareness: is age recoverable?

FTU removes the age column, but other inputs (job = retired or student,
marital status, balance, ...) may encode it. We train a logistic
regression on exactly the FTU inputs to predict age-group membership and
report its test ROC-AUC (0.5 = no age information, 1.0 = age fully
recoverable). We also measure how similar the baseline and FTU scores
are, since a near-identical FTU model cannot change group outcomes much.

Outputs:
  results/proxy_auc.csv
  results/proxy_top_features.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import RESULTS_DIR, features, fit_logistic, get_splits, score
from baseline import build_model


TARGETS = {
    "Age 40 or older": lambda age: age >= 40,
    "Age 60+": lambda age: age >= 60,
    "Age under 30": lambda age: age < 30,
}


if __name__ == "__main__":

    train, val, test = get_splits(42)

    X_train, _, age_train = features(train, include_age=False)
    X_test, _, age_test = features(test, include_age=False)

    auc_rows, coef_rows = [], []

    for name, rule in TARGETS.items():

        model = build_model(X_train)
        model.fit(X_train, rule(age_train).astype(int))

        prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(rule(age_test).astype(int), prob)

        auc_rows.append({
            "target": name,
            "test_prevalence": rule(age_test).mean(),
            "test_roc_auc": auc,
        })

        names = model.named_steps["preprocessor"].get_feature_names_out()
        coefs = model.named_steps["classifier"].coef_[0]

        for i in np.argsort(-np.abs(coefs))[:8]:
            coef_rows.append({
                "target": name,
                "feature": names[i].split("__", 1)[-1],
                "coefficient": coefs[i],
            })

        print(f"{name:<18} ROC-AUC from FTU inputs: {auc:.3f}")

    # How different are the baseline and FTU models in practice?
    base = fit_logistic(train, include_age=True)
    ftu = fit_logistic(train, include_age=False)

    sb = score(base, test)
    sf = score(ftu, test, include_age=False)

    names = base.named_steps["preprocessor"].get_feature_names_out()
    coefs = base.named_steps["classifier"].coef_[0]
    age_coef = coefs[list(names).index("numeric__age")]

    auc_rows.append({
        "target": "Baseline vs FTU score correlation (Pearson)",
        "test_prevalence": np.nan,
        "test_roc_auc": np.corrcoef(sb, sf)[0, 1],
    })
    auc_rows.append({
        "target": "Baseline vs FTU decision agreement at threshold 0.5",
        "test_prevalence": np.nan,
        "test_roc_auc": ((sb >= 0.5) == (sf >= 0.5)).mean(),
    })
    auc_rows.append({
        "target": "Baseline coefficient on standardized age",
        "test_prevalence": np.nan,
        "test_roc_auc": age_coef,
    })

    print(f"Baseline/FTU score correlation: {auc_rows[-3]['test_roc_auc']:.4f}")
    print(f"Decision agreement at 0.5:      {auc_rows[-2]['test_roc_auc']:.4f}")
    print(f"Baseline age coefficient:       {age_coef:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(auc_rows).rename(columns={"test_roc_auc": "value"}).to_csv(
        RESULTS_DIR / "proxy_auc.csv", index=False
    )
    pd.DataFrame(coef_rows).to_csv(
        RESULTS_DIR / "proxy_top_features.csv", index=False
    )

    print("\nTop proxy features:")
    print(pd.DataFrame(coef_rows).round(3).to_string(index=False))
