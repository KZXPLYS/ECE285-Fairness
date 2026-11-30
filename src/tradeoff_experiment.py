"""Fairness-utility trade-off sweep for all four methods.

Every decision rule is tuned on the validation set and evaluated once on
the held-out test set, for both age-group schemes:

* Baseline / FTU: one threshold, chosen so validation recall hits a target
  (and, for comparison with EG, fixed thresholds tau).
* EO post-processing (Hardt et al., 2016): one threshold per age group on
  the baseline scores, chosen so every group's validation TPR hits the
  same target.
* ThresholdOptimizer: fairlearn's implementation of Hardt et al. with
  TPR parity, maximizing balanced accuracy (a single operating point).
* ExponentiatedGradient (Agarwal et al., 2018): TPR parity constraint,
  swept over the operating point tau and the difference bound.

Output: results/tradeoff_{scheme}.csv (one row per method/setting/split).
"""

import time

import numpy as np
import pandas as pd

from fairlearn.postprocessing import ThresholdOptimizer

from common import (
    GROUP_SCHEMES,
    RESULTS_DIR,
    EGModel,
    apply_group_thresholds,
    assign_groups,
    bootstrap_metrics,
    bootstrap_weights,
    ci,
    compute_metrics,
    eo_thresholds,
    features,
    fit_logistic,
    get_splits,
    score,
    threshold_for_recall,
)


TARGETS = np.round(np.arange(0.10, 0.91, 0.05), 2)
TAUS = [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.125, 0.1, 0.075, 0.05]
EG_CURVE_BOUNDS = [0.01, 0.05]
EG_SWEEP_BOUNDS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
EG_SWEEP_TAUS = [0.5, 0.2]


def run(scheme, seed=42):

    train, val, test = get_splits(seed)
    order = GROUP_SCHEMES[scheme]

    g_train = assign_groups(train["age"], scheme)
    g_val = assign_groups(val["age"], scheme)
    g_test = assign_groups(test["age"], scheme)

    y_train = train["y"].to_numpy()
    y_val = val["y"].to_numpy()
    y_test = test["y"].to_numpy()

    weights = bootstrap_weights(len(test), seed=seed)
    rows = []

    def record(method, d_val, d_test, target=np.nan, tau=np.nan,
               bound=np.nan, d_train=None):

        splits = [
            ("val", y_val, d_val, g_val),
            ("test", y_test, d_test, g_test),
        ]

        # EG's constraint is enforced on the training data, so its
        # train-set gap shows how well the constraint generalizes.
        if d_train is not None:
            splits.insert(0, ("train", y_train, d_train, g_train))

        for split, y, d, g in splits:
            row = {
                "scheme": scheme,
                "method": method,
                "target_recall": target,
                "tau": tau,
                "bound": bound,
                "split": split,
                **compute_metrics(y, d, g, order),
            }

            if split == "test":
                boot = bootstrap_metrics(weights, y, d, g, order)
                row["TPR_gap_lo"], row["TPR_gap_hi"] = ci(boot["TPR_gap_fixed"])
                for key in ["recall", "balanced_accuracy"]:
                    row[f"{key}_lo"], row[f"{key}_hi"] = ci(boot[key])

            rows.append(row)

    # Unconstrained scores
    base = fit_logistic(train, include_age=True)
    ftu = fit_logistic(train, include_age=False)

    s_base_val, s_base_test = score(base, val), score(base, test)
    s_ftu_val = score(ftu, val, include_age=False)
    s_ftu_test = score(ftu, test, include_age=False)

    # Matched-recall sweep for threshold-based methods
    for t in TARGETS:

        thr = threshold_for_recall(s_base_val, y_val, t)
        record("Baseline", s_base_val >= thr, s_base_test >= thr, target=t)

        thr = threshold_for_recall(s_ftu_val, y_val, t)
        record("FTU", s_ftu_val >= thr, s_ftu_test >= thr, target=t)

        thr_g = eo_thresholds(s_base_val, y_val, g_val, t)
        record(
            "EO post-processing",
            apply_group_thresholds(s_base_val, g_val, thr_g),
            apply_group_thresholds(s_base_test, g_test, thr_g),
            target=t,
        )

    # Fixed thresholds, the unconstrained counterpart of EG at each tau
    for tau in TAUS:
        record("Baseline", s_base_val >= tau, s_base_test >= tau, tau=tau)
        record("FTU", s_ftu_val >= tau, s_ftu_test >= tau, tau=tau)

    # Hardt et al. via fairlearn: maximize balanced accuracy s.t. TPR parity
    X_val, _, _ = features(val)
    X_test, _, _ = features(test)

    opt = ThresholdOptimizer(
        estimator=base,
        constraints="true_positive_rate_parity",
        objective="balanced_accuracy_score",
        prefit=True,
        predict_method="predict_proba",
    )
    opt.fit(X_val, y_val, sensitive_features=g_val)

    record(
        "ThresholdOptimizer",
        opt._pmf_predict(X_val, sensitive_features=g_val)[:, 1],
        opt._pmf_predict(X_test, sensitive_features=g_test)[:, 1],
    )

    # ExponentiatedGradient: operating-point curves and bound sweeps
    settings = {(b, tau) for b in EG_CURVE_BOUNDS for tau in TAUS}
    settings |= {(b, tau) for b in EG_SWEEP_BOUNDS for tau in EG_SWEEP_TAUS}

    for bound, tau in sorted(settings):
        start = time.time()
        model = EGModel(bound=bound, tau=tau, seed=seed).fit(train, g_train)
        record(
            "EG", model.decide(val), model.decide(test),
            tau=tau, bound=bound, d_train=model.decide(train),
        )
        print(f"  [{scheme}] EG bound={bound} tau={tau} "
              f"({time.time() - start:.1f}s)")

    return pd.DataFrame(rows)


if __name__ == "__main__":

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for scheme in GROUP_SCHEMES:

        print(f"\nRunning trade-off sweep: {scheme} age groups")
        results = run(scheme)
        results.to_csv(RESULTS_DIR / f"tradeoff_{scheme}.csv", index=False)

        test = results[results["split"] == "test"]
        view = test[test["target_recall"].isin([0.2, 0.5, 0.7])]
        cols = ["method", "target_recall", "recall", "balanced_accuracy",
                "TPR_gap", "TPR_gap_lo", "TPR_gap_hi"]
        print(view[cols].round(4).to_string(index=False))

        print(f"Saved results/tradeoff_{scheme}.csv")
