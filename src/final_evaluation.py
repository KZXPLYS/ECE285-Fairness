"""Held-out test evaluation of the selected configurations.

Two operating points, both fixed using the validation set only:

* default  - the progress-report configurations (threshold 0.5; EG with
             bound 0.01 and the plain error rate). EO post-processing
             targets the baseline's validation recall at threshold 0.5.
* recall50 - every method tuned on validation to reach 50% recall, i.e.
             the campaign reaches half of the would-be subscribers.

For the main split (seed 42) we report 95% bootstrap CIs on the test set
and a paired bootstrap CI for each method's change in TPR gap relative to
the baseline. The whole pipeline is then repeated on five random splits
(seeds 42-46) to measure variation from data splitting and training.

Outputs:
  results/final_test_{scheme}.csv   main table with CIs (seed 42)
  results/seed_robustness.csv       per-seed test metrics
  results/seed_summary.csv          mean and std across seeds
"""

import numpy as np
import pandas as pd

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
    eg_for_target_recall,
    eo_thresholds,
    fit_logistic,
    get_splits,
    score,
    threshold_for_recall,
)


SEEDS = [42, 43, 44, 45, 46]
POINTS = ["default", "recall50"]
METHODS = ["Baseline", "FTU", "EO post-processing", "EG (bound 0.01)"]


def decisions(train, val, test, scheme, point, seed):
    """Validation and test decisions of the four methods."""

    g_train = assign_groups(train["age"], scheme)
    g_val = assign_groups(val["age"], scheme)
    g_test = assign_groups(test["age"], scheme)
    y_val = val["y"].to_numpy()

    base = fit_logistic(train, include_age=True)
    ftu = fit_logistic(train, include_age=False)

    sb_val, sb_test = score(base, val), score(base, test)
    sf_val = score(ftu, val, include_age=False)
    sf_test = score(ftu, test, include_age=False)

    out = {}

    if point == "default":
        out["Baseline"] = (sb_val >= 0.5, sb_test >= 0.5)
        out["FTU"] = (sf_val >= 0.5, sf_test >= 0.5)
        target = (sb_val >= 0.5)[y_val == 1].mean()
        eg = EGModel(bound=0.01, tau=0.5, seed=seed).fit(train, g_train)

    else:
        target = 0.5
        thr = threshold_for_recall(sb_val, y_val, target)
        out["Baseline"] = (sb_val >= thr, sb_test >= thr)
        thr = threshold_for_recall(sf_val, y_val, target)
        out["FTU"] = (sf_val >= thr, sf_test >= thr)
        eg = eg_for_target_recall(train, val, g_train, y_val, target)

    thr_g = eo_thresholds(sb_val, y_val, g_val, target)
    out["EO post-processing"] = (
        apply_group_thresholds(sb_val, g_val, thr_g),
        apply_group_thresholds(sb_test, g_test, thr_g),
    )

    out["EG (bound 0.01)"] = (eg.decide(val), eg.decide(test))

    return out, g_val, g_test, eg.tau


if __name__ == "__main__":

    seed_rows = []

    for scheme, order in GROUP_SCHEMES.items():

        main_rows = []

        for seed in SEEDS:

            train, val, test = get_splits(seed)
            y_val = val["y"].to_numpy()
            y_test = test["y"].to_numpy()

            if seed == SEEDS[0]:
                weights = bootstrap_weights(len(test), seed=seed)

            for point in POINTS:

                out, g_val, g_test, eg_tau = decisions(
                    train, val, test, scheme, point, seed
                )

                boot = {}

                for method in METHODS:

                    d_val, d_test = out[method]
                    d_val = np.asarray(d_val, dtype=float)
                    d_test = np.asarray(d_test, dtype=float)

                    metrics = compute_metrics(y_test, d_test, g_test, order)
                    val_recall = (d_val * y_val).sum() / y_val.sum()

                    seed_rows.append({
                        "scheme": scheme, "seed": seed, "point": point,
                        "method": method, "val_recall": val_recall,
                        **metrics,
                    })

                    if seed != SEEDS[0]:
                        continue

                    boot[method] = bootstrap_metrics(
                        weights, y_test, d_test, g_test, order
                    )
                    b = boot[method]

                    row = {
                        "scheme": scheme, "point": point, "method": method,
                        "val_recall": val_recall,
                        "eg_tau": eg_tau if method.startswith("EG") else np.nan,
                        **metrics,
                    }

                    keys = ["recall", "balanced_accuracy"]
                    keys += [f"TPR[{g}]" for g in order]
                    keys += [f"FPR[{g}]" for g in order]

                    for key in keys:
                        row[f"{key}_lo"], row[f"{key}_hi"] = ci(b[key])

                    row["TPR_gap_lo"], row["TPR_gap_hi"] = ci(b["TPR_gap_fixed"])

                    # Paired bootstrap: same resamples for every method
                    delta = b["TPR_gap"] - boot["Baseline"]["TPR_gap"]
                    row["gap_change_lo"], row["gap_change_hi"] = ci(delta)

                    main_rows.append(row)

            print(f"[{scheme}] seed {seed} done")

        main = pd.DataFrame(main_rows)

        # Point estimate of the paired change, computed per operating point
        base_gap = (
            main[main["method"] == "Baseline"]
            .set_index("point")["TPR_gap"]
        )
        main["gap_change_vs_baseline"] = (
            main["TPR_gap"] - main["point"].map(base_gap)
        )

        main.to_csv(RESULTS_DIR / f"final_test_{scheme}.csv", index=False)

        cols = ["point", "method", "val_recall", "recall",
                "balanced_accuracy", "TPR_gap", "TPR_gap_lo", "TPR_gap_hi",
                "gap_change_vs_baseline", "gap_change_lo", "gap_change_hi"]

        print(f"\nTest results ({scheme} age groups, seed 42)")
        print(main[cols].round(4).to_string(index=False))

    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(RESULTS_DIR / "seed_robustness.csv", index=False)

    summary = (
        seeds.groupby(["scheme", "point", "method"], sort=False)
        [["recall", "balanced_accuracy", "precision", "TPR_gap"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(
        RESULTS_DIR / "seed_summary.csv", index=False
    )

    print("\nAcross 5 random splits (test set):")
    print(summary.round(4).to_string())
