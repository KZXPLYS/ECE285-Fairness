"""Economic view of the fairness interventions.

Profit model. Each call costs c and each subscriber reached is worth v to
the bank. In units of the call cost, with r = v / c,

    profit per 1,000 customers = 1000 * (r * subscribers_reached - calls) / n.

A profit-maximizing bank with calibrated scores calls a customer when the
predicted subscription probability p satisfies r * p >= 1, i.e. p >= 1/r.
This is exactly the cost-sensitive objective used for EG (tau = 1/r).

1. Price of fairness. For each r, every method picks its operating point on
   validation to maximize profit (Baseline: one threshold; EO
   post-processing: a common target TPR; EG: tau from the grid). We report
   test profit and the paired-bootstrap CI of the profit lost relative to
   the baseline.
2. Implied valuations. EO post-processing uses one probability threshold
   per age group. Threshold t means the policy acts as if a subscriber in
   that group were worth 1/t calls, so group thresholds reveal how much
   the fair policy implicitly values a subscriber from each group.
3. Calibration by group, which justifies reading the scores as
   probabilities in (2).

Outputs:
  results/price_of_fairness.csv
  results/eo_group_thresholds.csv
  results/calibration_by_group.csv
"""

import numpy as np
import pandas as pd

from common import (
    GROUP_SCHEMES,
    RESULTS_DIR,
    EGModel,
    apply_group_thresholds,
    assign_groups,
    bootstrap_weights,
    ci,
    compute_metrics,
    eo_thresholds,
    fit_logistic,
    get_splits,
    score,
    threshold_for_recall,
)


TAUS = [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.125, 0.1, 0.075, 0.05]
RATIOS = [1 / t for t in TAUS]  # r = v / c
TARGETS = np.round(np.arange(0.02, 0.99, 0.01), 2)


def profit(y, d, r):
    """Profit per 1,000 customers, in units of the call cost."""

    return 1000 * (r * (y * d).sum() - d.sum()) / len(y)


def boot_profit(weights, y, d, r):
    return 1000 * (weights @ (r * y * d - d)) / weights.sum(axis=1)


if __name__ == "__main__":

    train, val, test = get_splits(42)
    y_val = val["y"].to_numpy().astype(float)
    y_test = test["y"].to_numpy().astype(float)
    weights = bootstrap_weights(len(test), seed=42)

    base = fit_logistic(train)
    s_val, s_test = score(base, val), score(base, test)

    price_rows, thr_rows, cal_rows = [], [], []

    for scheme, order in GROUP_SCHEMES.items():

        g_train = assign_groups(train["age"], scheme)
        g_val = assign_groups(val["age"], scheme)
        g_test = assign_groups(test["age"], scheme)

        # Candidate policies: (validation decisions, test decisions)
        candidates = {"Baseline": [], "EO post-processing": [],
                      "EG (bound 0.01)": []}

        for t in TARGETS:
            thr = threshold_for_recall(s_val, y_val, t)
            candidates["Baseline"].append(
                ((s_val >= thr) * 1.0, (s_test >= thr) * 1.0)
            )
            thr_g = eo_thresholds(s_val, y_val, g_val, t)
            candidates["EO post-processing"].append((
                apply_group_thresholds(s_val, g_val, thr_g),
                apply_group_thresholds(s_test, g_test, thr_g),
            ))

        for tau in TAUS:
            eg = EGModel(bound=0.01, tau=tau).fit(train, g_train)
            candidates["EG (bound 0.01)"].append(
                (eg.decide(val), eg.decide(test))
            )

        for r in RATIOS:

            chosen = {}

            for method, options in candidates.items():
                best = max(options, key=lambda o: profit(y_val, o[0], r))
                chosen[method] = best[1]

            base_boot = boot_profit(weights, y_test, chosen["Baseline"], r)
            base_profit = profit(y_test, chosen["Baseline"], r)

            for method, d in chosen.items():
                m = compute_metrics(y_test, d, g_test, order)
                p = profit(y_test, d, r)
                loss = base_boot - boot_profit(weights, y_test, d, r)
                lo, hi = ci(loss)

                price_rows.append({
                    "scheme": scheme,
                    "value_cost_ratio": r,
                    "method": method,
                    "test_profit_per_1000": p,
                    "profit_loss_vs_baseline": base_profit - p,
                    "profit_loss_lo": lo,
                    "profit_loss_hi": hi,
                    "relative_price": (
                        (base_profit - p) / base_profit
                        if base_profit > 0 else np.nan
                    ),
                    "recall": m["recall"],
                    "precision": m["precision"],
                    "selection_rate": m["selection_rate"],
                    "TPR_gap": m["TPR_gap"],
                    "FPR_gap": m["FPR_gap"],
                })

        # Implied valuations of EO post-processing at 50% recall
        thr_g = eo_thresholds(s_val, y_val, g_val, 0.5)
        single = threshold_for_recall(s_val, y_val, 0.5)
        thr_rows.append({
            "scheme": scheme, "group": "all (Baseline)",
            "threshold": single, "implied_value_cost_ratio": 1 / single,
        })
        for g in order:
            thr_rows.append({
                "scheme": scheme, "group": g, "threshold": thr_g[g],
                "implied_value_cost_ratio": 1 / thr_g[g],
            })

        # Calibration of the baseline scores by group (test set)
        for g in order:
            m = g_test == g
            cal_rows.append({
                "scheme": scheme, "group": g, "records": int(m.sum()),
                "mean_predicted": s_test[m].mean(),
                "observed_rate": y_test[m].mean(),
            })

        print(f"[{scheme}] done")

    price = pd.DataFrame(price_rows)
    price.to_csv(RESULTS_DIR / "price_of_fairness.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(
        RESULTS_DIR / "eo_group_thresholds.csv", index=False
    )
    pd.DataFrame(cal_rows).to_csv(
        RESULTS_DIR / "calibration_by_group.csv", index=False
    )

    view = price[price["scheme"] == "three"]
    print("\nPrice of fairness, three groups (test, per 1,000 customers):")
    print(view[["value_cost_ratio", "method", "test_profit_per_1000",
                "profit_loss_vs_baseline", "profit_loss_lo",
                "profit_loss_hi", "relative_price", "recall",
                "TPR_gap"]].round(3).to_string(index=False))

    print("\nEO group thresholds at 50% recall:")
    print(pd.DataFrame(thr_rows).round(3).to_string(index=False))
    print("\nCalibration by group (baseline, test):")
    print(pd.DataFrame(cal_rows).round(3).to_string(index=False))
