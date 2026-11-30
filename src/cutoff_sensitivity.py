"""Sensitivity of the conclusions to how age groups are defined.

The three-group cutoffs (30, 60) were chosen after seeing the U-shaped
subscription rates, so we re-run the 50%-recall comparison under every
partition in a grid chosen a priori: single cutoffs at 30/40/50/60 and
two-cutoff schemes with lower in {25, 30, 35} and upper in {55, 60, 65}.
Each method is re-tuned on validation for each partition (EO and EG use
that partition's groups); the test gap is reported with a 95% bootstrap CI.

We also report the test TPR by fine age band for the main three-group
interventions, a view that does not depend on any single partition.

Outputs:
  results/cutoff_sensitivity.csv
  results/tpr_by_age_band.csv
"""

import numpy as np
import pandas as pd

from common import (
    AGE_BANDS,
    RESULTS_DIR,
    bootstrap_metrics,
    bootstrap_weights,
    ci,
    compute_metrics,
    get_splits,
    scheme_groups,
    assign_groups,
)
from final_evaluation import decisions


SCHEMES = (
    [(30,), (40,), (50,), (60,)]
    + [(lo, hi) for lo in (25, 30, 35) for hi in (55, 60, 65)]
)
METHODS = ["Baseline", "EO post-processing", "EG (bound 0.01)"]


def band_labels(age):
    labels = np.empty(len(age), dtype=object)
    for name, lo, hi in AGE_BANDS:
        labels[(age >= lo) & (age < hi)] = name
    return labels


if __name__ == "__main__":

    train, val, test = get_splits(42)
    y_test = test["y"].to_numpy()
    weights = bootstrap_weights(len(test), seed=42)

    rows = []

    for scheme in SCHEMES:

        order = scheme_groups(scheme)
        out, _, g_test, eg_tau = decisions(
            train, val, test, scheme, "recall50", 42
        )

        for method in METHODS:
            d = np.asarray(out[method][1], dtype=float)
            m = compute_metrics(y_test, d, g_test, order)
            b = bootstrap_metrics(weights, y_test, d, g_test, order)
            lo, hi = ci(b["TPR_gap_fixed"])

            rows.append({
                "cutoffs": "/".join(map(str, scheme)),
                "n_groups": len(order),
                "groups": " | ".join(order),
                "method": method,
                "recall": m["recall"],
                "balanced_accuracy": m["balanced_accuracy"],
                "precision": m["precision"],
                "TPR_gap": m["TPR_gap"],
                "TPR_gap_lo": lo,
                "TPR_gap_hi": hi,
                "group_TPRs": " | ".join(
                    f"{m[f'TPR[{g}]']:.3f}" for g in order
                ),
            })

        last = rows[-3:]
        print(f"cutoffs {scheme}: " + ", ".join(
            f"{r['method'].split(' ')[0]} {100 * r['TPR_gap']:.1f}pp"
            for r in last
        ))

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "cutoff_sensitivity.csv", index=False
    )

    # TPR by fine age band under the main (30, 60) interventions
    out, _, _, _ = decisions(train, val, test, "three", "recall50", 42)
    bands = band_labels(test["age"].to_numpy())
    order = [name for name, _, _ in AGE_BANDS]

    band_rows = []

    for method in METHODS:
        d = np.asarray(out[method][1], dtype=float)
        b = bootstrap_metrics(weights, y_test, d, bands, order)

        for name in order:
            mask = (bands == name) & (y_test == 1)
            tpr = d[mask].mean()
            lo, hi = ci(b[f"TPR[{name}]"])
            band_rows.append({
                "method": method, "age_band": name,
                "positives": int(mask.sum()),
                "TPR": tpr, "TPR_lo": lo, "TPR_hi": hi,
            })

    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(RESULTS_DIR / "tpr_by_age_band.csv", index=False)

    print("\nTest TPR by age band (three-group interventions, 50% recall):")
    print(
        band_df.pivot(index="age_band", columns="method", values="TPR")
        .loc[order].mul(100).round(1).to_string()
    )
