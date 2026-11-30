"""Shared utilities for the final-report experiments.

All metrics are computed from *soft* decisions d in [0, 1], the probability
that a record is selected for a call. Deterministic classifiers have d in
{0, 1}; randomized classifiers (ExponentiatedGradient, ThresholdOptimizer)
use their exact selection probabilities, so the reported metrics are the
expected metrics of the randomized policy rather than a single noisy draw.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression

from fairlearn.reductions import (
    ErrorRate,
    ExponentiatedGradient,
    TruePositiveRateParity,
)

from preprocessing import load_data, split_data
from baseline import build_model


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Age-group definitions. "binary" is the cutoff used since the proposal;
# "three" separates the two tails where subscription rates are highest.
GROUP_SCHEMES = {
    "binary": ["Under 40", "40 or older"],
    "three": ["Under 30", "30-59", "60+"],
}

AGE_BANDS = [
    ("<25", 0, 25),
    ("25-29", 25, 30),
    ("30-39", 30, 40),
    ("40-49", 40, 50),
    ("50-59", 50, 60),
    ("60+", 60, 200),
]


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def cutoff_labels(cutoffs):
    """Group labels for a tuple of age cutoffs, e.g. (30, 60) -> <30, 30-59, 60+."""

    edges = [None, *cutoffs, None]
    labels = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo is None:
            labels.append(f"<{hi}")
        elif hi is None:
            labels.append(f"{lo}+")
        else:
            labels.append(f"{lo}-{hi - 1}")

    return labels


def scheme_groups(scheme):
    """Ordered group labels of a named scheme or a tuple of cutoffs."""

    if isinstance(scheme, tuple):
        return cutoff_labels(scheme)

    return GROUP_SCHEMES[scheme]


def assign_groups(age, scheme):
    """Map ages to sensitive groups.

    scheme is "binary", "three", or a tuple of cutoffs such as (30, 60).
    """

    age = np.asarray(age)

    if isinstance(scheme, tuple):
        labels = np.array(cutoff_labels(scheme))
        return labels[np.digitize(age, scheme)]

    if scheme == "binary":
        return np.where(age < 40, "Under 40", "40 or older")

    if scheme == "three":
        return np.select(
            [age < 30, age < 60],
            ["Under 30", "30-59"],
            default="60+",
        )

    raise ValueError(f"Unknown scheme: {scheme}")


def get_splits(seed=42):
    """Load the data and return the stratified 60/20/20 split."""

    df = load_data()
    return split_data(df, random_state=seed, verbose=False)


def features(df, include_age=True):
    """Model inputs X, labels y, and raw ages."""

    X = df.drop(columns=["y", "age_group"])

    if not include_age:
        X = X.drop(columns=["age"])

    return X, df["y"].to_numpy(), df["age"].to_numpy()


def dense(matrix):
    return matrix.toarray() if issparse(matrix) else matrix


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def compute_metrics(y, d, groups, group_order):
    """Utility and Equal Opportunity metrics for soft decisions d."""

    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)

    pos, neg = y.sum(), (1 - y).sum()
    tp, fp = (y * d).sum(), ((1 - y) * d).sum()

    tpr, fpr = tp / pos, fp / neg

    res = {
        "accuracy": (tp + neg - fp) / len(y),
        "balanced_accuracy": (tpr + 1 - fpr) / 2,
        "recall": tpr,
        "precision": tp / (tp + fp) if tp + fp > 0 else np.nan,
        "selection_rate": d.mean(),
    }

    tprs, fprs = [], []

    for g in group_order:
        m = groups == g
        tpr_g = (y * d * m).sum() / (y * m).sum()
        fpr_g = ((1 - y) * d * m).sum() / ((1 - y) * m).sum()
        res[f"TPR[{g}]"] = tpr_g
        res[f"FPR[{g}]"] = fpr_g
        res[f"selection[{g}]"] = d[m].mean()
        tprs.append(tpr_g)
        fprs.append(fpr_g)

    res["TPR_gap"] = max(tprs) - min(tprs)
    res["FPR_gap"] = max(fprs) - min(fprs)

    return res


def bootstrap_weights(n, n_boot=1000, seed=0):
    """Resampling counts (n_boot x n) shared across methods (paired bootstrap)."""

    rng = np.random.default_rng(seed)
    weights = np.empty((n_boot, n), dtype=np.float32)

    for b in range(n_boot):
        weights[b] = np.bincount(rng.integers(0, n, n), minlength=n)

    return weights


def bootstrap_metrics(weights, y, d, groups, group_order):
    """Bootstrap replicates of the key metrics (each an array of length B)."""

    y = np.asarray(y, dtype=np.float32)
    d = np.asarray(d, dtype=np.float32)

    tp = weights @ (y * d)
    fp = weights @ ((1 - y) * d)
    pos = weights @ y
    neg = weights @ (1 - y)

    tpr = tp / pos
    fpr = fp / neg

    out = {
        "recall": tpr,
        "balanced_accuracy": (tpr + 1 - fpr) / 2,
        "precision": tp / np.maximum(tp + fp, 1e-9),
    }

    group_tprs, full_sample = [], []

    for g in group_order:
        m = (groups == g).astype(np.float32)
        tpr_g = (weights @ (y * d * m)) / (weights @ (y * m))
        out[f"TPR[{g}]"] = tpr_g
        out[f"FPR[{g}]"] = (
            (weights @ ((1 - y) * d * m)) / (weights @ ((1 - y) * m))
        )
        group_tprs.append(tpr_g)
        full_sample.append((y * d * m).sum() / (y * m).sum())

    group_tprs = np.vstack(group_tprs)

    # max - min re-selected in every replicate (used for paired changes)
    out["TPR_gap"] = group_tprs.max(axis=0) - group_tprs.min(axis=0)

    # Signed difference between the two groups that are extreme in the
    # full sample. Its CI is the one we report for the gap: re-selecting
    # max/min per replicate biases the interval away from zero, so a CI
    # on "TPR_gap" could never contain 0 even when the true gap is 0.
    hi, lo = int(np.argmax(full_sample)), int(np.argmin(full_sample))
    out["TPR_gap_fixed"] = group_tprs[hi] - group_tprs[lo]

    return out


def ci(values, level=0.95):
    lo, hi = np.percentile(values, [50 * (1 - level), 50 * (1 + level)])
    return lo, hi


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------

def fit_logistic(train, include_age=True):
    """Fitted baseline (include_age=True) or FTU (False) pipeline."""

    X, y, _ = features(train, include_age)
    model = build_model(X)
    model.fit(X, y)

    return model


def score(model, df, include_age=True):
    X, _, _ = features(df, include_age)
    return model.predict_proba(X)[:, 1]


def threshold_for_recall(scores, y, target):
    """Single threshold whose recall on (scores, y) equals the target."""

    return np.quantile(scores[y == 1], 1 - target)


def eo_thresholds(scores, y, groups, target):
    """Equal Opportunity post-processing (Hardt et al., 2016).

    For each group, pick the threshold at which that group's TPR on the
    fitting data equals the common target, so every group reaches the
    same TPR. Sweeping the target traces the EO-constrained frontier.
    """

    return {
        g: np.quantile(scores[(groups == g) & (y == 1)], 1 - target)
        for g in np.unique(groups)
    }


def apply_group_thresholds(scores, groups, thresholds):
    cut = np.array([thresholds[g] for g in groups])
    return (scores >= cut).astype(float)


class EGModel:
    """ExponentiatedGradient (Agarwal et al., 2018) with TPR parity.

    tau sets the operating point through the cost-sensitive objective
    (cost tau for a false positive, 1 - tau for a false negative), which
    is the reduction-friendly analogue of moving the decision threshold
    to tau. tau = 0.5 recovers the plain error rate used in the
    progress report.
    """

    def __init__(self, bound=0.01, tau=0.5, seed=42):
        self.bound = bound
        self.tau = tau
        self.seed = seed

    def fit(self, train, groups):
        X, y, _ = features(train)
        self.pre = build_model(X).named_steps["preprocessor"]
        Z = dense(self.pre.fit_transform(X))

        objective = (
            None if self.tau == 0.5
            else ErrorRate(costs={"fp": self.tau, "fn": 1 - self.tau})
        )

        self.eg = ExponentiatedGradient(
            LogisticRegression(max_iter=1000, random_state=self.seed),
            constraints=TruePositiveRateParity(
                difference_bound=self.bound
            ),
            objective=objective,
            eps=0.01,
            max_iter=50,
        )
        self.eg.fit(Z, y, sensitive_features=groups)

        return self

    def decide(self, df):
        """Exact selection probability of the randomized classifier."""

        X, _, _ = features(df)
        return self.eg._pmf_predict(dense(self.pre.transform(X)))[:, 1]


def eg_for_target_recall(train, val, g_train, y_val, target, bound=0.01,
                         lo=0.02, hi=0.6, tol=0.01, max_steps=10):
    """Bisection on tau so that EG's validation recall is near the target."""

    best = None

    for _ in range(max_steps):
        tau = (lo + hi) / 2
        model = EGModel(bound=bound, tau=tau).fit(train, g_train)
        d = model.decide(val)
        recall = (d * y_val).sum() / y_val.sum()

        if best is None or abs(recall - target) < abs(best[1] - target):
            best = (model, recall)

        if abs(recall - target) <= tol:
            break

        # Higher tau -> fewer positives -> lower recall
        if recall > target:
            lo = tau
        else:
            hi = tau

    return best[0]
