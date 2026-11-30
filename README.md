# Evaluating Age Fairness in Bank Telemarketing Prediction

ECE 285 - Ethics and Economics of AI
UC San Diego | Fall 2026

## Team Members

- Chixiao Zhang (Kevin)
- Brandon Tseng

## Project Overview

This project investigates age fairness in bank telemarketing
prediction using the UCI Bank Marketing dataset. Our goal is
to improve fairness across age groups while maintaining
predictive performance under the Equal Opportunity criterion.

## Dataset

- UCI Bank Marketing Dataset (`bank-full.csv`)
- 45,211 records and 16 input features
- Target: term deposit subscription (11.7% positive)
- Call duration excluded to prevent data leakage
- Age groups, two schemes:
  - binary: Under 40 / 40 or older (original proposal)
  - three: Under 30 / 30-59 / 60+ (subscription rate is U-shaped in age)

## Methods

1. Baseline logistic regression
2. Fairness Through Unawareness (FTU): age removed from the inputs
3. Equal Opportunity post-processing (Hardt et al., 2016): one threshold
   per age group, fitted on validation so all groups reach the same TPR;
   also fairlearn's `ThresholdOptimizer` as a reference implementation
4. In-processing with fairlearn `ExponentiatedGradient` and
   `TruePositiveRateParity` (Agarwal et al., 2018); the operating point is
   set through a cost-sensitive objective (false-positive cost tau)

All decision rules are tuned on the validation set and reported on the
held-out test set. Uncertainty: 95% paired bootstrap CIs on the test set
(1,000 resamples) and five random 60/20/20 splits (seeds 42-46).

## Evaluation Metrics

- Accuracy, balanced accuracy, recall, precision, selection rate
- Per-group TPR and FPR
- TPR gap: largest minus smallest group TPR (Equal Opportunity)

## Project Structure

- `data/`: dataset (not tracked)
- `src/`: experiments
  - `preprocessing.py`, `baseline.py`, `fairness_unawareness.py`,
    `inprocessing.py`, `threshold_analysis.py`: progress-report experiments
  - `common.py`: shared metrics, bootstrap, and method implementations
  - `tradeoff_experiment.py`: fairness-utility sweep for all methods
  - `final_evaluation.py`: test-set tables with CIs, five-seed robustness
  - `proxy_analysis.py`: how well the FTU inputs predict age
  - `cutoff_sensitivity.py`: results under 13 age partitions, TPR by age band
  - `policy_analysis.py`: price of fairness under a profit model, implied
    valuations of EO group thresholds, calibration by group
  - `make_figures.py`: report and slide figures
- `results/`: CSV results and `key_findings.md` (numbers for the report);
  `results/figures/`: PDF and PNG figures; `results/figures/slides/`: slide
  versions

## How to Run

Download `bank-full.csv` from the UCI Bank Marketing dataset and place it
in `data/`. Install dependencies with `pip install -r requirements.txt`
(tested with scikit-learn 1.9.1 and fairlearn 0.15.0), then run from `src/`:

```
python tradeoff_experiment.py
python final_evaluation.py
python proxy_analysis.py
python cutoff_sensitivity.py
python policy_analysis.py
python make_figures.py
python make_figures.py --slides
```

The progress-report scripts (`baseline.py`, `fairness_unawareness.py`,
`inprocessing.py`, `threshold_analysis.py`) still run unchanged.

## Main Results (test set, mean +/- std over five splits, 50% recall)

| Groups | Method | Balanced acc. | Precision | TPR gap |
|---|---|---|---|---|
| binary | Baseline | 69.6 +/- 1.2 | 37.0 +/- 2.1 | 2.3 +/- 1.5 pp |
| binary | EO post-processing | 69.6 +/- 1.2 | 37.1 +/- 2.3 | 2.5 +/- 2.2 pp |
| binary | EG (bound 0.01) | 69.5 +/- 1.6 | 36.7 +/- 2.8 | 2.9 +/- 2.6 pp |
| three | Baseline | 69.6 +/- 1.2 | 37.0 +/- 2.1 | 36.0 +/- 5.0 pp |
| three | FTU | 69.6 +/- 1.2 | 36.9 +/- 2.2 | 35.7 +/- 5.0 pp |
| three | EO post-processing | 68.0 +/- 0.9 | 31.6 +/- 2.4 | 9.7 +/- 5.2 pp |
| three | EG (bound 0.01) | 67.3 +/- 0.9 | 28.9 +/- 1.4 | 7.3 +/- 2.7 pp |

With the original under-40 / 40+ split there is no detectable disparity.
Splitting out the two tails reveals a large gap (60+ subscribers are found
far more often than 30-59 subscribers), which both fairness interventions
reduce by 73-80% at a cost of 1.6-2.3 pp balanced accuracy. Removing age (FTU)
does nothing: the remaining features predict 60+ membership with ROC-AUC
0.91 (mainly `job = retired`).

## References

- Hardt, Price & Srebro (2016). Equality of Opportunity in Supervised Learning. NeurIPS.
- Agarwal et al. (2018). A Reductions Approach to Fair Classification. ICML.
- Moro, Rita & Cortez (2014). Bank Marketing. UCI Machine Learning Repository.

Dataset: https://archive.ics.uci.edu/dataset/222/bank+marketing
