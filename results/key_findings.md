# Key findings for the final report and slides

All numbers are test-set results (9,043 records, seed 42) unless marked
"5 splits" (mean ± std over seeds 42-46). Every decision rule (thresholds,
group thresholds, EG operating point) was tuned on validation only.
Rates are in %, gaps in percentage points (pp). Brackets are 95% bootstrap CIs.

## Protocol (Methods section)

- Logistic regression on 15 features (call duration removed), 60/20/20 split
  stratified by age group × outcome.
- Four methods:
  - **Baseline**
  - **FTU** (age removed)
  - **EO post-processing** (Hardt et al., 2016), with group thresholds fit on
    validation so every group reaches the same TPR. Fairlearn's
    `ThresholdOptimizer` was run as a cross-check.
  - **ExponentiatedGradient** with `TruePositiveRateParity` (Agarwal et al.,
    2018), bound 0.01. The operating point is set by a cost-sensitive
    objective (FP cost τ, FN cost 1-τ).
- Randomized classifiers (EG, ThresholdOptimizer) are evaluated by their exact
  selection probabilities rather than a single random draw.
- Two operating points:
  - **default**: threshold 0.5, as in the progress report.
  - **50% recall**: every method reaches 50% recall on validation, so the
    campaign reaches half of all would-be subscribers.
- Gap CI: signed difference between the two most extreme groups. This avoids
  the upward bias of bootstrapping max-min directly.
- Change vs baseline: paired bootstrap, with the same resamples for every
  method.

## Finding 1: with the original under-40 / 40+ split, there is no detectable disparity

| 50% recall | Bal. acc. | Recall | TPR <40 | TPR 40+ | Gap [95% CI] |
|---|---|---|---|---|---|
| Baseline | 67.9 | 45.0 | 43.8 | 46.4 | 2.6 [-3.0, 8.6] |
| FTU | 67.8 | 44.7 | 44.2 | 45.4 | 1.2 [-4.4, 7.4] |
| EO post-processing | 67.8 | 44.7 | 44.4 | 45.0 | 0.6 [-5.1, 6.8] |
| EG (0.01) | 67.3 | 43.6 | 42.0 | 45.4 | 3.4 [-2.2, 9.3] |

- Every CI contains 0, and none of the paired changes vs the baseline is
  significant. Over the 5 splits, the gap is 2-3 pp for every method.
- The progress-report claim that FTU and EG reduce the gap (1.63 → 1.25 → 1.03
  pp) is within noise. A 95% CI on a single gap is about ±5 pp with ~500
  positives per group.
- Reason: base rates are 12.2% vs 11.2%, nearly equal (Fig. 1).

## Finding 2: subscription is U-shaped in age, and a three-group view exposes a large gap

- Subscription rate by age band:

  | <25 | 25-29 | 30-39 | 40-49 | 50-59 | 60+ |
  |---|---|---|---|---|---|
  | 25.6% | 16.2% | 10.6% | 9.1% | 9.3% | 33.6% |

  The 40 cutoff averages each high tail with a low middle band (Fig. 1).
- Three groups (<30 / 30-59 / 60+), baseline at 50% recall:
  - TPR: 60.3 / **37.0** / **72.8**.
  - Gap: **35.8 pp [27.1, 44.3]**. Over 5 splits: 36.0 ± 5.0.
- At the default threshold the gap is 18.1 [9.7, 26.5]. It is largest at
  mid-range recall (Fig. 2).
- Subscribers aged 30-59 are much less likely to be reached than subscribers
  in the two tails.
- Connection to the impossibility results (Kleinberg et al., 2017;
  Chouldechova, 2017): when base rates differ, a score that is accurate within
  each group yields unequal TPRs at a shared threshold.

## Finding 3: removing age (FTU) changes nothing, because age is recoverable

- The FTU inputs alone predict age-group membership on test:

  | Target | ROC-AUC |
  |---|---|
  | 60+ | **0.91** |
  | under 30 | 0.85 |
  | 40+ | 0.78 |

- The strongest proxies are `job = retired`, `job = student` and
  `marital = single`.
- The baseline barely uses the age column itself (coefficient on standardized
  age: 0.03). Baseline and FTU scores correlate at r = 0.9999, and decisions
  agree on 99.94% of records.
- Three groups at 50% recall: FTU gap 35.3 vs baseline 35.8. Paired change:
  -0.5 [-2.5, 0.9].

## Finding 4: EO post-processing and EG reduce the three-group gap by 63-84%, at a real cost

Three groups at 50% recall:

| Method | Bal. acc. | Precision | Selected | TPR <30 / 30-59 / 60+ | Gap [CI] | Δ vs baseline [CI] |
|---|---|---|---|---|---|---|
| Baseline | 67.9 | 39.1 | 13.4 | 60.3 / 37.0 / 72.8 | 35.8 [27.1, 44.3] | |
| EO post-proc. | 67.1 | 33.8 | 15.9 | 54.5 / 44.8 / 41.2 | 13.3 [1.8, 23.6] | -22.5 [-36.4, -6.5] |
| EG (0.01) | 66.6 | 29.9 | 18.8 | 47.5 / 47.4 / 53.4 | 5.9 [-2.4, 14.3] | -29.9 [-36.7, -18.9] |

- Over 5 splits:

  | Method | Gap | Bal. acc. | Precision |
  |---|---|---|---|
  | Baseline | 36.0 ± 5.0 | 69.6 ± 1.2 | 37.0 ± 2.1 |
  | EO | 9.7 ± 5.2 | 68.0 ± 0.9 | 31.6 ± 2.4 |
  | EG | 7.3 ± 2.7 | 67.3 ± 0.9 | 28.9 ± 1.4 |

- **Cost:**
  - Balanced accuracy drops by only 1-2 pp.
  - Precision drops 5-9 pp, so the bank makes more calls per subscriber
    found: 2.6 → 3.0 (EO) → 3.3 (EG).
  - Selection rate rises from 13.4% to 15.9-18.8%, which is a heavier outreach
    burden.
- **Levelling down** (an ethics point for the discussion):
  - EO cuts the 60+ TPR from 72.8 to 41.2, while 30-59 rises only from 37.0
    to 44.8.
  - EG lowers the TPR of <30 (60.3 → 47.5) and 60+ (72.8 → 53.4) and raises
    30-59 (37.0 → 47.4).
  - Parity is reached partly by finding fewer subscribers in the
    best-served groups (Mittelstadt et al., 2023).
- In the trade-off sweep (Fig. 2), EG has the lowest gap over most of the
  recall range. The fairlearn `ThresholdOptimizer` (max balanced accuracy)
  lands at recall 49.4 with a gap of 12.9, consistent with our EO
  implementation.

## Finding 5: fairness that holds on the fitting data does not fully carry over to test

- EO post-processing has a gap of ≈0 by construction on validation (where its
  thresholds are fit). On test the gap is 2.3-13.3 pp.
- EG keeps its training gap at 1.4 pp (three groups). On test the gap is
  1.8-12.3 pp, depending on τ.
- The cause is that the 60+ group has only 114 test positives (and 127 in
  validation), so group thresholds and constraints are estimated noisily.
  This matches the 1/√n_group generalization terms in Agarwal et al. (2018)
  and the finite-sample critique of post-processing in Woodworth et al.
  (2017).
- EG uses the 27k training set, while EO uses only the 9k validation set, so
  EG generalizes somewhat better. Its gap varies less across the 5 splits:
  std 2.7 vs 5.2.

## Finding 6: the EG bound sweep (τ = 0.2, Fig. 5)

| Bound | Gap | Recall |
|---|---|---|
| 0.2 | 31.9 | 39.6 |
| 0.1 | 23.2 | 38.0 |
| 0.05 | 17.3 | 36.1 |
| 0.01 | 9.9 | 34.3 |
| 0.002 | 10.8 | 34.6 |

- For three groups, the gap falls as the bound tightens, while recall falls
  from 40.6 (unconstrained) to about 34.5.
- Below 0.01 there is no further gain on test, because generalization error
  dominates.
- For two groups, the bound has almost no effect: the constraint is barely
  active.

## Finding 7: the conclusion does not depend on the choice of 30/60 (Fig. 6, Fig. 7)

The 30/60 cutoffs were chosen after seeing the base rates. To check that this
choice does not drive the result, we re-ran the 50%-recall comparison on a
grid of partitions fixed in advance: single cutoffs at 30/40/50/60, plus every
two-cutoff scheme with lower ∈ {25, 30, 35} and upper ∈ {55, 60, 65}. Every
method was re-tuned on validation for each partition.

| Cutoffs | Baseline gap [CI] | EO | EG |
|---|---|---|---|
| 40 (proposal) | 2.6 [-3.0, 8.6] | 0.6 | 3.4 |
| 50 | 8.7 [2.2, 15.5] | 2.6 | 2.4 |
| 30 | 18.6 [10.9, 25.8] | 11.3 | 0.6 |
| 60 | 31.1 [22.6, 39.6] | 5.7 | 4.5 |
| 9 two-cutoff schemes | 25.3-42.9 (all CIs above 17) | 3.5-13.3 | 0.9-19.8 |

- Any partition that isolates a tail (under 30 or 60+) shows a large,
  significant baseline gap. The proposal's cutoff at 40 is the one partition
  where the disparity disappears.
- Both interventions reduce the gap under every partition.
- EG is weak when the youngest group is under 25 (gap 15.9-19.8). That group
  has only 44 test subscribers, which is the same small-group generalization
  problem as in Finding 5.
- Partition-free view, test TPR by age band at 50% recall
  (<25 / 25-29 / 30-39 / 40-49 / 50-59 / 60+):

  | Method | <25 | 25-29 | 30-39 | 40-49 | 50-59 | 60+ | Spread |
  |---|---|---|---|---|---|---|---|
  | Baseline | 77.3 | 55.2 | 35.6 | 40.2 | 35.9 | 72.8 | 41.7 pp |
  | EO | 61.4 | 52.4 | 43.8 | 47.9 | 42.9 | 41.2 | 20.2 pp |
  | EG | 49.3 | 46.9 | 44.3 | 54.9 | 44.5 | 53.4 | 10.6 pp |

  The baseline's U-shape mirrors the base rates. Group-level fixes flatten it,
  but EO leaves a within-group difference: the <25 band is still well above
  the middle bands.

## Finding 8: the same intervention also cuts an outreach burden that falls on older customers (Fig. 8)

At 50% recall (three groups), how many non-subscribers get called (FPR):

| Method | FPR <30 | FPR 30-59 | FPR 60+ | FPR gap |
|---|---|---|---|---|
| Baseline | 18.4 | 6.8 | **47.0 [40.4, 53.2]** | 40.1 |
| EO | 16.1 | 11.2 | 18.7 [13.5, 23.7] | 7.5 |
| EG | 16.4 | 14.2 | 29.5 [25.0, 34.7] | 15.2 |

- The baseline calls **55.5% of all 60+ customers**, compared with 9.8% of
  customers aged 30-59. Nearly half of the older customers who will not
  subscribe still get a call.
- Viewed as opportunity (TPR), EO helps 30-59 subscribers. Viewed as burden
  (FPR), EO reduces unwanted calls to customers aged 60+. The same
  intervention can therefore be justified, or criticized, from both sides.
  Which reading applies depends on whether a call is a benefit or an
  intrusion.

## Finding 9: economics, the price of fairness and the valuations it implies (Fig. 9)

**Profit model.** A call costs c, and a subscriber reached is worth v. With
r = v/c, profit per 1,000 customers = 1000·(r·subscribers reached − calls)/n,
in units of the call cost. Each method picks its profit-maximizing operating
point on validation. Profit is evaluated on test, and the loss is computed
with a paired bootstrap.

**Price of fairness.**
- For r between 3.3 and 13.3, both fair policies lose a significant amount
  of profit:
  - EO: 5.8-15.4% (up to 44 call-cost units per 1,000 customers)
  - EG: 5.4-23.0% (up to 51 units)
- At the extremes (r = 2: almost nobody worth calling; r = 20: almost
  everybody worth calling) the loss is not significant.
- What the price buys: the baseline gap of 29-37 pp falls to 4-11 pp.

**Implied valuations.** EO post-processing (three groups, 50% recall) uses
one probability threshold per group. A threshold t means the policy calls
whenever p ≥ t, which is profit-optimal only if a subscriber is worth 1/t
calls.

| Group | Threshold | Implied value of a subscriber |
|---|---|---|
| Baseline (all groups) | 0.176 | 5.7 calls |
| 30-59 | 0.147 | 6.8 calls |
| <30 | 0.198 | 5.1 calls |
| 60+ | 0.409 | **2.4 calls** |

- Equal Opportunity therefore implicitly values a 30-59 subscriber 2.8×
  more than a 60+ subscriber.
- Concretely, a 60+ customer with a 35% chance of subscribing is not
  called, while a 45-year-old with a 15% chance is.
- This tension with individual fairness ("treat like cases alike") and with
  disparate treatment is the cost of group parity, stated in money.
- The scores are roughly calibrated within each group, so they can be read
  as probabilities:

  | Group | Predicted rate | Observed rate |
  |---|---|---|
  | 30-59 | 10.4% | 9.9% |
  | <30 | 15.8% | 17.5% |
  | 60+ | 29.2% | 33.1% |

## Comparison with related work (required by the rubric)

- **Hardt et al. (2016):** post-processing is simple and can always hit EO
  exactly on the data it is fit on. We confirm this on validation, but with a
  small protected group the test-set parity is much looser. The method also
  needs the age group at decision time, which is disparate treatment
  (Lipton et al., 2018).
- **Agarwal et al. (2018):** they report that EG matches or beats
  post-processing on fairness-accuracy trade-offs. We see the same: a lower
  and more stable gap at matched recall, at a small extra cost in balanced
  accuracy.
- **Dwork et al. (2012) and Pedreshi et al. (2008):** unawareness fails
  because of redundant encodings. We confirm this directly (AUC 0.91 for 60+).
- **Moro et al. (2014):** they studied predictive accuracy on this dataset
  and did not evaluate group fairness. Our finding that the subgroup
  definition decides whether a disparity is visible at all is new for this
  dataset.

## Ethical discussion pointers

1. **Is being selected a benefit or a burden?**
   - Equal Opportunity treats selection as a benefit: qualified people should
     be reached equally, as in Hardt's lending example.
   - In telemarketing, a call is an offer, but it is also an unsolicited
     intrusion.
   - The baseline calls 55.5% of customers aged 60+, and 47% of the 60+
     non-subscribers (Finding 8). This raises concerns about aggressive
     selling of financial products to older people.
   - EO post-processing happens to fix both: it raises 30-59 TPR and cuts
     60+ FPR. Reporting both TPR and FPR gaps makes the trade-off visible.
2. **Group parity has a price, and it is a valuation.**
   - Equal Opportunity costs a profit-maximizing bank 5-23% of profit
     (Finding 9).
   - It implicitly values a 30-59 subscriber 2.8× more than a 60+ one.
   - Whether that is acceptable is a normative choice the bank should make
     explicitly, not something to leave to a default threshold.
3. **How groups are defined is a value-laden choice.** The same model looks
   fair under one age split and very unfair under another. Audits should
   report several partitions, or use a continuous or intersectional analysis.
4. **Unawareness is not a remedy.** It gives an appearance of compliance while
   leaving outcomes unchanged.
5. **Levelling down and costs.** Parity was reached partly by serving the 60+
   group worse, and through more calls. Who bears that cost?
6. **Uncertainty must be reported.** Small groups make fairness estimates
   noisy. Without CIs, the progress-report conclusion would have been wrong.

## Limitations

- One dataset: one Portuguese bank, 2008-2010.
- Logistic regression only.
- Labels exist only for customers who were called (selection bias).
- Outcomes are historical subscriptions, not causal effects of a call.
- Small 60+ group.
- The 30/60 cutoffs were chosen after looking at base rates. Finding 7 shows
  the conclusion holds across 13 partitions fixed in advance.
- The profit model is stylized: one value per subscriber, one cost per call,
  and no long-run customer value.

## Figures (`results/figures/`, PDF for LaTeX, PNG for slides)

| Figure | Content | Suggested use |
|---|---|---|
| fig1_age_bands | U-shaped subscription rate, 40 cutoff marked | Intro/data, slide 3 |
| fig2_tradeoff | TPR gap vs recall, all methods, both schemes | Main result |
| fig3_group_tpr | Per-group TPR at 50% recall with CIs | Levelling-down discussion |
| fig4_gap_ci | Gap CIs, both operating points | Uncertainty / Finding 1 |
| fig5_eg_bound | EG bound sweep, gap and recall | Appendix or backup slide |
| fig0_pipeline | Train / validation / test pipeline of the four methods | Methods flowchart (rubric), slide 4 |
| fig6_cutoff_sensitivity | Gap under 13 age partitions | Robustness; key Q&A backup |
| fig7_tpr_by_age | TPR by age band, no partition needed | Robustness / appendix |
| fig8_opportunity_burden | Per-group TPR vs FPR | Ethics slide |
| fig9_price_of_fairness | Profit lost and gap vs value/cost ratio | Economics slide |
| fig10_proxy | ROC-AUC of predicting age from FTU inputs | FTU slide |

Slide versions with larger text and no footnotes are in
`results/figures/slides/` (PNG).

## Data files

- `tradeoff_{binary,three}.csv`
- `final_test_{binary,three}.csv`
- `seed_robustness.csv`, `seed_summary.csv`
- `proxy_auc.csv`, `proxy_top_features.csv`
- `age_band_rates.csv`
- `cutoff_sensitivity.csv`, `tpr_by_age_band.csv`
- `price_of_fairness.csv`, `eo_group_thresholds.csv`, `calibration_by_group.csv`
