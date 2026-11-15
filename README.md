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

- UCI Bank Marketing Dataset
- 45,211 records and 16 input features
- Target: term deposit subscription
- Age groups: Under 40 and 40 or older
- Exclude call duration to prevent data leakage

## Methods

1. Baseline Logistic Regression
2. Fairness Through Unawareness (FTU)
3. Equal Opportunity Post-processing
4. In-processing using Fairlearn ExponentiatedGradient

## Evaluation Metrics

- Accuracy
- Balanced Accuracy
- True Positive Rate (TPR)
- False Positive Rate (FPR)
- TPR Gap
- Overall Recall

## Project Structure

- data/: Dataset
- src/: Data preprocessing and model implementation
- results/: Experimental results and figures

## Setup

pip install -r requirements.txt

## References

- Hardt et al. (2016). Equality of Opportunity in Supervised Learning.
- Agarwal et al. (2018). A Reductions Approach to Fair Classification.

Dataset: https://archive.ics.uci.edu/dataset/222/bank+marketing




11/15/2026
## Current Progress

- [x] Dataset preparation and exploratory data analysis
- [x] Stratified train/validation/test split
- [x] Baseline Logistic Regression
- [x] Fairness Through Unawareness (FTU)
- [ ] Equal Opportunity Post-processing
- [ ] ExponentiatedGradient In-processing
- [ ] Fairness-Accuracy Trade-off Analysis
- [ ] Final Report and Presentation

## How to Run

Download bank-full.csv from the UCI Bank Marketing dataset
and place it in the data/ directory.

Install dependencies:

pip install -r requirements.txt

Run the experiments:

python src/preprocessing.py
python src/baseline.py
python src/fairness_unawareness.py

Experimental results are saved in the results/ directory.

## Preliminary Validation Results

| Model | Accuracy | Recall | TPR Gap |
|-------|----------|--------|---------|
| Baseline | 89.33% | 19.94% | 1.63 pp |
| FTU | 89.32% | 19.94% | 1.25 pp |

Removing age slightly reduces the TPR gap without
substantially affecting predictive performance.