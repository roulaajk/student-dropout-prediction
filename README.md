# Student Dropout Prediction: Accuracy Is the Wrong Target

When institutions build models to flag at-risk students, accuracy is the
metric that usually gets optimised. It is also the metric most likely to
hide the failure that matters.

On 4,424 student records, the two highest-accuracy configurations reached
88.0% accuracy and identified 76% of students who actually dropped out.
The *worst* configuration by accuracy — 74.5% — identified 86% of them.

## Results

| Method | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| None (baseline) | 0.869 | 0.851 | 0.720 | 0.780 | 0.917 |
| SMOTE + Tomek | 0.880 | 0.845 | 0.766 | 0.804 | 0.912 |
| ADASYN | 0.846 | 0.728 | 0.836 | 0.778 | 0.912 |
| NearMiss | 0.745 | 0.569 | 0.864 | 0.686 | 0.852 |
| Random oversampling | 0.880 | 0.849 | 0.762 | 0.803 | 0.912 |
| Random undersampling | 0.860 | 0.767 | 0.813 | 0.789 | 0.911 |

![Accuracy versus recall across rebalancing methods](outputs/figures/accuracy_recall_tradeoff.png)

All metrics are computed on the dropout class. Recall answers: of the
students who left, how many did the model find?

## What to take from this

Ranking by accuracy puts SMOTE + Tomek and random oversampling first.
Ranking by recall puts NearMiss first and the baseline last. These are
different models for different decisions.

Moving from the baseline to NearMiss costs 12 points of accuracy and buys
14 points of recall. In this cohort of 1,421 dropouts, that is roughly 200
additional at-risk students identified — at the price of more false alarms,
since NearMiss precision falls to 0.569.

Whether that trade is worth making depends on what an institution does with
a flag. If it triggers an advisor conversation, false positives are cheap
and recall should win. If it triggers something costly or stigmatising,
precision matters more. The model cannot make that call; it can only make
the cost visible.

## Method

- **Data:** UCI "Predict Students' Dropout and Academic Success", 4,424
  records, 36 features covering academic performance, socio-demographics,
  admission route and macroeconomic context
- **Target:** the source has three classes (Graduate, Enrolled, Dropout).
  Graduate and Enrolled are collapsed into "retained", giving 3,003
  retained and 1,421 dropout — a 32% minority class
- **Model:** feedforward network, two hidden layers of 200 and 100 units,
  ReLU, sigmoid output, Adam at 1e-3, binary cross-entropy, batch size 64,
  early stopping on validation loss with patience 10
- **Splits:** 70/15/15 train/validation/test, stratified on the target
- **Leakage control:** median imputation, scaling and resampling are all
  fitted on the training split only. Resampling never touches validation
  or test, which keep the real class distribution

## Running it

Requires Python 3.10 or later.

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python src/download_data.py
    python -m src.run_pipeline

Results are written to outputs/rebalancing_comparison.csv.

## Background

The methodology follows *A Systematic Neural Network Pipeline for Student
Dropout Prediction in Higher Education* (SADASC 2026), with J.L.
Avila-Jimenez and S. Ventura, Universidad de Cordoba. That study used a
larger institutional dataset that cannot be redistributed; this repository
applies the same approach to open data so the results can be reproduced.

## Data source

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
Predict Students' Dropout and Academic Success. UCI Machine Learning
Repository. Licensed CC BY 4.0.

## Author

Roula A. J. Kadhim — Data Analyst, PhD candidate in Data Science & AI
ORCID: 0000-0003-1956-5741
