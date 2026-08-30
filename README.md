# Student Dropout Prediction: Accuracy Is the Wrong Target

When institutions build models to flag at-risk students, accuracy is the
metric that usually gets optimised. It is also the metric most likely to
hide the failure that matters.

On 4,424 student records, the highest-accuracy configuration reached 88.1%
accuracy and identified 73% of students who actually dropped out. The
*lowest*-accuracy configuration — 73.8% — identified 86% of them.

Twelve conditions were compared: six rebalancing strategies, each run on the
raw feature set and on a PCA-reduced one.

## Results

| Method | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| None (baseline), raw | 0.881 | 0.877 | 0.734 | 0.799 | 0.914 |
| SMOTE + Tomek, raw | 0.860 | 0.798 | 0.757 | 0.777 | 0.911 |
| ADASYN, raw | 0.863 | 0.789 | 0.785 | 0.787 | 0.911 |
| NearMiss, raw | 0.738 | 0.561 | 0.864 | 0.680 | 0.849 |
| Random oversampling, raw | 0.864 | 0.782 | 0.804 | 0.793 | 0.915 |
| Random undersampling, raw | 0.869 | 0.810 | 0.776 | 0.792 | 0.912 |
| None (baseline), PCA | 0.867 | 0.850 | 0.715 | 0.777 | 0.913 |
| SMOTE + Tomek, PCA | 0.852 | 0.776 | 0.762 | 0.769 | 0.910 |
| ADASYN, PCA | 0.831 | 0.702 | 0.827 | 0.760 | 0.908 |
| NearMiss, PCA | 0.761 | 0.587 | 0.864 | 0.699 | 0.858 |
| Random oversampling, PCA | 0.872 | 0.815 | 0.780 | 0.797 | 0.918 |
| Random undersampling, PCA | 0.860 | 0.807 | 0.743 | 0.774 | 0.896 |

All metrics are computed on the dropout class. Recall answers: of the
students who left, how many did the model find?

![Accuracy versus recall across rebalancing methods](outputs/figures/accuracy_recall_tradeoff.png)

## What to take from this

Ranking by accuracy puts the unbalanced baseline first. Ranking by recall
puts it second from last. These are different models for different decisions.

Moving from the baseline to NearMiss costs 14 points of accuracy and buys 13
points of recall. In a cohort with 1,421 dropouts, that is roughly 185
additional at-risk students identified — at the price of far more false
alarms, since NearMiss precision falls from 0.877 to 0.561.

Whether that trade is worth making depends on what an institution does with
a flag. If it triggers an advisor conversation, false positives are cheap and
recall should win. If it triggers something costly or stigmatising, precision
matters more. The model cannot make that call; it can only make the cost
visible.

Random oversampling is the most balanced compromise here: 0.864 accuracy with
0.804 recall, giving up 2 points of accuracy for 7 points of recall.

## Effect of PCA

PCA reduced 36 features to 29 components while retaining 98.1% of variance.
Its effect on performance was small and mostly negative: the baseline lost
1.4 points of accuracy and 1.9 points of recall, and four of six methods
performed slightly worse. NearMiss was the exception, gaining 2.3 points of
accuracy at identical recall.

This matches the finding in the SADASC study — dimensionality reduction
lowers training cost and can steady learning, but is not free. It is worth
applying where compute or deployment constraints matter, not as a default.

## A note on variance

These are single training runs. Re-running the pipeline shifts individual
figures by one to two points through random weight initialisation, so the
exact values should not be read as precise. The ordering of methods by recall
is stable across runs; small differences between adjacent methods are not.

## Method

- **Data:** UCI "Predict Students' Dropout and Academic Success", 4,424
  records, 36 features covering academic performance, socio-demographics,
  admission route and macroeconomic context
- **Target:** the source has three classes (Graduate, Enrolled, Dropout).
  Graduate and Enrolled are collapsed into "retained", giving 3,003 retained
  and 1,421 dropout — a 32% minority class
- **Model:** feedforward network, two hidden layers of 200 and 100 units,
  ReLU, sigmoid output, Adam at 1e-3, binary cross-entropy, batch size 64,
  early stopping on validation loss with patience 10
- **Splits:** 70/15/15 train/validation/test, stratified on the target
- **Leakage control:** median imputation, scaling, PCA and resampling are all
  fitted on the training split only. Resampling never touches validation or
  test, which keep the real class distribution

## Running it

Requires Python 3.10 or later.

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python src/download_data.py
    python -m src.run_pipeline
    python src/make_figure.py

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
