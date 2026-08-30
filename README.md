# Student Dropout Prediction: Why High Accuracy Can Be the Wrong Target

Institutions that use predictive models to flag at-risk students often optimise for accuracy. On a dataset of 143,326 student records, the highest-accuracy configuration reached **92.0% accuracy while identifying only 51% of students who actually dropped out** — a model that looks excellent on paper and misses half the people it exists to help.

This project builds a reproducible pipeline showing why that happens, and which configuration to use instead.

## Result

| Configuration | Accuracy | Recall | F1 | AUC |
|---|---|---|---|---|
| NearMiss (undersampling) | 0.920 | 0.512 | 0.621 | 0.688 |
| SMOTE + Tomek Links | 0.692 | 0.692 | 0.696 | 0.774 |
| SMOTE + Tomek + PCA | 0.713 | 0.713 | 0.716 | 0.796 |

**SMOTE + Tomek Links with PCA** gives the best precision–recall balance. It sacrifices roughly 20 points of headline accuracy to find substantially more at-risk students — the trade-off that matters when a missed student costs more than an unnecessary check-in.

PCA reduced 46 features to 33 components while retaining 98% of variance, cutting training time and reducing overfitting.

## Method

- **Data:** 143,326 student records, 46 numeric features covering academic performance, socio-demographics, administrative metadata and student-life engagement
- **Model:** feedforward neural network, tuned across six architectures and eight batch sizes; final configuration (200, 100, 1) with batch size 64
- **Rebalancing:** five strategies compared under identical conditions — SMOTE + Tomek, ADASYN, NearMiss, random over- and undersampling
- **Leakage control:** scaling, rebalancing and PCA fitted on the training split only, then applied to validation and test

## Repository structure

- **data/** — raw and processed data (not tracked)
- **src/** — pipeline modules
- **notebooks/** — exploratory analysis
- **outputs/** — figures and results

## Publication

Published as *A Systematic Neural Network Pipeline for Student Dropout Prediction in Higher Education* (SADASC 2026), with J.L. Ávila-Jiménez and S. Ventura, Universidad de Córdoba.

## Author

Roula A. J. Kadhim — Data Analyst, PhD candidate in Data Science & AI
ORCID: 0000-0003-1956-5741
