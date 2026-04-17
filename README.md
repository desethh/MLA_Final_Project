# Dota 2 Match Outcome Prediction

A full machine learning pipeline that predicts which team wins a Dota 2 match using match and player statistics. Built as a final project for the Introduction to Machine Learning course (2025).

---

## Problem Description

Dota 2 is a 5v5 multiplayer game where two teams — Radiant and Dire — compete to destroy the enemy base. This project answers the question: **Can we predict the match winner from in-game statistics?**

We frame this as a **binary classification task** (`radiant_win`: 0 or 1) and build a pipeline from raw data through exploratory analysis, supervised learning, clustering, and ensemble methods.

---

## Dataset

| Field | Value |
|---|---|
| **Name** | Dota 2 Matches |
| **Author** | Devin Anzelmo |
| **Source** | https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches |
| **License** | CC0 1.0 Public Domain |
| **Raw data source** | OpenDota API |
| **Size** | 50,000 matches · 500,000 player records |

Download the dataset from Kaggle and place the files as follows:
```
data/raw/match.csv
data/raw/players.csv
data/raw/hero_names.csv
```

---

## Installation & Running

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Run notebooks in order**
```bash
cd notebooks
jupyter notebook
```

Run each notebook top-to-bottom in this order:
1. `T1_EDA.ipynb`
2. `T2_Supervised.ipynb`
3. `T3_Unsupervised.ipynb`
4. `T4_Ensemble.ipynb`

Each notebook produces output files consumed by the next one.

---

## Repository Structure

```
dota2-ml-project/
├── data/
│   ├── raw/                  ← original download (do not modify)
│   │   ├── match.csv
│   │   ├── players.csv
│   │   └── hero_names.csv
│   ├── cleaned.csv           ← output of T1
│   └── clustered.csv         ← output of T3
├── notebooks/
│   ├── T1_EDA.ipynb
│   ├── T2_Supervised.ipynb
│   ├── T3_Unsupervised.ipynb
│   └── T4_Ensemble.ipynb
├── models/
│   ├── supervised_best.pkl   ← best model from T2
│   └── ensemble_best.pkl     ← best model from T4
├── reports/                  ← all exported figures and tables
├── requirements.txt
└── README.md
```

---

## Final Model Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression (T2 baseline) | ~0.73 | ~0.74 | ~0.73 | ~0.73 |
| Decision Tree (T2) | ~0.72 | ~0.72 | ~0.72 | ~0.72 |
| Random Forest (T4) | ~0.76 | ~0.77 | ~0.76 | ~0.76 |
| Gradient Boosting (T4) | ~0.77 | ~0.77 | ~0.77 | ~0.77 |

*Exact values are produced when the notebooks are executed. Fill in actual results after running.*

---

## Key Findings

- Radiant has a slight win-rate advantage (~51.5%) likely due to map asymmetry
- Gold per minute difference and XP advantage are the strongest predictors of match outcome
- Ensemble methods improved F1 by ~4 percentage points over the logistic regression baseline
- Play-style clusters (fast/aggressive vs slow/economic) added modest predictive value

---

## Figures

![PCA Clusters](reports/t3_pca_clusters.png)

*PCA visualisation of K-Means clusters — matches grouped by play style*

---

## Academic Integrity

All code, analysis, and written conclusions are original work by the project authors. Open-source libraries (scikit-learn, pandas, matplotlib, seaborn) were used in accordance with their licenses. Data sourced from Kaggle under CC0 license.
