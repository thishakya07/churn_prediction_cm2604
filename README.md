# Telco Customer Churn Prediction – CM2604 Machine Learning Coursework

Binary classification of customer churn on the Telco Customer Churn dataset (Kaggle) using
K-Nearest Neighbours, Logistic Regression and Random Forest, each in two experimental settings
(A – library defaults, B – tuned with stratified 5-fold cross-validation optimising ROC-AUC).

## Repository structure
```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv   original dataset
data/processed/                                 train.csv, test.csv, feature_config.json   (created by 02)
models/                                         unfitted preprocessors (02) and tuned models (03–05)
results/                                        metrics, test predictions, best params      (created by 03–05)
notebooks/
  01_eda.ipynb                  Task 1 – exploratory data analysis and insights
  02_preprocessing.ipynb        cleaning, feature engineering, stratified split, preprocessing
  03_knn.ipynb                  KNN – baseline, grid search, k analysis
  04_logistic_regression.ipynb  Logistic Regression – baseline, grid search, coefficients
  05_random_forest.ipynb        Random Forest – baseline, randomized search, overfitting, feature importance
  06_model_comparison.ipynb     comparison of all models, ROC curves, confusion matrices, fairness check
```

## How to run
Run the notebooks **in order: 01 → 02 → 03 → 04 → 05 → 06**, from inside the `notebooks/` folder
(paths are relative, e.g. `../data/raw/`). Notebooks 03–05 need the files created by 02, and 06 needs the
results saved by 03–05.

```bash
pip install -r requirements.txt
jupyter notebook
```
