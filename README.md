# AutoML-Lite

Point it at any CSV, tell it which column to predict, and it
automatically tries several models + preprocessing pipelines and
reports the best one — a compact demonstration of ML engineering
maturity beyond a single hand-tuned model.

## How it works
1. Loads any CSV and auto-detects numeric vs categorical columns.
2. Builds a `scikit-learn` `Pipeline` (imputation + scaling/encoding)
   feeding into each of: Logistic/Linear Regression, Random Forest,
   Gradient Boosting, and SVM.
3. Runs `GridSearchCV` per model with a small sane hyperparameter grid.
4. Auto-detects classification vs regression from the target column's
   dtype and picks the right metric (accuracy/F1 vs RMSE/R²).
5. Prints a ranked leaderboard of all models tried.

## Run it
```bash
pip install -r requirements.txt
python automl.py --csv your_data.csv --target target_column_name
```
A demo dataset is included: `python automl.py --csv demo.csv --target y`
