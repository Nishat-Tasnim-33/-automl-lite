"""AutoML-lite: tries several models + preprocessing pipelines on any
CSV and reports a ranked leaderboard."""
import argparse
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="mean")),
                           ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--target", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    y = df[args.target]
    X = df.drop(columns=[args.target])

    is_classification = y.nunique() <= 15 and y.dtype != float
    task = "classification" if is_classification else "regression"
    print(f"Detected task: {task}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pre = build_preprocessor(X)

    if is_classification:
        candidates = {
            "LogisticRegression": (LogisticRegression(max_iter=1000), {"model__C": [0.1, 1, 10]}),
            "RandomForest": (RandomForestClassifier(random_state=42), {"model__n_estimators": [100, 300]}),
            "GradientBoosting": (GradientBoostingClassifier(random_state=42), {"model__n_estimators": [100, 200]}),
            "SVM": (SVC(), {"model__C": [1, 10]}),
        }
    else:
        candidates = {
            "LinearRegression": (LinearRegression(), {}),
            "RandomForest": (RandomForestRegressor(random_state=42), {"model__n_estimators": [100, 300]}),
            "GradientBoosting": (GradientBoostingRegressor(random_state=42), {"model__n_estimators": [100, 200]}),
            "SVM": (SVR(), {"model__C": [1, 10]}),
        }

    results = []
    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([("pre", pre), ("model", estimator)])
        search = GridSearchCV(pipe, grid, cv=3, n_jobs=-1) if grid else pipe
        search.fit(X_train, y_train)
        preds = search.predict(X_test)
        if is_classification:
            score = f1_score(y_test, preds, average="weighted")
            metric_name = "F1 (weighted)"
        else:
            score = r2_score(y_test, preds)
            metric_name = "R^2"
        results.append((name, score))
        print(f"{name:<20} {metric_name}: {score:.4f}")

    results.sort(key=lambda x: x[1], reverse=True)
    print("\n=== Leaderboard ===")
    for i, (name, score) in enumerate(results, 1):
        print(f"{i}. {name}: {score:.4f}")


if __name__ == "__main__":
    main()
