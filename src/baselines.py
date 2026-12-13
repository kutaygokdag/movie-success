"""Baseline scikit-learn models, scored with the shared functions in evaluate.py.

    python -m src.baselines

Reference numbers for the team: the hand-coded model and the final random forest
should be compared against them.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.clean import ROOT, load_clean
from src.evaluate import classification_fit, regression_fit, split_data
from src.features import build_features


def main():
    df = load_clean()
    X, y_reg, y_clf = build_features(df)
    rows = []

    # Question 1: predict log(revenue)
    X_train, X_test, y_train, y_test = split_data(X, y_reg)
    reg_models = {
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 20))),
        "Random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
    }
    for name, model in reg_models.items():
        model.fit(X_train, y_train)
        result = regression_fit(model, X_train, X_test, y_train, y_test)
        print(f"\nQ1 {name}\n{result}")
        rows.append({"question": "Q1", "model": name, **result.loc["Test set"].to_dict()})

    # Question 2: predict strong_profit
    X_train, X_test, y_train, y_test = split_data(X, y_clf, classification=True)
    clf_models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=0),
    }
    for name, model in clf_models.items():
        model.fit(X_train, y_train)
        result = classification_fit(model, X_train, X_test, y_train, y_test)
        print(f"\nQ2 {name}\n{result}")
        rows.append({"question": "Q2", "model": name, **result.loc["Test set"].to_dict()})

    out = ROOT / "results" / "baselines.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(out, index=False)
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()