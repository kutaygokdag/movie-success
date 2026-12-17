"""Random forest for both questions, tuned by 5-fold CV on the training set only.

Outputs
    results/random_forest.csv            test-set scores, same columns as baselines.csv
    results/rf_cv_results_q1.csv / _q2   every grid setting with its mean CV score
    results/rf_permutation_importance.csv
    results/figures/rf_predicted_vs_actual.png
    results/figures/rf_permutation_importance.png

The test set is used once, after tuning, for the final scores and the
permutation importance. No scaling: tree splits do not depend on feature scale.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from src.clean import ROOT, load_clean
from src.evaluate import SEED, classification_fit, regression_fit, split_data
from src.features import build_features

N_TREES = 300
N_FOLDS = 5
N_REPEATS = 50
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

BASE_GRID = {
    "max_features": ["sqrt", 0.33, 0.5, 1.0],   
    "min_samples_leaf": [1, 3, 5, 10, 20],
}   
GRID_Q1 = BASE_GRID
GRID_Q2 = {**BASE_GRID, "class_weight": [None, "balanced"]}


def tune(X_train, y_train, classification=False):
    """Grid search with 5-fold CV on training rows. Returns fitted search;
    best_estimator_ refit on all training rows."""
    if classification:
        model = RandomForestClassifier(N_TREES, random_state=0, n_jobs=-1)
        grid, scoring = GRID_Q2, "roc_auc"
        folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    else:
        model = RandomForestRegressor(N_TREES, random_state=0, n_jobs=-1)
        grid, scoring = GRID_Q1, "r2"
        folds = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(model, grid, scoring=scoring, cv=folds,
                          return_train_score=True, n_jobs=-1)
    return search.fit(X_train, y_train)


def cv_table(search):
    """Every grid setting, best first."""
    cols = [c for c in search.cv_results_ if c.startswith("param_")]
    df = pd.DataFrame(search.cv_results_)[cols + ["mean_test_score", "std_test_score",
                                                  "mean_train_score", "rank_test_score"]]
    df.columns = [c.replace("param_", "") for c in df.columns]
    return df.sort_values("rank_test_score").round(4)


def feature_groups(columns):
    """Each feature on its own, except the 10 genre dummies, which are shuffled
    together - each dummy carries only a slice of 'genre'."""
    groups = {c: [i] for i, c in enumerate(columns) if not c.startswith("genre_")}
    groups["genre (10 dummies)"] = [i for i, c in enumerate(columns) if c.startswith("genre_")]
    return groups


def permutation_importance(model, X, y, groups, score, n_repeats=N_REPEATS, seed=0):
    """Drop in test score when a feature group is shuffled (same row order for
    every column in the group, so the group stays consistent)."""
    rng = np.random.default_rng(seed)
    base = score(model, X, y)
    rows = []
    for name, idx in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            drops.append(base - score(model, Xp, y))
        rows.append({"feature": name, "mean_drop": np.mean(drops), "std_drop": np.std(drops)})
    return pd.DataFrame(rows).sort_values("mean_drop", ascending=False)


def r2(model, X, y):
    return r2_score(y, model.predict(X))


def auc(model, X, y):
    return roc_auc_score(y, model.predict_proba(X)[:, 1])


def plot_predicted_vs_actual(y_test, pred, is_english, r2_test, path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    actual, predicted = np.exp(y_test) / 1e6, np.exp(pred) / 1e6
    for mask, label, color in ((is_english == 1, "English", "#4C72B0"),
                               (is_english == 0, "Non-English", "#DD8452")):
        ax.scatter(actual[mask], predicted[mask], s=22, alpha=0.75, color=color,
                   label=f"{label} (n={mask.sum()})", edgecolor="white", linewidth=0.4)
    lo, hi = min(actual.min(), predicted.min()) * 0.7, max(actual.max(), predicted.max()) * 1.4
    ax.plot([lo, hi], [lo, hi], color="gray", ls="--", lw=1, label="Perfect prediction")
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
           xlabel="Actual worldwide revenue", ylabel="Predicted worldwide revenue",
           title=f"Random forest, test set (R² = {r2_test:.3f})")
    money = FuncFormatter(lambda v, _: f"${v:,.0f}M" if v < 1000 else f"${v / 1000:,.1f}B")
    ax.xaxis.set_major_formatter(money)
    ax.yaxis.set_major_formatter(money)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25, which="major")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_importance(imp_q1, imp_q2, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, imp, title, unit in ((axes[0], imp_q1, "Q1: log revenue", "drop in test R²"),
                                 (axes[1], imp_q2, "Q2: strong profit", "drop in test ROC-AUC")):
        imp = imp.iloc[::-1]
        colors = ["#4C72B0" if m > 0 else "#BBBBBB" for m in imp["mean_drop"]]
        ax.barh(imp["feature"], imp["mean_drop"], xerr=imp["std_drop"], color=colors,
                error_kw={"lw": 0.8, "capsize": 2})
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=title, xlabel=f"Permutation importance ({unit})")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Random forest permutation importance (test set, {N_REPEATS} shuffles; "
                 "bars = mean, whiskers = 1 SD)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    X, y_reg, y_clf = build_features(load_clean())
    columns = list(X.columns)
    groups = feature_groups(columns)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = []

    # Question 1: log(revenue)
    X_train, X_test, y_train, y_test = split_data(X, y_reg)
    search = tune(X_train, y_train)
    forest_q1 = search.best_estimator_
    cv_table(search).to_csv(RESULTS / "rf_cv_results_q1.csv", index=False)
    result = regression_fit(forest_q1, X_train, X_test, y_train, y_test)
    print(f"\nQ1 best settings: {search.best_params_} (CV R² {search.best_score_:.3f})\n{result}")
    rows.append({"question": "Q1", "model": "Random forest (tuned)",
                 **result.loc["Test set"].to_dict(), "cv_score": search.best_score_,
                 "settings": str(search.best_params_)})
    imp_q1 = permutation_importance(forest_q1, X_test, y_test, groups, r2)
    plot_predicted_vs_actual(y_test, forest_q1.predict(X_test),
                             X_test[:, columns.index("is_english")],
                             result.loc["Test set", "R-squared"],
                             FIGURES / "rf_predicted_vs_actual.png")

    # Question 2: strong_profit
    X_train, X_test, y_train, y_test = split_data(X, y_clf, classification=True)
    search = tune(X_train, y_train, classification=True)
    forest_q2 = search.best_estimator_
    cv_table(search).to_csv(RESULTS / "rf_cv_results_q2.csv", index=False)
    result = classification_fit(forest_q2, X_train, X_test, y_train, y_test)
    print(f"\nQ2 best settings: {search.best_params_} (CV AUC {search.best_score_:.3f})\n{result}")
    rows.append({"question": "Q2", "model": "Random forest (tuned)",
                 **result.loc["Test set"].to_dict(), "cv_score": search.best_score_,
                 "settings": str(search.best_params_)})
    imp_q2 = permutation_importance(forest_q2, X_test, y_test, groups, auc)

    pd.DataFrame(rows).round(3).to_csv(RESULTS / "random_forest.csv", index=False)
    pd.concat([imp_q1.assign(question="Q1", metric="R-squared"),
               imp_q2.assign(question="Q2", metric="ROC-AUC")]).round(4).to_csv(
        RESULTS / "rf_permutation_importance.csv", index=False)
    plot_importance(imp_q1, imp_q2, FIGURES / "rf_permutation_importance.png")
    print("\nPermutation importance\n", imp_q1.round(3).to_string(index=False),
          "\n\n", imp_q2.round(3).to_string(index=False))
    print("\nSaved results/random_forest.csv, CV tables, importance CSV and two figures")


if __name__ == "__main__":
    main()
