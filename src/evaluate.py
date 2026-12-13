"""Shared train/test split and fit-check functions, used by every model.

Model interface (sklearn-style). Any model, hand-coded or library, needs:
    fit(X, y)         -> trains the model
    predict(X)        -> numbers (regression) or 0/1 labels (classification)
    predict_proba(X)  -> (n, 2) array, column 1 = P(class 1). Classifiers only.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 7
TEST_SIZE = 0.3


def split_data(X, y, classification=False):
    """70/30 split with a fixed seed, so every model is trained and tested on the
    same movies. For classification the 72/28 class balance is kept in both sets.
    Returns NumPy arrays: X_train, X_test, y_train, y_test."""
    return train_test_split(
        np.asarray(X, dtype=float), np.asarray(y),
        test_size=TEST_SIZE, random_state=SEED,
        stratify=y if classification else None)


def regression_fit(model, X_train, X_test, y_train, y_test):
    """R-squared and RMSE on the training and test sets.

    A big gap between training and test R-squared means the model memorized the
    training movies; low values on both mean the model is too simple."""
    rows = {}
    for name, X, y in (("Training set", X_train, y_train), ("Test set", X_test, y_test)):
        pred = model.predict(X)
        rows[name] = {"R-squared": r2_score(y, pred),
                      "RMSE": np.sqrt(mean_squared_error(y, pred))}
    return pd.DataFrame(rows).T.round(3)


def classification_fit(model, X_train, X_test, y_train, y_test):
    """Accuracy, F1 and ROC-AUC on the training and test sets, plus the
    'always guess the most common class' baseline that a useful model must beat."""
    rows = {}
    for name, X, y in (("Training set", X_train, y_train), ("Test set", X_test, y_test)):
        rows[name] = {"Accuracy": accuracy_score(y, model.predict(X)),
                      "F1": f1_score(y, model.predict(X)),
                      "ROC-AUC": roc_auc_score(y, model.predict_proba(X)[:, 1])}
    guess = np.full(len(y_test), int(round(np.mean(y_train))))   # always the most common class
    rows["Always guess most common"] = {"Accuracy": accuracy_score(y_test, guess),
                                        "F1": f1_score(y_test, guess), "ROC-AUC": 0.5}
    return pd.DataFrame(rows).T.round(3)