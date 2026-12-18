"""Runs k-NN on both questions, with k chosen by 5-fold cross-validation on the training films."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from src.clean import load_clean
from src.evaluate import SEED, classification_fit, regression_fit, split_data
from src.features import build_features
from src.models.knn import KNNClassifier, KNNRegressor

X, y_reg, y_clf = build_features(load_clean())
numeric_columns = [0, 1, 2] # log_budget, runtime, release_year
k_values = range(3, 50, 2)

# Question 1
X_train, X_test, y_train, y_test = split_data(X, y_reg)

cv_r2 = {}
for k in k_values:
    scores = []
    for train_index, val_index in KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_train):
        knn = KNNRegressor(n_neighbors=k, numeric_columns=numeric_columns)
        knn.fit(X_train[train_index], y_train[train_index])
        scores.append(r2_score(y_train[val_index], knn.predict(X_train[val_index])))
    cv_r2[k] = np.mean(scores)
best_k_reg = max(cv_r2, key=cv_r2.get)

knn_reg = KNNRegressor(n_neighbors=best_k_reg, numeric_columns=numeric_columns)
knn_reg.fit(X_train, y_train)
result_reg = regression_fit(knn_reg, X_train, X_test, y_train, y_test)
print('Q1 best k:', best_k_reg, '| cross-validated R²:', round(cv_r2[best_k_reg], 3))
print(result_reg)
result_reg.to_csv('results/knn_q1.csv')

# check against scikit-learn's k-NN
sk_knn_reg = KNeighborsRegressor(n_neighbors=best_k_reg, algorithm='brute')
sk_knn_reg.fit(knn_reg.transform(X_train), y_train)
difference = knn_reg.predict(X_test) - sk_knn_reg.predict(knn_reg.transform(X_test))
print('Largest difference from scikit-learn:', np.abs(difference).max())

# typical miss for the cheapest fifth of test films, by budget
errors = y_test - knn_reg.predict(X_test)
budgets = np.exp(X_test[:, 0])
cutoff = np.quantile(budgets, 0.2)
cheapest = budgets <= cutoff
print('Cheapest fifth: budgets up to $', round(cutoff / 1e6), 'million')
print('Typical miss: cheapest fifth', round(np.exp(np.sqrt(np.mean(errors[cheapest] ** 2))), 1),
      '| all test films', round(np.exp(np.sqrt(np.mean(errors ** 2))), 1))

# Question 2
X_train, X_test, y_train, y_test = split_data(X, y_clf, classification=True)

cv_auc = {}
for k in k_values:
    scores = []
    for train_index, val_index in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_train, y_train):
        knn = KNNClassifier(n_neighbors=k, numeric_columns=numeric_columns)
        knn.fit(X_train[train_index], y_train[train_index])
        scores.append(roc_auc_score(y_train[val_index], knn.predict_proba(X_train[val_index])[:, 1]))
    cv_auc[k] = np.mean(scores)
best_k_clf = max(cv_auc, key=cv_auc.get)

knn_clf = KNNClassifier(n_neighbors=best_k_clf, numeric_columns=numeric_columns)
knn_clf.fit(X_train, y_train)
result_clf = classification_fit(knn_clf, X_train, X_test, y_train, y_test)
print('\nQ2 best k:', best_k_clf, '| cross-validated ROC-AUC:', round(cv_auc[best_k_clf], 3))
print(result_clf)
result_clf.to_csv('results/knn_q2.csv')

# check against scikit-learn's k-NN
sk_knn_clf = KNeighborsClassifier(n_neighbors=best_k_clf, algorithm='brute')
sk_knn_clf.fit(knn_clf.transform(X_train), y_train)
different = (knn_clf.predict(X_test) != sk_knn_clf.predict(knn_clf.transform(X_test))).sum()
print('Test films predicted differently from scikit-learn:', different)

y_pred = knn_clf.predict(X_test)
print('\nConfusion matrix:')
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['Below 2.5x', 'Strong profit']))

# Plots
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(list(cv_r2.keys()), list(cv_r2.values()), marker='o')
axes[0].plot(best_k_reg, cv_r2[best_k_reg], 'ro', label='Chosen k = {}'.format(best_k_reg))
axes[0].set(title='Q1: log revenue', xlabel='Number of neighbors (k)', ylabel='Cross-validated R²')
axes[0].legend()
axes[1].plot(list(cv_auc.keys()), list(cv_auc.values()), marker='o')
axes[1].plot(best_k_clf, cv_auc[best_k_clf], 'ro', label='Chosen k = {}'.format(best_k_clf))
axes[1].set(title='Q2: strong profit', xlabel='Number of neighbors (k)', ylabel='Cross-validated ROC-AUC')
axes[1].legend()
fig.tight_layout()
fig.savefig('results/figures/knn_choosing_k.png', dpi=200)

false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, knn_clf.predict_proba(X_test)[:, 1])
auc = result_clf.loc['Test set', 'ROC-AUC']
fig, ax = plt.subplots()
ax.plot(false_positive_rate, true_positive_rate, label='k-NN, k = {} (AUC = {})'.format(best_k_clf, auc))
ax.plot([0, 1], [0, 1], 'k--', label='Random guessing (AUC = 0.5)')
ax.set(title='Q2: ROC curve, test films', xlabel='False positive rate', ylabel='True positive rate')
ax.legend()
fig.savefig('results/figures/knn_roc.png', dpi=200)
