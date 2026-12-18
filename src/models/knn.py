"""k-nearest neighbors (k-NN).

A film is predicted from its n_neighbors nearest training films:
- KNNRegressor predicts the mean of their log revenues.
- KNNClassifier predicts the majority vote of their labels.

Only the numeric inputs are standardized, using the training films' mean and standard deviation.
"""
import numpy as np


def distance(X_train, x):
    """Distance from film x to each training film."""
    return np.sqrt(np.sum((X_train - x) ** 2, axis=1))


class KNN:
    """Standardizes the inputs and finds each film's nearest neighbors."""

    def __init__(self, n_neighbors, numeric_columns):
        self.n_neighbors = n_neighbors # the number of neighbors
        self.numeric_columns = numeric_columns # indices of the columns to standardize

    def transform(self, X):
        """Standardize the numeric columns."""
        X = X.astype(float) # a copy so the original X is unchanged
        X[:, self.numeric_columns] = (X[:, self.numeric_columns] - self.mean_) / self.std_
        return X

    def fit(self, X, y):
        """Compute the mean and standard deviation,
        then store the training films and their targets."""
        self.mean_ = np.mean(X[:, self.numeric_columns], axis=0)
        self.std_ = np.std(X[:, self.numeric_columns], axis=0)
        self.X_train_ = self.transform(X)
        self.y_train_ = np.array(y)
        return self

    def neighbor_targets(self, X):
        """For each film in X, the targets of its n_neighbors nearest training films."""
        X = self.transform(X)
        targets = []
        for x in X:
            d = distance(self.X_train_, x)
            nearest = np.argsort(d)[:self.n_neighbors] # indices of the nearest films
            targets.append(self.y_train_[nearest])
        return np.array(targets)


class KNNRegressor(KNN):
    """k-NN regression."""

    def predict(self, X):
        """Mean target of the nearest neighbors."""
        return np.mean(self.neighbor_targets(X), axis=1)


class KNNClassifier(KNN):
    """k-NN classification."""

    def predict_proba(self, X):
        """(n, 2) array,column 1 is the share of neighbors that are strong profits,
        column 0 is 1 minus that value."""
        p = np.mean(self.neighbor_targets(X), axis=1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """1 if more than half of the neighbors are strong profits, else 0."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
