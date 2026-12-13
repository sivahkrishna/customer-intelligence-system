"""Custom scikit-learn transformers."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip each numeric column to [Q1 - k*IQR, Q3 + k*IQR].

    The limits are learned in fit() from TRAINING data only, then reused unchanged on
    validation data, test data and new customers. Columns with IQR = 0 (like 0/1 flags)
    are left untouched."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(values, [25, 75], axis=0)
        iqr = q3 - q1
        lower = q1 - self.factor * iqr
        upper = q3 + self.factor * iqr
        lower[iqr == 0] = -np.inf
        upper[iqr == 0] = np.inf
        self.lower_, self.upper_ = lower, upper
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)