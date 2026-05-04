"""
cosmicml.preprocess.scaler
---------------------------
Smart scaling with revert (inverse_transform) support.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from ..utils.logger import get_logger

logger = get_logger(__name__)

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


class SmartScaler:
    """
    Scale numeric features with easy inverse_transform support.

    Example:
        >>> scaler = SmartScaler(method="standard")
        >>> X_scaled = scaler.fit_transform(X_train)
        >>> X_original = scaler.revert(X_scaled)
    """

    def __init__(self, method="standard", exclude_cols=None):
        """
        Args:
            method (str): 'standard', 'minmax', or 'robust'.
            exclude_cols (list): Columns to skip (e.g. binary flags).
        """
        if method not in SCALERS:
            raise ValueError(f"method must be one of {list(SCALERS.keys())}")
        self.method = method
        self.exclude_cols = exclude_cols or []
        self._scaler = SCALERS[method]()
        self._scaled_cols = []

    def fit(self, X: pd.DataFrame):
        self._scaled_cols = [
            c for c in X.select_dtypes(include=np.number).columns
            if c not in self.exclude_cols
        ]
        self._scaler.fit(X[self._scaled_cols])
        logger.info(f"SmartScaler ({self.method}) fit on {len(self._scaled_cols)} columns")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self._scaled_cols] = self._scaler.transform(X[self._scaled_cols])
        return X

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def revert(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform — get back original scale."""
        X = X.copy()
        X[self._scaled_cols] = self._scaler.inverse_transform(X[self._scaled_cols])
        return X
