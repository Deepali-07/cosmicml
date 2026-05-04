"""
cosmicml.data.splitter
-----------------------
Smart train/validation/test splitting with stratification support.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataSplitter:
    """
    Split data into train, validation, and test sets.

    Example:
        >>> splitter = DataSplitter(test_size=0.2, val_size=0.1, stratify=True)
        >>> X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(X, y)
    """

    def __init__(self, test_size=0.2, val_size=0.1, stratify=True, random_state=42):
        self.test_size = test_size
        self.val_size = val_size
        self.stratify = stratify
        self.random_state = random_state

    def split(self, X, y):
        """Split X and y into train/val/test."""
        strat = y if self.stratify else None

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            stratify=strat,
            random_state=self.random_state
        )

        val_ratio = self.val_size / (1 - self.test_size)
        strat2 = y_temp if self.stratify else None

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio,
            stratify=strat2,
            random_state=self.random_state
        )

        logger.info(
            f"Split → Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def split_df(self, df: pd.DataFrame, target_col: str):
        """Convenience method: pass a DataFrame and target column name."""
        X = df.drop(columns=[target_col])
        y = df[target_col]
        return self.split(X, y)
