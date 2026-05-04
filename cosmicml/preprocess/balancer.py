"""
cosmicml.preprocess.balancer
-----------------------------
Handle class imbalance using SMOTE, undersampling, or combined strategies.
"""

import pandas as pd
import numpy as np
from collections import Counter
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataBalancer:
    """
    Balance imbalanced datasets using SMOTE, undersampling, or SMOTEENN.

    Example:
        >>> balancer = DataBalancer(strategy="smote")
        >>> X_bal, y_bal = balancer.fit_resample(X_train, y_train)
    """

    STRATEGIES = ["smote", "undersample", "smoteenn", "adasyn"]

    def __init__(self, strategy="smote", random_state=42, **kwargs):
        """
        Args:
            strategy (str): 'smote', 'undersample', 'smoteenn', or 'adasyn'.
            random_state (int): Reproducibility seed.
        """
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {self.STRATEGIES}")
        self.strategy = strategy
        self.random_state = random_state
        self.kwargs = kwargs

    def fit_resample(self, X, y):
        """Resample X and y to balance classes."""
        before = Counter(y)
        logger.info(f"Class distribution before balancing: {dict(before)}")

        resampler = self._get_resampler()
        X_res, y_res = resampler.fit_resample(X, y)

        after = Counter(y_res)
        logger.info(f"Class distribution after balancing: {dict(after)}")
        return X_res, y_res

    def _get_resampler(self):
        try:
            from imblearn.over_sampling import SMOTE, ADASYN
            from imblearn.under_sampling import RandomUnderSampler
            from imblearn.combine import SMOTEENN
        except ImportError:
            raise ImportError(
                "imbalanced-learn is required. Install with: pip install imbalanced-learn"
            )

        mapping = {
            "smote": lambda: SMOTE(random_state=self.random_state, **self.kwargs),
            "undersample": lambda: RandomUnderSampler(random_state=self.random_state, **self.kwargs),
            "smoteenn": lambda: SMOTEENN(random_state=self.random_state, **self.kwargs),
            "adasyn": lambda: ADASYN(random_state=self.random_state, **self.kwargs),
        }
        return mapping[self.strategy]()

    def class_report(self, y) -> pd.DataFrame:
        """Show class distribution as a DataFrame."""
        counts = Counter(y)
        total = sum(counts.values())
        return pd.DataFrame([
            {"class": k, "count": v, "pct": round(v / total * 100, 2)}
            for k, v in sorted(counts.items())
        ])
