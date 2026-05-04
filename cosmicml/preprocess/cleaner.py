"""
cosmicml.preprocess.cleaner
----------------------------
Handle missing values, outliers, and categorical encoding.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """
    Clean a DataFrame: handle nulls, outliers, and encode categoricals.

    Example:
        >>> cleaner = DataCleaner(strategy="median", outlier_method="iqr")
        >>> df_clean = cleaner.fit_transform(df)
    """

    def __init__(self, strategy="median", outlier_method="iqr", encode_cats=True):
        """
        Args:
            strategy (str): Imputation strategy — 'mean', 'median', or 'mode'.
            outlier_method (str): 'iqr' to clip, or None to skip.
            encode_cats (bool): Label-encode categorical columns.
        """
        self.strategy = strategy
        self.outlier_method = outlier_method
        self.encode_cats = encode_cats
        self._fill_values = {}
        self._encoders = {}

    def fit(self, df: pd.DataFrame):
        """Learn fill values and encoders from df."""
        for col in df.select_dtypes(include=np.number).columns:
            if self.strategy == "mean":
                self._fill_values[col] = df[col].mean()
            elif self.strategy == "median":
                self._fill_values[col] = df[col].median()
            else:
                self._fill_values[col] = df[col].mode()[0]

        if self.encode_cats:
            for col in df.select_dtypes(include="object").columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self._encoders[col] = le

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning to df."""
        df = df.copy()

        # Impute numerics
        for col, val in self._fill_values.items():
            if col in df.columns:
                nulls = df[col].isna().sum()
                if nulls > 0:
                    logger.info(f"Imputing {nulls} nulls in '{col}' with {val:.4f}")
                df[col] = df[col].fillna(val)

        # Clip outliers (IQR)
        if self.outlier_method == "iqr":
            for col in df.select_dtypes(include=np.number).columns:
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                clipped = ((df[col] < lower) | (df[col] > upper)).sum()
                if clipped > 0:
                    logger.info(f"Clipping {clipped} outliers in '{col}'")
                df[col] = df[col].clip(lower, upper)

        # Encode categoricals
        for col, le in self._encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)

    def missing_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a summary of missing values per column."""
        missing = df.isna().sum()
        pct = (missing / len(df) * 100).round(2)
        return pd.DataFrame({
            "missing_count": missing,
            "missing_pct": pct
        }).query("missing_count > 0").sort_values("missing_pct", ascending=False)
