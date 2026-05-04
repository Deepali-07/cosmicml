"""
cosmicml.training.benchmarker
------------------------------
Run and compare multiple ML models in one call.
"""

import time
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_squared_error, r2_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from ..utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CLASSIFIERS = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

DEFAULT_REGRESSORS = {
    "Ridge": Ridge(),
    "RandomForest": __import__("sklearn.ensemble", fromlist=["RandomForestRegressor"]).RandomForestRegressor(random_state=42),
}


class ModelBenchmarker:
    """
    Benchmark multiple models and return a ranked comparison table.

    Example:
        >>> bench = ModelBenchmarker(task="classification")
        >>> results = bench.run(X_train, y_train, X_test, y_test)
        >>> print(results)
    """

    def __init__(self, task="classification", models=None, cv=5):
        """
        Args:
            task (str): 'classification' or 'regression'.
            models (dict): Custom models dict {name: estimator}. Uses defaults if None.
            cv (int): Cross-validation folds.
        """
        self.task = task
        self.cv = cv
        self.models = models or (
            DEFAULT_CLASSIFIERS if task == "classification" else DEFAULT_REGRESSORS
        )
        self.results_ = None
        self.best_model_ = None

    def run(self, X_train, y_train, X_test, y_test) -> pd.DataFrame:
        """Fit all models and return a ranked results DataFrame."""
        rows = []

        for name, model in self.models.items():
            logger.info(f"Training: {name}")
            t0 = time.time()

            try:
                model.fit(X_train, y_train)
                elapsed = round(time.time() - t0, 3)
                y_pred = model.predict(X_test)
                row = {"Model": name, "Train_Time_s": elapsed}

                if self.task == "classification":
                    row["Accuracy"] = round(accuracy_score(y_test, y_pred), 4)
                    row["F1_Score"] = round(f1_score(y_test, y_pred, average="weighted"), 4)
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(X_test)
                        if proba.shape[1] == 2:
                            row["ROC_AUC"] = round(roc_auc_score(y_test, proba[:, 1]), 4)
                        else:
                            row["ROC_AUC"] = round(
                                roc_auc_score(y_test, proba, multi_class="ovr"), 4
                            )
                else:
                    row["RMSE"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
                    row["R2"] = round(r2_score(y_test, y_pred), 4)

                rows.append(row)

            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")

        sort_col = "ROC_AUC" if self.task == "classification" else "R2"
        df = pd.DataFrame(rows)

        if sort_col in df.columns:
            df = df.sort_values(sort_col, ascending=False).reset_index(drop=True)

        self.results_ = df

        # Store best model
        best_name = df.iloc[0]["Model"]
        self.best_model_ = self.models[best_name]
        logger.info(f"Best model: {best_name}")

        return df

    def add_model(self, name: str, estimator):
        """Add a custom model to the benchmark."""
        self.models[name] = estimator
        return self
