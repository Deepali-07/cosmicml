"""
cosmicml.training.tuner
------------------------
Hyperparameter search wrapper (GridSearch + RandomSearch).
"""

import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from ..utils.logger import get_logger

logger = get_logger(__name__)


class HyperparamTuner:
    """
    Tune a model's hyperparameters using grid or random search.

    Example:
        >>> from xgboost import XGBClassifier
        >>> tuner = HyperparamTuner(XGBClassifier(), method="random", n_iter=20)
        >>> tuner.fit(X_train, y_train, param_grid={"max_depth": [3,5,7], "lr": [0.01,0.1]})
        >>> print(tuner.best_params_)
    """

    def __init__(self, estimator, method="random", cv=5, n_iter=30,
                 scoring=None, random_state=42, n_jobs=-1):
        """
        Args:
            estimator: Sklearn-compatible model.
            method (str): 'grid' or 'random'.
            cv (int): Cross-validation folds.
            n_iter (int): Iterations for random search.
            scoring (str): Sklearn scoring metric (e.g. 'roc_auc').
            random_state (int): Seed.
            n_jobs (int): Parallel jobs (-1 = all cores).
        """
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.n_iter = n_iter
        self.scoring = scoring
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.best_params_ = None
        self.best_score_ = None
        self.best_estimator_ = None
        self._search = None

    def fit(self, X_train, y_train, param_grid: dict):
        """Run hyperparameter search."""
        logger.info(f"Starting {self.method} search over {len(param_grid)} params...")

        if self.method == "grid":
            self._search = GridSearchCV(
                self.estimator, param_grid,
                cv=self.cv, scoring=self.scoring,
                n_jobs=self.n_jobs, verbose=1
            )
        else:
            self._search = RandomizedSearchCV(
                self.estimator, param_grid,
                n_iter=self.n_iter, cv=self.cv,
                scoring=self.scoring, n_jobs=self.n_jobs,
                random_state=self.random_state, verbose=1
            )

        self._search.fit(X_train, y_train)
        self.best_params_ = self._search.best_params_
        self.best_score_ = round(self._search.best_score_, 4)
        self.best_estimator_ = self._search.best_estimator_

        logger.info(f"Best score: {self.best_score_} | Params: {self.best_params_}")
        return self

    def results_df(self) -> pd.DataFrame:
        """Return all search results as a DataFrame."""
        if self._search is None:
            raise RuntimeError("Call .fit() first.")
        df = pd.DataFrame(self._search.cv_results_)
        return df.sort_values("rank_test_score")[
            ["params", "mean_test_score", "std_test_score", "rank_test_score"]
        ].reset_index(drop=True)
