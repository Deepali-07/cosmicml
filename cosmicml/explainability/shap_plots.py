"""
cosmicml.explainability.shap_plots
------------------------------------
One-line SHAP summary, waterfall, and beeswarm plots.
"""

import numpy as np
from ..utils.logger import get_logger

logger = get_logger(__name__)


class SHAPExplainer:
    """
    Generate SHAP explanations for any tree-based or sklearn model.

    Example:
        >>> explainer = SHAPExplainer(model, X_train)
        >>> explainer.summary(X_test)
        >>> explainer.waterfall(X_test, index=0)
        >>> explainer.beeswarm(X_test)
    """

    def __init__(self, model, X_background, model_type="auto"):
        """
        Args:
            model: A trained sklearn/XGBoost/LightGBM model.
            X_background: Background data for SHAP (usually X_train or a sample).
            model_type (str): 'tree', 'linear', 'kernel', or 'auto'.
        """
        try:
            import shap
        except ImportError:
            raise ImportError("shap is required. Install with: pip install shap")

        self._shap = shap
        self.model = model
        self.X_background = X_background
        self.model_type = model_type
        self._explainer = self._build_explainer()
        self._shap_values = None

    def _build_explainer(self):
        shap = self._shap
        model_name = type(self.model).__name__.lower()

        is_tree = any(k in model_name for k in ["xgb", "lgbm", "forest", "boosting", "tree"])
        is_linear = any(k in model_name for k in ["logistic", "linear", "ridge", "lasso"])

        if self.model_type == "tree" or (self.model_type == "auto" and is_tree):
            logger.info("Using TreeExplainer")
            return shap.TreeExplainer(self.model)
        elif self.model_type == "linear" or (self.model_type == "auto" and is_linear):
            logger.info("Using LinearExplainer")
            return shap.LinearExplainer(self.model, self.X_background)
        else:
            logger.info("Using KernelExplainer (slower for large data)")
            predict_fn = (
                self.model.predict_proba
                if hasattr(self.model, "predict_proba")
                else self.model.predict
            )
            sample = shap.sample(self.X_background, 100)
            return shap.KernelExplainer(predict_fn, sample)

    def _compute(self, X):
        """Compute SHAP values (cached)."""
        import pandas as pd
        vals = self._explainer.shap_values(X)
        # For binary classification, use class-1 values
        if isinstance(vals, list) and len(vals) == 2:
            vals = vals[1]
        self._shap_values = vals
        self._X = X
        return vals

    def summary(self, X, plot_type="bar", max_display=15):
        """SHAP summary plot."""
        import shap, matplotlib.pyplot as plt
        vals = self._compute(X)
        shap.summary_plot(vals, X, plot_type=plot_type, max_display=max_display, show=False)
        plt.tight_layout()
        plt.show()
        logger.info("Summary plot generated.")

    def beeswarm(self, X, max_display=15):
        """SHAP beeswarm plot."""
        import shap, matplotlib.pyplot as plt
        vals = self._compute(X)
        explanation = shap.Explanation(
            values=vals,
            base_values=self._explainer.expected_value if not isinstance(
                self._explainer.expected_value, list
            ) else self._explainer.expected_value[1],
            data=np.array(X),
            feature_names=list(X.columns) if hasattr(X, "columns") else None
        )
        shap.plots.beeswarm(explanation, max_display=max_display, show=False)
        plt.tight_layout()
        plt.show()

    def waterfall(self, X, index=0):
        """SHAP waterfall plot for a single prediction."""
        import shap, matplotlib.pyplot as plt
        vals = self._compute(X)
        base = (
            self._explainer.expected_value
            if not isinstance(self._explainer.expected_value, list)
            else self._explainer.expected_value[1]
        )
        explanation = shap.Explanation(
            values=vals[index],
            base_values=base,
            data=np.array(X)[index],
            feature_names=list(X.columns) if hasattr(X, "columns") else None
        )
        shap.plots.waterfall(explanation, show=False)
        plt.tight_layout()
        plt.show()

    def top_features(self, X, n=10) -> list:
        """Return top-n most important features by mean |SHAP|."""
        import pandas as pd
        vals = self._compute(X)
        importance = np.abs(vals).mean(axis=0)
        cols = list(X.columns) if hasattr(X, "columns") else [f"f{i}" for i in range(len(importance))]
        return sorted(zip(cols, importance), key=lambda x: x[1], reverse=True)[:n]
