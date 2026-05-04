"""
cosmicml.explainability.report
-------------------------------
Auto-generate a human-readable model performance report.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import (
    classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error
)
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelReporter:
    """
    Generate a clean model report for classification or regression.

    Example:
        >>> reporter = ModelReporter(model, task="classification")
        >>> reporter.report(X_test, y_test)
        >>> reporter.save("report.txt")
    """

    def __init__(self, model, task="classification", model_name=None):
        self.model = model
        self.task = task
        self.model_name = model_name or type(model).__name__
        self._report_text = ""

    def report(self, X_test, y_test, feature_names=None) -> str:
        """Generate and print the report."""
        y_pred = self.model.predict(X_test)
        lines = []

        lines.append("=" * 60)
        lines.append(f"  cosmicml Model Report")
        lines.append(f"  Model     : {self.model_name}")
        lines.append(f"  Task      : {self.task.capitalize()}")
        lines.append(f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  Test Size : {len(y_test)} samples")
        lines.append("=" * 60)

        if self.task == "classification":
            lines.append("\n📊 Classification Report:\n")
            lines.append(classification_report(y_test, y_pred))

            cm = confusion_matrix(y_test, y_pred)
            lines.append("🔲 Confusion Matrix:")
            lines.append(str(cm))

        else:
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            lines.append("\n📊 Regression Metrics:")
            lines.append(f"  RMSE : {rmse:.4f}")
            lines.append(f"  MAE  : {mae:.4f}")
            lines.append(f"  R²   : {r2:.4f}")

        # Feature importances
        if hasattr(self.model, "feature_importances_"):
            fi = self.model.feature_importances_
            cols = feature_names or [f"f{i}" for i in range(len(fi))]
            top = sorted(zip(cols, fi), key=lambda x: x[1], reverse=True)[:10]
            lines.append("\n🌟 Top 10 Feature Importances:")
            for name, imp in top:
                bar = "█" * int(imp * 50)
                lines.append(f"  {name:<25} {imp:.4f}  {bar}")

        lines.append("\n" + "=" * 60)

        self._report_text = "\n".join(lines)
        print(self._report_text)
        return self._report_text

    def save(self, filepath: str):
        """Save the report to a text file."""
        if not self._report_text:
            raise RuntimeError("Call .report() first.")
        with open(filepath, "w") as f:
            f.write(self._report_text)
        logger.info(f"Report saved to {filepath}")
