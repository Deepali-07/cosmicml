"""
cosmicml Example — Cosmic Ray Classification
Using the MAGIC Gamma Telescope dataset
"""

import pandas as pd
from sklearn.datasets import make_classification
from cosmicml import (
    DataCleaner, SmartScaler, DataBalancer,
    ModelBenchmarker, SHAPExplainer, ModelReporter
)
from cosmicml.data.splitter import DataSplitter
from xgboost import XGBClassifier

# ── 1. Load Data ────────────────────────────────────────────
# Replace with: from cosmicml import DataLoader; df = DataLoader("magic04.csv").load()
X, y = make_classification(n_samples=2000, n_features=10, weights=[0.65], random_state=42)
X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])

# ── 2. Split ─────────────────────────────────────────────────
splitter = DataSplitter(test_size=0.2, val_size=0.1, stratify=True)
X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(X, y)

# ── 3. Clean ─────────────────────────────────────────────────
cleaner = DataCleaner(strategy="median", outlier_method="iqr")
X_train = cleaner.fit_transform(X_train)
X_test  = cleaner.transform(X_test)

# ── 4. Scale ─────────────────────────────────────────────────
scaler = SmartScaler(method="standard")
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 5. Balance ───────────────────────────────────────────────
balancer = DataBalancer(strategy="smote")
X_train_bal, y_train_bal = balancer.fit_resample(X_train, y_train)

# ── 6. Benchmark Models ──────────────────────────────────────
bench = ModelBenchmarker(task="classification")
bench.add_model("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric="logloss"))
results = bench.run(X_train_bal, y_train_bal, X_test, y_test)
print("\n", results.to_string(index=False))

# ── 7. Explain with SHAP ─────────────────────────────────────
best = bench.best_model_
best.fit(X_train_bal, y_train_bal)
explainer = SHAPExplainer(best, X_train_bal)
explainer.summary(X_test)
print("\nTop Features:", explainer.top_features(X_test))

# ── 8. Report ────────────────────────────────────────────────
reporter = ModelReporter(best, task="classification", model_name="XGBoost")
reporter.report(X_test, y_test, feature_names=list(X_test.columns))
reporter.save("cosmic_ray_report.txt")
