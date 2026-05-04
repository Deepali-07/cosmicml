"""
Tests for cosmicml core modules
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier


# ── Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    X, y = make_classification(n_samples=300, n_features=8, random_state=42)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df.iloc[5, 2] = np.nan
    df.iloc[10, 4] = np.nan
    df["target"] = y
    return df


@pytest.fixture
def split_data():
    X, y = make_classification(n_samples=500, n_features=8,
                                weights=[0.7], random_state=42)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    return X, y


# ── DataCleaner ──────────────────────────────────────────────

def test_cleaner_removes_nulls(sample_df):
    from cosmicml.preprocess.cleaner import DataCleaner
    df = sample_df.drop(columns=["target"])
    cleaner = DataCleaner(strategy="median")
    result = cleaner.fit_transform(df)
    assert result.isna().sum().sum() == 0


def test_cleaner_missing_report(sample_df):
    from cosmicml.preprocess.cleaner import DataCleaner
    df = sample_df.drop(columns=["target"])
    cleaner = DataCleaner()
    report = cleaner.missing_report(df)
    assert len(report) == 2  # 2 columns have nulls


# ── SmartScaler ──────────────────────────────────────────────

def test_scaler_fit_transform(split_data):
    from cosmicml.preprocess.scaler import SmartScaler
    X, _ = split_data
    scaler = SmartScaler(method="standard")
    X_scaled = scaler.fit_transform(X)
    assert abs(X_scaled.mean().mean()) < 0.1


def test_scaler_revert(split_data):
    from cosmicml.preprocess.scaler import SmartScaler
    X, _ = split_data
    scaler = SmartScaler(method="minmax")
    X_scaled = scaler.fit_transform(X)
    X_back = scaler.revert(X_scaled)
    np.testing.assert_array_almost_equal(X.values, X_back.values, decimal=5)


# ── DataSplitter ─────────────────────────────────────────────

def test_splitter_sizes(split_data):
    from cosmicml.data.splitter import DataSplitter
    X, y = split_data
    splitter = DataSplitter(test_size=0.2, val_size=0.1)
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(X, y)
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(X)
    assert len(X_test) == pytest.approx(len(X) * 0.2, abs=2)


# ── ModelBenchmarker ─────────────────────────────────────────

def test_benchmarker_returns_dataframe(split_data):
    from cosmicml.training.benchmarker import ModelBenchmarker
    X, y = split_data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    bench = ModelBenchmarker(task="classification")
    results = bench.run(X_train, y_train, X_test, y_test)
    assert isinstance(results, pd.DataFrame)
    assert "Model" in results.columns
    assert len(results) > 0


def test_benchmarker_has_best_model(split_data):
    from cosmicml.training.benchmarker import ModelBenchmarker
    X, y = split_data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    bench = ModelBenchmarker(task="classification")
    bench.run(X_train, y_train, X_test, y_test)
    assert bench.best_model_ is not None


# ── ModelReporter ─────────────────────────────────────────────

def test_reporter_generates_text(split_data):
    from cosmicml.explainability.report import ModelReporter
    X, y = split_data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)

    reporter = ModelReporter(model, task="classification")
    text = reporter.report(X_test, y_test)
    assert "cosmicml" in text
    assert "Classification Report" in text


# ── Utils ─────────────────────────────────────────────────────

def test_timer_decorator():
    from cosmicml.utils.timer import timer

    @timer
    def dummy():
        return 42

    result = dummy()
    assert result == 42


def test_timeit_context():
    from cosmicml.utils.timer import TimeIt
    with TimeIt("test_block") as t:
        _ = sum(range(1000))
    assert t.elapsed >= 0
