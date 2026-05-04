"""
cosmicml — From raw data to model insights, for Earth and beyond.
A Python toolkit for ML practitioners and space data enthusiasts.
"""

from .preprocess.cleaner import DataCleaner
from .preprocess.scaler import SmartScaler
from .preprocess.balancer import DataBalancer
from .training.benchmarker import ModelBenchmarker
from .training.tuner import HyperparamTuner
from .explainability.shap_plots import SHAPExplainer
from .explainability.report import ModelReporter
from .data.loader import DataLoader
from .data.splitter import DataSplitter
from .utils.logger import get_logger
from .utils.timer import timer

__version__ = "0.1.0"
__author__ = "Deepali"
__all__ = [
    "DataCleaner", "SmartScaler", "DataBalancer",
    "ModelBenchmarker", "HyperparamTuner",
    "SHAPExplainer", "ModelReporter",
    "DataLoader", "DataSplitter",
    "get_logger", "timer",
]
