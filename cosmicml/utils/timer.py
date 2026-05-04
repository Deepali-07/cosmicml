"""
cosmicml.utils.timer
---------------------
Execution timer decorator and context manager.
"""

import time
import functools
from .logger import get_logger

logger = get_logger(__name__)


def timer(func):
    """
    Decorator to time any function.

    Example:
        >>> @timer
        ... def train_model(X, y):
        ...     model.fit(X, y)
        [cosmicml] train_model completed in 3.42s
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        elapsed = round(time.time() - t0, 3)
        logger.info(f"{func.__name__} completed in {elapsed}s")
        return result
    return wrapper


class TimeIt:
    """
    Context manager for timing code blocks.

    Example:
        >>> with TimeIt("data loading"):
        ...     df = pd.read_csv("big_file.csv")
        [cosmicml] data loading: 1.23s
    """

    def __init__(self, label="block"):
        self.label = label

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, *args):
        elapsed = round(time.time() - self._start, 3)
        logger.info(f"{self.label}: {elapsed}s")
        self.elapsed = elapsed
