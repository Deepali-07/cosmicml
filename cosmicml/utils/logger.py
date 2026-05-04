"""
cosmicml.utils.logger
----------------------
Clean, colored logging for cosmicml.
"""

import logging
import sys


def get_logger(name: str, level=logging.INFO) -> logging.Logger:
    """
    Get a configured logger for a cosmicml module.

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Model training started.")
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="[cosmicml] %(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(level)
    logger.propagate = False
    return logger
