"""
cosmicml.data.loader
--------------------
Load datasets from CSV, JSON, HDF5, and FITS (astronomy) formats.
"""

import pandas as pd
from pathlib import Path
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """
    Unified data loader supporting CSV, JSON, HDF5, and FITS formats.

    Example:
        >>> loader = DataLoader("data/magic_gamma.csv")
        >>> df = loader.load()
    """

    SUPPORTED = [".csv", ".json", ".h5", ".hdf5", ".fits", ".fit"]

    def __init__(self, path: str):
        self.path = Path(path)
        self._validate()

    def _validate(self):
        suffix = self.path.suffix.lower()
        if suffix not in self.SUPPORTED:
            raise ValueError(f"Unsupported format '{suffix}'. Supported: {self.SUPPORTED}")

    def load(self, **kwargs) -> pd.DataFrame:
        """Load the file and return a DataFrame."""
        suffix = self.path.suffix.lower()
        logger.info(f"Loading {suffix.upper()} file: {self.path}")

        if suffix == ".csv":
            return pd.read_csv(self.path, **kwargs)

        elif suffix == ".json":
            return pd.read_json(self.path, **kwargs)

        elif suffix in (".h5", ".hdf5"):
            key = kwargs.pop("key", "data")
            return pd.read_hdf(self.path, key=key, **kwargs)

        elif suffix in (".fits", ".fit"):
            return self._load_fits(**kwargs)

        raise ValueError(f"Cannot load: {self.path}")

    def _load_fits(self, hdu_index: int = 1, **kwargs) -> pd.DataFrame:
        """Load an astronomy FITS file into a DataFrame."""
        try:
            from astropy.io import fits
            import numpy as np
            with fits.open(self.path) as hdul:
                data = hdul[hdu_index].data
                cols = data.names
                df = pd.DataFrame({c: np.array(data[c]) for c in cols})
                logger.info(f"FITS loaded: {len(df)} rows, {len(cols)} columns")
                return df
        except ImportError:
            raise ImportError(
                "astropy is required for FITS files. Install it with: pip install astropy"
            )

    def info(self) -> dict:
        """Return basic info without loading the full file."""
        return {
            "path": str(self.path),
            "format": self.path.suffix.lower(),
            "exists": self.path.exists(),
            "size_kb": round(self.path.stat().st_size / 1024, 2) if self.path.exists() else None,
        }
