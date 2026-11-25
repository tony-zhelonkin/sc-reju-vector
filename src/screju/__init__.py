"""Batch vector projections and resampling summaries."""

from .axis import Axis, Projection, project
from .bands import Bands, band_share
from .intervals import fieller_interval, percentile_interval
from .resample import Resampler

__version__ = "0.1.0"

__all__ = [
    "Axis",
    "project",
    "Projection",
    "Bands",
    "Resampler",
    "percentile_interval",
    "fieller_interval",
    "band_share",
    "__version__",
]
