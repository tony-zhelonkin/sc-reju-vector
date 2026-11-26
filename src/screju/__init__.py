"""Batch vector projections and resampling summaries."""

from .axis import Axis, Projection, project
from .bands import Bands, band_share
from .intervals import fieller_interval, percentile_interval
from .resample import Resampler
from .sets import SetProjection, project_set

__version__ = "0.2.0"

__all__ = [
    "Axis",
    "project",
    "Projection",
    "project_set",
    "SetProjection",
    "Bands",
    "Resampler",
    "percentile_interval",
    "fieller_interval",
    "band_share",
    "__version__",
]
