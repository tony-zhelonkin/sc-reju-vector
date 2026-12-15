"""Batch vector projections and resampling summaries."""

from .axis import Axis, Projection, project
from .bands import Bands, band_share
from .intervals import fieller_interval, percentile_interval
from .position import (
    POSITION_BANDS,
    POSITION_EDGES,
    POSITION_REASONS,
    interval_side_from_draws,
    per_unit_position,
    pooled_position,
    toward_origin,
)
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
    "POSITION_BANDS",
    "POSITION_EDGES",
    "POSITION_REASONS",
    "interval_side_from_draws",
    "per_unit_position",
    "pooled_position",
    "toward_origin",
    "__version__",
]
