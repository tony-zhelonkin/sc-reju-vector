"""Batch vector projections and resampling summaries."""

from .axis import Axis, Projection, project
from .bands import Bands, band_share
from .intervals import fieller_interval, percentile_interval
from .position import (
    CORRECTED_POSITION_REASONS,
    CORRECTED_POSITION_STATES,
    corrected_position,
    corrected_positions,
    exchange_rank,
    POSITION_BANDS,
    POSITION_EDGES,
    POSITION_REASONS,
    interval_side_from_draws,
    per_unit_position,
    pooled_position,
    toward_origin,
)
from .policy import position_policy
from .resample import Resampler
from .sets import SetProjection, project_set
from .shared_anchor import shared_anchor_exchange_rank, shared_anchor_position, shared_anchor_positions

__version__ = "0.4.0"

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
    "CORRECTED_POSITION_REASONS",
    "CORRECTED_POSITION_STATES",
    "corrected_position",
    "corrected_positions",
    "exchange_rank",
    "position_policy",
    "shared_anchor_position",
    "shared_anchor_exchange_rank",
    "shared_anchor_positions",
    "__version__",
]
