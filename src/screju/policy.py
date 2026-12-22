"""Dated policies for replicated positions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PositionPolicy:
    name: str
    min_units: int
    axis_variance_multiple: float
    exchange_units: int
    max_exchange_rank: int
    max_distance_ratio: float
    driver_share: float
    response_shift: float

    def real_axis(self, D, V):
        """Test whether the corrected axis defines a usable denominator."""
        return D > 0 and D >= self.axis_variance_multiple * V


_POLICIES = {
    "2026-12": PositionPolicy(
        name="2026-12",
        min_units=3,
        axis_variance_multiple=1,
        exchange_units=4,
        max_exchange_rank=2,
        max_distance_ratio=1,
        driver_share=0.5,
        response_shift=0.25,
    ),
}


def position_policy(name):
    """Return the immutable policy registered under a date."""
    return _POLICIES[name]


_POSITION_FLAG_RECORDS = {
    (False, False): ("", ""),
    (True, False): ("few_genes", "reference"),
    (False, True): ("one_gene_response", "response"),
    (True, True): ("few_genes;one_gene_response", "both"),
}


def _position_flags(reference, response):
    """Return the established flag token string and case for a shown position."""
    return _POSITION_FLAG_RECORDS[reference, response]
