"""Projections whose coordinates are set members."""

from dataclasses import dataclass

import numpy as np

from .axis import Axis, Projection, _difference, _matching_coordinates, _row_vector, _rows, project


@dataclass(frozen=True, eq=False)
class SetProjection(Projection):
    """A projection with per-row member counts and per-member masks."""

    members_used: np.ndarray
    missing: np.ndarray
    weak: np.ndarray


def project_set(point, axis, *, weights=None, member_floor=None, floor=None, magnitude=None, valid=None):
    """Project over the finite, positive-weight members of each row.

    Weights have one entry per member. Weak members contribute to the reading.
    Norms use the weighted inner product. Residuals and feet use the input
    coordinates, with missing members zeroed on rows with a reading.
    """
    coordinates = _matching_coordinates(point, axis.direction.shape, "point")
    direction = _rows(axis.direction)
    origin = None if axis.origin is None else _rows(axis.origin)
    n, d = direction.shape
    missing = ~np.isfinite(_rows(coordinates)) | ~np.isfinite(direction)
    if origin is not None:
        missing |= ~np.isfinite(origin)

    scale = None
    if weights is not None:
        weights = _row_vector(weights, d, "weights")
        if weights.dtype.kind not in "iufb":
            raise ValueError("weights must be finite and nonnegative")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("weights must be finite and nonnegative")
        missing |= weights == 0
        scale = np.sqrt(np.where(weights > 0, weights, 1.))

    weak = np.zeros_like(missing)
    if member_floor is not None:
        member_floor = np.asarray(member_floor)
        if (member_floor.ndim != 0 or member_floor.dtype.kind not in "iufb"
                or not np.isfinite(member_floor) or member_floor <= 0):
            raise ValueError("member_floor must be a finite positive scalar")
        weak = ~missing & (direction > -member_floor.item()) & (direction < member_floor)

    members_used = (~missing).sum(axis=1)
    if (members_used == 0).any():
        if valid is not None:
            valid = _row_vector(valid, n, "valid", bool)
        valid = (members_used > 0) if valid is None else valid & (members_used > 0)

    if weights is None and (d == 1 or not missing.any()):
        reading = project(point, axis, floor=floor, magnitude=magnitude, valid=valid)
        residual, foot = reading.residual, reading.foot
    else:
        masked_direction = np.where(missing, 0, direction)
        masked_point = np.where(missing, 0, _rows(coordinates))
        masked_origin = None if origin is None else np.where(missing, 0, origin)
        if scale is None:
            reading = project(masked_point, Axis.along(masked_direction, masked_origin),
                              floor=floor, magnitude=magnitude, valid=valid)
            residual, foot = reading.residual, reading.foot
        else:
            with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
                displacement = masked_point if masked_origin is None else _difference(masked_point, masked_origin)
                scaled_axis = Axis.along(masked_direction * scale)
                reading = project(displacement * scale, scaled_axis, floor=floor, magnitude=magnitude, valid=valid)
                residual = reading.residual / scale
                foot = None if masked_origin is None else masked_origin + reading.r[:, None] * masked_direction

    missing_member = missing.any(axis=1)
    weak_member = weak.any(axis=1)
    flags = {**reading.flags, "missing_member": missing_member, "weak_member": weak_member}
    reason = reading.reason.copy()
    no_reason = np.equal(reason, None)
    reason[no_reason & weak_member] = "weak_member"
    reason[no_reason & missing_member] = "missing_member"
    return SetProjection(reading.r, residual, reading.residual_norm, reading.norm,
                         reading.axis_norm, reading.cosine, foot, reason, flags,
                         members_used, missing, weak)
