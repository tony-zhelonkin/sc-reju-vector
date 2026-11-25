"""Batch axes and orthogonal projections."""

from dataclasses import dataclass, field

import numpy as np


def _coordinates(values, name):
    values = np.asarray(values)
    if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] == 0):
        raise ValueError(f"{name} must have shape (n,) or (n, d) with d >= 1")
    if values.dtype.kind not in "iuf":
        values = values.astype(float)
    return values


def _matching_coordinates(values, expected_shape, name):
    values = _coordinates(values, name)
    if values.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}")
    return values


def _difference(left, right):
    dtype = float if left.dtype.kind in "iu" and right.dtype.kind in "iu" else None
    return np.subtract(left, right, dtype=dtype)


@dataclass(frozen=True, eq=False)
class Axis:
    """Directions with optional origins, with one axis per row.

    Shape (n,) represents n scalar cases. Use (1, d) for one d-dimensional case.
    """

    direction: np.ndarray
    origin: np.ndarray | None = None
    _finite: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        direction = _coordinates(self.direction, "direction").copy()
        origin = self.origin
        finite = np.isfinite(_rows(direction)).all(axis=1)
        if origin is not None:
            origin = _matching_coordinates(origin, direction.shape, "origin").copy()
            finite &= np.isfinite(_rows(origin)).all(axis=1)
            origin.setflags(write=False)
        direction.setflags(write=False)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "_finite", finite)

    @classmethod
    def between(cls, origin, target):
        """Build directions by subtracting each origin from its target."""
        origin = _coordinates(origin, "origin")
        target = _matching_coordinates(target, origin.shape, "target")
        finite = np.isfinite(_rows(origin)).all(axis=1) & np.isfinite(_rows(target)).all(axis=1)
        with np.errstate(invalid="ignore", over="ignore"):
            axis = cls(_difference(target, origin), origin)
        object.__setattr__(axis, "_finite", finite)
        return axis

    @classmethod
    def along(cls, direction, origin=None):
        """Build axes from explicit directions and optional origins."""
        return cls(direction, origin)


def _rows(values):
    return values[:, None] if values.ndim == 1 else values


def _row_vector(values, n, name, dtype=None):
    values = np.asarray(values, dtype=dtype)
    if values.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},)")
    return values


@dataclass(frozen=True, eq=False)
class Projection:
    """Projection arrays with independent flags and one reason per row."""

    r: np.ndarray
    residual: np.ndarray
    residual_norm: np.ndarray
    norm: np.ndarray
    axis_norm: np.ndarray
    cosine: np.ndarray
    foot: np.ndarray | None
    reason: np.ndarray
    flags: dict[str, np.ndarray]


def project(point, axis, floor=None, magnitude=None, valid=None):
    """Project points onto axes of the same shape.

    Shape (n,) represents n scalar cases. Use (1, d) for one d-dimensional case.
    Residuals and feet have shape (n, d). A foot requires an origin.
    ``floor`` is a finite positive scalar. ``magnitude`` and ``valid`` are per-row arrays.
    """
    point = _rows(_matching_coordinates(point, axis.direction.shape, "point"))
    direction = _rows(axis.direction)
    origin = None if axis.origin is None else _rows(axis.origin)
    n, d = point.shape
    valid = np.ones(n, dtype=bool) if valid is None else _row_vector(valid, n, "valid", bool)
    if magnitude is not None:
        magnitude = _row_vector(magnitude, n, "magnitude", float)
    if floor is not None:
        floor = np.asarray(floor, dtype=float)
        if floor.ndim != 0 or not np.isfinite(floor) or floor <= 0:
            raise ValueError("floor must be a finite positive scalar")

    unmeasured = ~axis._finite | ~np.isfinite(point).all(axis=1) | ~valid
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        displacement = point if origin is None else _difference(point, origin)
        a = direction.astype(float) if direction.dtype.kind in "iu" else direction
        v = displacement.astype(float) if displacement.dtype.kind in "iu" else displacement
        axis_norm = np.hypot.reduce(a, axis=1)
        norm = np.hypot.reduce(v, axis=1)
        if d == 1:
            r = displacement[:, 0] / direction[:, 0]
            cosine = np.sign(displacement[:, 0]) * np.sign(direction[:, 0])
            cosine = cosine.astype(r.dtype, copy=False)
            cosine[(norm == 0) | (axis_norm == 0)] = np.nan
        else:
            axis_squared = np.sum(a * a, axis=1)
            dot = np.sum(v * a, axis=1)
            r = dot / axis_squared
            cosine = dot / (norm * axis_norm)

        degenerate_axis = axis._finite & (axis_norm == 0)
        unmeasured |= ~degenerate_axis & ~np.isfinite(r)
        unavailable = unmeasured | degenerate_axis
        r[unavailable] = np.nan
        cosine[unavailable] = np.nan
        offset = r[:, None] * direction
        residual = displacement - offset
        residual_norm = np.hypot.reduce(residual, axis=1)
        foot = None if origin is None else origin + offset

    below_floor = np.zeros(n, dtype=bool)
    if floor is not None:
        magnitude = axis_norm if magnitude is None else np.abs(magnitude)
        below_floor = np.isfinite(r) & (magnitude < floor)

    flags = {"unmeasured": unmeasured, "degenerate_axis": degenerate_axis, "below_floor": below_floor}
    reason = np.full(n, None, dtype=object)
    for name, mask in reversed(flags.items()):
        reason[mask] = name

    return Projection(r, residual, residual_norm, norm, axis_norm, cosine, foot, reason, flags)
