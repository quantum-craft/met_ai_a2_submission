"""The problem instance: data model and validation (format version 1).

Conventions:
  * Cell (r, c) has its centre at the continuous coordinate (r, c); (0, 0) is the top-left cell.
    Passenger coordinates use the same continuous frame and may be fractional.
    Real distance = coordinate distance * cell_size.
  * Raw costs, coordinates and weights are float64. Masks are bool. The one-way layer is uint8.
  * Passengers are never merged or snapped to cell centres; row i of `passengers` is passenger i.
  * Fixed-point rounding is floor(x + 0.5) everywhere (see `to_fixed`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np

FORMAT_VERSION = 1

STATUS_OK = "OK"
STATUS_INVALID_INPUT = "INVALID_INPUT"
STATUS_INFEASIBLE = "INFEASIBLE"

K_MODES = ("exact", "at_most")
WALK_METRICS = ("euclidean", "grid")

# Direction k of the one-way layer: bit k set = the bus may leave the cell towards DIRS[k].
# Order: N, NE, E, SE, S, SW, W, NW (north = decreasing row).
DIRS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
DIR_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


class InvalidInput(ValueError):
    """The input violates the format. `field` names the offending field."""

    def __init__(self, field_name: str, message: str):
        super().__init__(f"{field_name}: {message}")
        self.field = field_name
        self.message = message


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_real(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


@dataclass(frozen=True)
class Options:
    walk_metric: str = "euclidean"
    walk_limit: Optional[float] = None       # maximum walking distance (real units); None = no limit
    walk_to_B_allowed: bool = True           # a passenger may skip the bus and walk straight to B
    A_is_stop: bool = False                  # A is a free boarding point
    stops_on_endpoints: bool = True          # a stop may be placed on the cell of A or B (it costs and counts)
    end_is_absorbing: bool = True            # the route ends the first time the bus reaches B
    trips_per_period: int = 1                # N: objective = setup + N * (driving + walking)
    fixed_point_scale: Optional[int] = None  # None = floating point; otherwise costs are scaled and rounded

    def validate(self) -> None:
        if self.walk_metric not in WALK_METRICS:
            raise InvalidInput("options.walk_metric", f"must be one of {WALK_METRICS}, got {self.walk_metric!r}")
        if self.walk_limit is not None:
            if not _is_real(self.walk_limit) or not math.isfinite(self.walk_limit) or self.walk_limit <= 0:
                raise InvalidInput("options.walk_limit", "must be null or a positive finite number")
        for name in ("walk_to_B_allowed", "A_is_stop", "stops_on_endpoints", "end_is_absorbing"):
            if not isinstance(getattr(self, name), bool):
                raise InvalidInput(f"options.{name}", "must be true or false")
        if not _is_int(self.trips_per_period) or self.trips_per_period < 1:
            raise InvalidInput("options.trips_per_period", "must be a positive integer")
        if self.fixed_point_scale is not None:
            if not _is_int(self.fixed_point_scale) or self.fixed_point_scale < 1:
                raise InvalidInput("options.fixed_point_scale", "must be null or a positive integer")


OPTION_NAMES = tuple(f.name for f in fields(Options))


def _check_layer(name: str, a, shape, dtype) -> None:
    if not isinstance(a, np.ndarray):
        raise InvalidInput(f"layers.{name}", "must be a NumPy array")
    if a.dtype != np.dtype(dtype):
        raise InvalidInput(f"layers.{name}", f"dtype must be {np.dtype(dtype).name}, got {a.dtype.name}")
    if a.shape != shape:
        raise InvalidInput(f"layers.{name}", f"shape must be {shape}, got {a.shape}")


def _check_cost(name: str, a: np.ndarray, allow_zero: bool) -> None:
    if np.isnan(a).any():
        raise InvalidInput(f"layers.{name}", "contains NaN")
    if np.isneginf(a).any():
        raise InvalidInput(f"layers.{name}", "contains -inf")
    finite = a[np.isfinite(a)]
    if allow_zero:
        if (finite < 0).any():
            raise InvalidInput(f"layers.{name}", "finite values must be >= 0")
    elif (finite <= 0).any():
        raise InvalidInput(f"layers.{name}", "finite values must be > 0")


@dataclass
class Instance:
    rows: int
    cols: int
    cell_size: float
    drive_cost: np.ndarray                    # float64 (rows, cols); terrain multiplier, +inf = bus cannot enter
    stop_cost: np.ndarray                     # float64 (rows, cols); +inf = no stop possible
    bus_forbidden: np.ndarray                 # bool (rows, cols)
    stop_forbidden: np.ndarray                # bool (rows, cols)
    A: tuple
    B: tuple
    passengers: np.ndarray                    # float64 (P, 3): row, col, weight
    K: int
    beta_bus: float
    gamma_walk: float
    k_mode: str = "exact"
    connectivity: int = 8
    walk_forbidden: Optional[np.ndarray] = None   # bool (rows, cols); only with walk_metric == "grid"
    walk_cost: Optional[np.ndarray] = None        # float64 (rows, cols); only with walk_metric == "grid"
    drive_exit_mask: Optional[np.ndarray] = None  # uint8 (rows, cols); one-way streets
    options: Options = field(default_factory=Options)

    # ------------------------------------------------------------------ derived
    @property
    def shape(self) -> tuple:
        return (self.rows, self.cols)

    @property
    def n_passengers(self) -> int:
        return int(self.passengers.shape[0])

    def drivable(self) -> np.ndarray:
        """Cells the bus may occupy."""
        return np.isfinite(self.drive_cost) & ~self.bus_forbidden

    def stoppable(self) -> np.ndarray:
        """Cells where a stop may be built, before reachability and the endpoint rule are applied."""
        return np.isfinite(self.stop_cost) & ~self.stop_forbidden & self.drivable()

    # ------------------------------------------------------------------ validation
    def validate(self) -> "Instance":
        """Raises InvalidInput on the first violation; returns self otherwise."""
        if not _is_int(self.rows) or self.rows < 1:
            raise InvalidInput("grid.rows", "must be a positive integer")
        if not _is_int(self.cols) or self.cols < 1:
            raise InvalidInput("grid.cols", "must be a positive integer")
        if not _is_real(self.cell_size) or not math.isfinite(self.cell_size) or self.cell_size <= 0:
            raise InvalidInput("grid.cell_size", "must be a positive finite number")
        if self.connectivity != 8:
            raise InvalidInput("grid.connectivity", "format version 1 supports 8 only")
        shape = (self.rows, self.cols)

        _check_layer("drive_cost", self.drive_cost, shape, np.float64)
        _check_layer("stop_cost", self.stop_cost, shape, np.float64)
        _check_layer("bus_forbidden", self.bus_forbidden, shape, np.bool_)
        _check_layer("stop_forbidden", self.stop_forbidden, shape, np.bool_)
        _check_cost("drive_cost", self.drive_cost, allow_zero=False)
        _check_cost("stop_cost", self.stop_cost, allow_zero=True)
        if self.walk_forbidden is not None:
            _check_layer("walk_forbidden", self.walk_forbidden, shape, np.bool_)
        if self.walk_cost is not None:
            _check_layer("walk_cost", self.walk_cost, shape, np.float64)
            _check_cost("walk_cost", self.walk_cost, allow_zero=False)
        if self.drive_exit_mask is not None:
            _check_layer("drive_exit_mask", self.drive_exit_mask, shape, np.uint8)

        if not isinstance(self.options, Options):
            raise InvalidInput("options", "must be an Options object")
        self.options.validate()
        if self.options.walk_metric == "euclidean" and (self.walk_forbidden is not None or self.walk_cost is not None):
            # never ignore a layer silently
            raise InvalidInput("layers.walk_forbidden/walk_cost",
                               'walking layers are only used with options.walk_metric == "grid"')

        drivable = self.drivable()
        for name, cell in (("A", self.A), ("B", self.B)):
            if (not isinstance(cell, (tuple, list)) or len(cell) != 2 or not all(_is_int(v) for v in cell)):
                raise InvalidInput(name, "must be [row, col] with integer entries")
            r, c = cell
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise InvalidInput(name, f"cell {list(cell)} is outside the grid")
            if not drivable[r, c]:
                raise InvalidInput(name, f"cell {list(cell)} is not drivable")
        if tuple(self.A) == tuple(self.B):
            raise InvalidInput("B", "A and B are the same cell; ring routes are not part of format version 1")

        p = self.passengers
        if not isinstance(p, np.ndarray) or p.dtype != np.float64 or p.ndim != 2 or p.shape[1] != 3:
            raise InvalidInput("passengers", "must be a float64 array of shape (P, 3): row, col, weight")
        if not np.isfinite(p).all():
            raise InvalidInput("passengers", "contains NaN or infinity")
        if (p[:, 2] < 0).any():
            raise InvalidInput("passengers", "weights must be >= 0")
        if p.shape[0] and ((p[:, 0] < -0.5).any() or (p[:, 0] > self.rows - 0.5).any()
                           or (p[:, 1] < -0.5).any() or (p[:, 1] > self.cols - 0.5).any()):
            raise InvalidInput("passengers", "a passenger lies outside the map")

        if not _is_int(self.K) or self.K < 1:
            raise InvalidInput("K", "must be a positive integer")
        if self.k_mode not in K_MODES:
            raise InvalidInput("k_mode", f"must be one of {K_MODES}, got {self.k_mode!r}")
        for name, v in (("weights.beta_bus", self.beta_bus), ("weights.gamma_walk", self.gamma_walk)):
            if not _is_real(v) or not math.isfinite(v) or v < 0:
                raise InvalidInput(name, "must be a finite number >= 0")
        return self

    # ------------------------------------------------------------------ comparison
    def identical(self, other: "Instance") -> bool:
        """Bit-for-bit equality of every stored value (arrays: same dtype, shape and bytes)."""
        if not isinstance(other, Instance):
            return False
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
                    return False
                if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                    return False
            elif f.name in ("A", "B"):
                if tuple(a) != tuple(b):
                    return False
            elif a != b or type(a) is not type(b):
                return False
        return True


def unsupported_features(inst: Instance) -> list:
    """Settings that are valid in the format but that no solver stage implements yet.

    A solver entry point must call this and refuse the instance (INVALID_INPUT, naming the setting)
    instead of ignoring the setting. The list shrinks as milestones land.
    """
    out = []
    if inst.options.walk_metric != "euclidean":
        out.append('options.walk_metric = "grid" (walking on its own network; variant V10)')
    if inst.options.A_is_stop:
        out.append("options.A_is_stop = true")
    if not inst.options.end_is_absorbing:
        out.append("options.end_is_absorbing = false")
    if inst.k_mode != "exact":
        out.append('k_mode = "at_most"')
    return out


def to_fixed(x, scale: int):
    """Fixed-point rounding used everywhere: floor(x * scale + 0.5), as int64.

    The input must be float64 and non-negative. Not np.rint (ties to even) and not a language's
    built-in round; C++ uses the same expression.
    """
    a = np.asarray(x)
    if a.dtype != np.float64:
        raise TypeError(f"to_fixed needs float64 input, got {a.dtype}")
    if (a < 0).any():
        raise ValueError("to_fixed needs non-negative input")
    if not np.isfinite(a).all():
        raise ValueError("to_fixed needs finite input")
    out = np.floor(a * scale + 0.5).astype(np.int64)
    return out if out.ndim else int(out)
