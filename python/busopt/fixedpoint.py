"""Fixed-point mode for network problems: round every cost to an integer first, then solve as usual.

    quantised, unit = quantise(inst, scale)

All costs of `quantised` are whole numbers (stored as float64): arc, turn and walking costs are multiples of
1/scale of the original unit, passenger weights multiples of 1/weight_scale. Sums of whole numbers below 2**53
are exact in float64. We check this for the solver's routes (up to K+1 simple shortest legs), walking
costs and totals, including the number of trips. `unit` is the factor between the two objectives:
quantised total / unit ~ original total.

What rounding changes is the problem itself (each arc is rounded on its own, so a route of many short arcs can
drift). The lower bound still uses fractional prices, so it is
a floating-point number even in this mode.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np

from .network import NetInstance, _is_int


_EXACT_LIMIT = 2**53


def _check_precision(q: NetInstance) -> None:
    """Calculate conservative bounds in Python integers so the check itself cannot round."""
    trips = int(q.options.trips_per_period)
    beta = trips * int(q.beta_bus)
    gamma = trips * int(q.gamma_walk)
    k = min(int(q.K), q.n_sites)
    setup = sum(map(int, np.sort(q.site_cost)[::-1][:k]))
    # Each simple leg can visit any arc and turn at most once. Successive
    # legs can reuse them. A shortest walk can also be taken simple.
    drive = (k + 1) * (sum(map(int, q.arc_cost)) + sum(map(int, q.turn_cost)))
    distance = sum(map(int, q.walk_cost)) + int(q.pax_access_cost.max(initial=0.0))
    weights = sum(map(int, q.pax_weight))
    walk = weights * distance
    total = setup + beta * drive + gamma * walk
    # Individual components still need to be exact when their coefficient is zero.
    if max(trips, beta, gamma, drive, distance, weights, walk, total, q.options.walk_limit or 0) >= _EXACT_LIMIT:
        raise ValueError("the scales are too large for exact float64 costs")


def quantise(inst: NetInstance, scale: int, weight_scale: int = 1000):
    if inst.options.walk_metric != "network":
        raise ValueError("fixed-point mode is defined for the walking network only")
    if any(not _is_int(v) or v < 1 for v in (scale, weight_scale)):
        raise ValueError("scales must be positive integers")
    inst.validate()
    scale, weight_scale = int(scale), int(weight_scale)
    gamma_scale = 1 if float(inst.gamma_walk).is_integer() else 1000
    unit = scale * weight_scale * gamma_scale
    if unit >= _EXACT_LIMIT:
        raise ValueError("the scales are too large for exact float64 costs")
    q = copy.copy(inst)
    try:
        with np.errstate(over="raise", invalid="raise"):
            q.arc_cost = np.maximum(1.0, np.rint(inst.arc_cost * scale))  # an arc never becomes free
            q.turn_cost = np.rint(inst.turn_cost * scale)
            q.walk_cost = np.rint(inst.walk_cost * scale)
            q.pax_access_cost = np.rint(inst.pax_access_cost * scale)
            q.pax_weight = np.rint(inst.pax_weight * weight_scale)
            q.site_cost = np.rint(inst.site_cost * unit)
            q.beta_bus = float(round(float(inst.beta_bus) * weight_scale * gamma_scale))
            q.gamma_walk = float(round(float(inst.gamma_walk) * gamma_scale))
            limit = inst.options.walk_limit
            q.options = dataclasses.replace(inst.options, fixed_point_scale=scale,
                                            walk_limit=None if limit is None else float(math.floor(float(limit) * scale)))
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("overflow while quantising costs") from exc
    q.validate()
    _check_precision(q)
    return q, unit
