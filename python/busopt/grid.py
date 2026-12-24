"""The bus network on the grid: which moves are allowed, what they cost, what is reachable.

Rules:
  * 8 neighbours; a straight step has length cell_size, a diagonal step sqrt(2) * cell_size.
  * Edge cost = length * mean of the terrain multipliers of the two cells (raw: not yet multiplied by beta).
  * A diagonal step may not cut a corner: both orthogonal neighbours must be drivable.
  * One-way streets: bit k of `drive_exit_mask` allows leaving a cell in direction k.
  * B is absorbing (default): the route ends the first time the bus reaches B, so no path continues out of B.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .instance import DIRS, Instance

SQRT2 = float(np.sqrt(2.0))


def _shifted(a: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    """out[r, c] = a[r + dr, c + dc], `fill` outside the grid."""
    out = np.full_like(a, fill)
    rows, cols = a.shape
    r0, r1 = max(0, -dr), min(rows, rows - dr)
    c0, c1 = max(0, -dc), min(cols, cols - dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = a[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def move_allowed(inst: Instance) -> np.ndarray:
    """bool array (8, rows, cols): may the bus step from cell (r, c) in direction k?"""
    drivable = inst.drivable()
    out = np.zeros((8, inst.rows, inst.cols), dtype=bool)
    for k, (dr, dc) in enumerate(DIRS):
        ok = drivable & _shifted(drivable, dr, dc, False)
        if dr != 0 and dc != 0:  # no corner cutting
            ok &= _shifted(drivable, dr, 0, False) & _shifted(drivable, 0, dc, False)
        if inst.drive_exit_mask is not None:
            ok &= (inst.drive_exit_mask >> k) & 1 == 1
        out[k] = ok
    return out


def edge_cost(inst: Instance) -> np.ndarray:
    """float64 array (8, rows, cols): raw cost of the step from (r, c) in direction k; +inf if not allowed."""
    allowed = move_allowed(inst)
    cost = np.full((8, inst.rows, inst.cols), np.inf)
    finite = np.where(np.isfinite(inst.drive_cost), inst.drive_cost, 0.0)
    for k, (dr, dc) in enumerate(DIRS):
        length = inst.cell_size * (SQRT2 if dr != 0 and dc != 0 else 1.0)
        c = length * 0.5 * (finite + _shifted(finite, dr, dc, 0.0))
        cost[k] = np.where(allowed[k], c, np.inf)
    return cost


def reach_forward(inst: Instance, source, allowed=None) -> np.ndarray:
    """Cells the bus can reach from `source`. With an absorbing B the search does not continue out of B."""
    allowed = move_allowed(inst) if allowed is None else allowed
    seen = np.zeros(inst.shape, dtype=bool)
    stop_at = tuple(inst.B) if inst.options.end_is_absorbing else None
    source = tuple(source)
    seen[source] = True
    queue = deque([source])
    while queue:
        r, c = queue.popleft()
        if (r, c) == stop_at:
            continue
        for k, (dr, dc) in enumerate(DIRS):
            if allowed[k, r, c] and not seen[r + dr, c + dc]:
                seen[r + dr, c + dc] = True
                queue.append((r + dr, c + dc))
    return seen


def reach_backward(inst: Instance, target, allowed=None) -> np.ndarray:
    """Cells from which the bus can reach `target`."""
    allowed = move_allowed(inst) if allowed is None else allowed
    seen = np.zeros(inst.shape, dtype=bool)
    stop_at = tuple(inst.B) if inst.options.end_is_absorbing else None
    target = tuple(target)
    seen[target] = True
    queue = deque([target])
    while queue:
        r, c = queue.popleft()
        for k, (dr, dc) in enumerate(DIRS):
            pr, pc = r - dr, c - dc  # predecessor that would step in direction k
            if not (0 <= pr < inst.rows and 0 <= pc < inst.cols) or seen[pr, pc] or not allowed[k, pr, pc]:
                continue
            if (pr, pc) == stop_at:  # a path may end at B but never leaves it
                continue
            seen[pr, pc] = True
            queue.append((pr, pc))
    return seen


def legal_stop_cells(inst: Instance) -> np.ndarray:
    """bool (rows, cols): a stop may be built here and the bus can come from A and go on to B."""
    allowed = move_allowed(inst)
    legal = inst.stoppable() & reach_forward(inst, inst.A, allowed) & reach_backward(inst, inst.B, allowed)
    if not inst.options.stops_on_endpoints:
        legal[tuple(inst.A)] = False
        legal[tuple(inst.B)] = False
    return legal
