"""Checks run before any solving: is the input well formed, and is the problem provably infeasible?

Three outcomes, never mixed:
  OK             the input is valid and no proof of infeasibility was found
  INVALID_INPUT  the input violates the format (the field is named)
  INFEASIBLE     the input is valid, but no solution can exist (the reason is given)

The infeasibility tests are necessary conditions that need no cost computation. Passing them does not
prove that a solution exists (with one-way streets a legal order of K stops may still not exist);
that is decided by the solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import legal_stop_cells, move_allowed, reach_forward
from .instance import STATUS_INFEASIBLE, STATUS_INVALID_INPUT, STATUS_OK, Instance, InvalidInput
from .io import load_instance


@dataclass
class CheckResult:
    status: str
    reasons: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


def check_feasibility(inst: Instance) -> CheckResult:
    """`inst` must already be valid."""
    reasons = []
    allowed = move_allowed(inst)
    from_a = reach_forward(inst, inst.A, allowed)
    if not from_a[tuple(inst.B)]:
        reasons.append("the bus cannot drive from A to B")
        return CheckResult(STATUS_INFEASIBLE, reasons, {"legal_stop_cells": 0})

    legal = legal_stop_cells(inst)
    n_legal = int(legal.sum())
    info = {"legal_stop_cells": n_legal, "passengers": inst.n_passengers}
    p = inst.passengers
    if inst.k_mode == "exact":
        need = inst.K
    else:  # at most K: zero stops is enough when nobody needs one
        need = 0 if (inst.options.walk_to_B_allowed or p.shape[0] == 0) else 1
    if n_legal < need:
        reasons.append(f"{need} stop(s) are required but only {n_legal} cell(s) can hold a stop "
                       f"(buildable, reachable from A, with a way on to B)")

    limit = inst.options.walk_limit
    if inst.options.walk_metric == "euclidean" and p.shape[0]:
        if limit is not None or n_legal == 0:
            nearest = np.full(p.shape[0], np.inf)
            cells = np.argwhere(legal).astype(np.float64)
            for start in range(0, len(cells), 4096):  # chunked: P x cells can be large
                chunk = cells[start:start + 4096]
                d = np.hypot(p[:, 0:1] - chunk[None, :, 0], p[:, 1:2] - chunk[None, :, 1]) * inst.cell_size
                nearest = np.minimum(nearest, d.min(axis=1))
            if inst.options.walk_to_B_allowed:
                to_b = np.hypot(p[:, 0] - inst.B[0], p[:, 1] - inst.B[1]) * inst.cell_size
                nearest = np.minimum(nearest, to_b)
            bound = np.inf if limit is None else float(limit)
            stranded = np.flatnonzero(~(nearest <= bound))
            if len(stranded):
                shown = ", ".join(str(int(i)) for i in stranded[:10])
                reasons.append(f"{len(stranded)} passenger(s) cannot reach any possible stop"
                               f"{'' if limit is None else f' within the walking limit {limit:g}'}"
                               f" (first indices: {shown})")
                info["stranded_passengers"] = int(len(stranded))
    return CheckResult(STATUS_INFEASIBLE if reasons else STATUS_OK, reasons, info)


def check_instance(inst: Instance) -> CheckResult:
    try:
        inst.validate()
    except InvalidInput as exc:
        return CheckResult(STATUS_INVALID_INPUT, [str(exc)], {"field": exc.field})
    return check_feasibility(inst)


def check_instance_dir(folder: str) -> CheckResult:
    try:
        inst = load_instance(folder)
    except InvalidInput as exc:
        return CheckResult(STATUS_INVALID_INPUT, [str(exc)], {"field": exc.field})
    return check_feasibility(inst)
