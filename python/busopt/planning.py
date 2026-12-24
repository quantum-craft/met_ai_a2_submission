"""The city's daily planning policy on top of the general directed network model."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .abstraction import AbstractParams, abstract
from .network import NetInstance, NetOptions, check_net_feasibility, turn_graph
from .verify import verify_solution
from .world import WorldParams, generate_world


def fees(inst, fixed, slope_factor):
    """One daily base fee plus a nonnegative surcharge for the absolute road grade."""
    ids = inst.site_arc
    delta = inst.bus_node_xyz[inst.arc_head[ids]] - inst.bus_node_xyz[inst.arc_tail[ids]]
    run = np.linalg.norm(delta[:, :2], axis=1)
    if np.any(run <= 0):
        raise ValueError("a candidate must lie on a road with positive horizontal length")
    return np.round(fixed * (1 + slope_factor * np.abs(delta[:, 2]) / run), 2)


def build_city(seed=201, *, size=5000.0, passengers=100, k=8, beta=2.4,
               gamma=1.0, fixed=600.0, slope_factor=5.0):
    """Freeze one demand sample. Place A and B near opposite ends of its principal axis."""
    if passengers < 2:
        raise ValueError("automatic endpoint selection needs at least two passengers")
    world = generate_world(WorldParams(seed=seed, size_m=size))
    params = AbstractParams(seed=1, n_passengers=passengers, n_origins=min(35, passengers),
                            K=k, k_mode="at_most", beta_bus=beta, gamma_walk=gamma, setup_base=fixed,
                            drive_metric="length", stops_on_endpoints=False,
                            options=NetOptions(board_at_A=True, walk_to_B_allowed=False))
    sample, _ = abstract(world, params)
    xy = sample.pax_xyz[:, :2]
    axis = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)[2][0]
    # Resolve the sign ambiguity of the singular vector before breaking ties.
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    projections = xy @ axis
    a, b = xy[projections.argmin()], xy[projections.argmax()]
    if np.array_equal(a, b):
        raise ValueError("all homes coincide; automatic endpoint selection failed")
    def count(pt):
        return np.count_nonzero(np.linalg.norm(xy - pt, axis=1) < 400)
    if count(a) > count(b):
        a, b = b, a
    inst, report = abstract(world, replace(params, start_xy=tuple(a), end_xy=tuple(b)))
    if not np.array_equal(inst.pax_xyz, sample.pax_xyz):
        raise RuntimeError("endpoint selection changed the passenger sample")
    policy = dict(fixed=fixed, slope_factor=slope_factor, closed_arcs=[],
                  boarding_node=inst.walk_end_node, closed_km=report["kept"]["closed_to_bus_km"])
    inst = replace(inst, source=dict(inst.source, planning=policy),
                   site_cost=fees(inst, fixed, slope_factor), pax_weight=np.ones(inst.n_passengers))
    return validate_city(inst)


def subset(inst, indices, **changes):
    """Use a subset of the candidates. The caller retains the local-to-original index map."""
    idx = np.asarray(indices, dtype=np.intp)
    arrays = {f: getattr(inst, f)[idx] for f in ("site_arc", "site_cost", "site_walk_node", "site_xyz")}
    return replace(inst, **arrays, **changes).validate()


def close_road(inst, arc):
    """Close a physical road segment in both directions. Preserve bus arc IDs and pedestrian paths."""
    if not 0 <= arc < inst.n_arcs:
        raise ValueError("invalid arc ID")
    u, v = inst.arc_tail[arc], inst.arc_head[arc]
    if inst.start_node in (u, v) or inst.end_node in (u, v):
        raise ValueError("cannot close a terminal bay")
    blocked = ((inst.arc_tail == u) & (inst.arc_head == v)) | ((inst.arc_tail == v) & (inst.arc_head == u))
    owner = np.repeat(np.arange(inst.n_arcs), np.diff(inst.turn_ptr))
    keep = ~(blocked[owner] | blocked[inst.turn_arc])
    counts = np.bincount(owner[keep], minlength=inst.n_arcs)
    policy = inst.source["planning"].copy()
    policy["closed_arcs"] = sorted(set(policy["closed_arcs"]) | set(np.flatnonzero(blocked).tolist()))
    return validate_city(subset(
        inst, np.flatnonzero(~blocked[inst.site_arc]),
        turn_ptr=np.r_[0, counts.cumsum()].astype(np.int64),
        turn_arc=inst.turn_arc[keep], turn_cost=inst.turn_cost[keep], source=dict(inst.source, planning=policy)))


def direct_route(inst):
    """Unconstrained by stop choices, but subject to all road closures and turning rules."""
    d, pred = dijkstra(turn_graph(inst), indices=inst.n_arcs, return_predecessors=True)
    last = np.flatnonzero(inst.arc_head == inst.end_node)
    if not len(last) or not np.isfinite(d[last].min()):
        raise ValueError("no legal A to B route")
    arc = int(last[d[last].argmin()])
    path = []
    while arc != inst.n_arcs:
        path.append(arc)
        arc = int(pred[arc])
    return path[::-1]


def validate_city(inst: NetInstance):
    """Reject legacy defaults, inconsistent pricing, and closures that still allow traffic."""
    inst.validate()
    o = inst.options
    if inst.k_mode != "at_most" or not o.board_at_A or o.walk_to_B_allowed or not o.end_is_absorbing:
        raise ValueError("require at most K stops, boarding at A and alighting only at B")
    if o.walk_metric != "network" or o.trips_per_period != 1 or o.walk_limit is not None:
        raise ValueError("expected daily demand and network walking without a distance limit")
    if np.any(inst.turn_cost) or not np.array_equal(inst.arc_cost, inst.arc_length_m):
        raise ValueError("driving must be charged by length only")
    p = inst.source.get("planning")
    if not p or inst.walk_end_node != p["boarding_node"]:
        raise ValueError("missing or inconsistent boarding policy")
    if not all(np.isfinite(x) and x >= 0 for x in (p["fixed"], p["slope_factor"])):
        raise ValueError("station cost parameters must be nonnegative and finite")
    if not np.array_equal(fees(inst, p["fixed"], p["slope_factor"]), inst.site_cost):
        raise ValueError("inconsistent construction and terrain costs")
    closed = p["closed_arcs"]
    if any(type(i) is not int or not 0 <= i < inst.n_arcs for i in closed):
        raise ValueError("invalid closure")
    if closed and (np.isin(inst.site_arc, closed).any() or np.isin(inst.turn_arc, closed).any()
                   or np.diff(inst.turn_ptr)[closed].any() or (inst.arc_tail[closed] == inst.start_node).any()):
        raise ValueError("closed arcs must be isolated and cannot host stops")
    check = check_net_feasibility(inst)
    if not check.ok:
        raise ValueError(" / ".join(check.reasons))
    return inst


def check_plan(inst, sol):
    """A feasible plan needs a full cost statement, not just a list of chosen sites."""
    validate_city(inst)
    if (not isinstance(sol, dict) or not isinstance(sol.get("cost"), dict)
            or not {"drive", "setup", "walk", "total"} <= sol["cost"].keys() or "upper_bound" not in sol):
        raise ValueError("incomplete solution costs")
    result = verify_solution(inst, sol)
    if not result["ok"]:
        raise ValueError(" / ".join(result["errors"]))
    if set(sol["route_arcs"]).intersection(inst.source["planning"]["closed_arcs"]):
        raise ValueError("route uses a closed road")
    return result["cost"]
