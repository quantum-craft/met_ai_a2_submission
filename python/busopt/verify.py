"""Independent check of a solution to a network problem.

It shares no code with the solver's metric layer: it reads the raw arrays of the instance, follows the route
arc by arc through the turn table, and finds walking costs with its own plain Dijkstra.
A solution is accepted only if every rule holds and the recomputed cost matches the claimed one.
"""
from __future__ import annotations

import heapq
import math
from fractions import Fraction

import numpy as np

from .network import NetInstance, _is_int, _is_real


def _finite_cost(value) -> bool:
    """Cost fields are JSON numbers. In particular, booleans and numeric strings are invalid."""
    try:
        return _is_real(value) and math.isfinite(value) and value >= 0
    except OverflowError:  # a JSON integer larger than the floating-point range
        return False


def _walk_to(inst: NetInstance, target: int, reverse) -> list:
    """Cheapest walking cost from every node to `target` (plain Dijkstra on the reversed arcs)."""
    dist = [math.inf] * inst.n_walk_nodes
    dist[target] = 0
    heap = [(0, target)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for u, c in reverse[v]:
            nd = d + c
            if nd < dist[u]:
                dist[u] = nd
                heapq.heappush(heap, (nd, u))
    return dist


def verify_solution(inst: NetInstance, sol: dict, rel_tol: float = 1e-9) -> dict:
    """Returns {"ok", "errors", "warnings", "cost"}; `cost` is recomputed from the instance alone."""
    errors, warnings = [], []
    opt = inst.options
    if not isinstance(sol, dict):
        return {"ok": False, "errors": ["solution must be an object"], "warnings": [], "cost": None}
    sites = sol.get("sites")
    route = sol.get("route_arcs")
    assignment = sol.get("assignment")
    if not isinstance(sites, list) or not isinstance(route, list) or not isinstance(assignment, list):
        return {"ok": False, "errors": ["sites, route_arcs and assignment must be lists"], "warnings": [], "cost": None}

    # ---- stops
    if any(not _is_int(s) or not 0 <= s < inst.n_sites for s in sites):
        return {"ok": False, "errors": ["a stop refers to a site that does not exist"], "warnings": [], "cost": None}
    if len(set(sites)) != len(sites):
        errors.append("the same site is used twice")
    if inst.k_mode == "exact" and len(sites) != inst.K:
        errors.append(f"exactly {inst.K} stops are required, the solution has {len(sites)}")
    if inst.k_mode == "at_most" and len(sites) > inst.K:
        errors.append(f"at most {inst.K} stops are allowed, the solution has {len(sites)}")
    setup = float(sum(float(inst.site_cost[s]) for s in sites))

    # ---- route
    drive = math.nan
    if any(not _is_int(a) or not 0 <= a < inst.n_arcs for a in route) or not route:
        errors.append("the route is empty or contains an arc that does not exist")
    else:
        drive = 0.0
        if inst.arc_tail[route[0]] != inst.start_node:
            errors.append("the route does not start at the start node")
        for pos, a in enumerate(route):
            drive += float(inst.arc_cost[a])
            if pos + 1 < len(route):
                row = inst.turn_arc[inst.turn_ptr[a]:inst.turn_ptr[a + 1]]
                hit = np.flatnonzero(row == route[pos + 1])
                if len(hit) == 0:
                    errors.append(f"forbidden turn from arc {a} to arc {route[pos + 1]} (step {pos})")
                    break
                drive += float(inst.turn_cost[inst.turn_ptr[a] + hit[0]])
                if opt.end_is_absorbing and inst.arc_head[a] == inst.end_node:
                    errors.append(f"the route reaches the end at step {pos} and then drives on")
                    break
        if inst.arc_head[route[-1]] != inst.end_node:
            errors.append("the route does not finish at the end node")
        # Passing a stop is optional. Match each declared service to the earliest
        # remaining traversal, so a later visit can still serve a skipped stop.
        remaining = iter(route)
        for s in sites:
            if int(inst.site_arc[s]) not in remaining:
                errors.append(f"site {s} is not served in the declared order (arc {int(inst.site_arc[s])})")
                break

    # ---- walking
    walk = math.nan
    P = inst.n_passengers
    if len(assignment) != P or any(not _is_int(v) for v in assignment):
        errors.append("the assignment must give one integer per passenger")
    else:
        chosen = set(sites)
        targets = sorted(chosen) + ([-1] if opt.free_target else [])
        cost_to = {}
        limit = opt.walk_limit
        if opt.walk_metric == "network":
            reverse = [[] for _ in range(inst.n_walk_nodes)]
            costs = inst.walk_cost.tolist()
            if limit is not None:
                # Independent reverse shortest paths in integer edge units.
                # Add door access as a rational, without rounding at the kerb.
                ratios = [c.as_integer_ratio() for c in costs]
                unit = max((d for _, d in ratios), default=1)
                costs = [n * (unit // d) for n, d in ratios]
                access = [Fraction(a) for a in inst.pax_access_cost.tolist()]
                limit = Fraction(int(limit)) if _is_int(limit) else Fraction(*limit.as_integer_ratio())
            for t, h, c in zip(inst.walk_tail.tolist(), inst.walk_head.tolist(), costs):
                reverse[h].append((t, c))
            for t in targets:
                node = int(inst.walk_end_node if t == -1 else inst.site_walk_node[t])
                dist = _walk_to(inst, node, reverse)
                if limit is None:
                    cost_to[t] = [dist[int(n)] + float(a) for n, a in zip(inst.pax_walk_node, inst.pax_access_cost)]
                else:
                    cost_to[t] = [Fraction(dist[n], unit) + a if dist[n] != math.inf else math.inf
                                  for n, a in zip(inst.pax_walk_node, access)]
        else:
            for t in targets:
                xyz = inst.walk_node_xyz[inst.walk_end_node] if t == -1 else inst.site_xyz[t]
                cost_to[t] = (np.linalg.norm(inst.pax_xyz - xyz, axis=1) * opt.euclid_cost_per_metre).tolist()
        walk, not_nearest = 0.0, 0
        for i, t in enumerate(assignment):
            if t not in cost_to:
                errors.append(f"passenger {i} is sent to {t}, which is not an allowed boarding or walking option")
                continue
            c = cost_to[t][i]
            if not math.isfinite(c):
                errors.append(f"passenger {i} cannot walk to {t}")
                continue
            if limit is not None and c > limit:
                errors.append(f"passenger {i} walks more than the limit {opt.walk_limit:g}")
            c = float(c)
            if c > min(cost_to[u][i] for u in targets) * (1 + rel_tol) + 1e-12:
                not_nearest += 1
            walk += float(inst.pax_weight[i]) * c
        if not_nearest:
            errors.append(f"{not_nearest} passenger(s) are not sent to their cheapest option")

    trips = int(opt.trips_per_period)
    try:
        total = setup + trips * float(inst.beta_bus) * drive + trips * float(inst.gamma_walk) * walk
    except OverflowError:
        total = math.inf
    cost = {"setup": setup, "drive": drive, "walk": walk, "total": total}
    if not all(math.isfinite(v) for v in cost.values()):
        return {"ok": False, "errors": errors or ["nonfinite recomputed cost"], "warnings": warnings, "cost": None}
    fixed = opt.fixed_point_scale is not None
    if fixed and max(cost.values()) >= 2**53:
        errors.append("fixed-point cost exceeds the exact integer range")

    def check_claim(name, claim, expected):
        if not _finite_cost(claim):
            errors.append(f"claimed {name} must be a finite nonnegative number")
            return
        matches = claim == expected if fixed else math.isclose(claim, expected, rel_tol=rel_tol, abs_tol=1e-9)
        if not matches:
            errors.append(f"claimed {name} {claim!r} differs from the recomputed {expected!r}")

    claimed = sol.get("cost")
    if claimed is not None and not isinstance(claimed, dict):
        errors.append("cost must be an object")
    elif isinstance(claimed, dict):
        for key, value in cost.items():
            if key in claimed:
                check_claim(key, claimed[key], value)
    if "upper_bound" in sol:
        check_claim("upper_bound", sol["upper_bound"], total)
    from .lp_proof import KIND, SPLIT_KIND, replay
    proof = sol.get("proof")
    interval = None
    claimed_lp = isinstance(proof, dict) and proof.get("kind") in (KIND, SPLIT_KIND)
    if not errors and ("lp_certificate" in sol or "lp_split" in sol or claimed_lp):
        try:
            interval = replay(inst, sol)
            # The solver saves this verifier's own total as the incumbent.
            # The independently rounded interval remains authoritative for proof.
            if claimed_lp and sol.get("upper_bound") != total:
                errors.append("LP upper bound differs from the replayed route cost")
        except (ValueError, TypeError, OverflowError) as exc:
            errors.append(f"invalid LP certificate: {exc}")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "cost": cost,
            "certificate": interval}
