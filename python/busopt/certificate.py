"""Conservative bounds on the original directed network, independent of search and LP.

Every witness price is arbitrary. Only the sign of the site tolls, dimensions and
validity of passenger grouping matter. We recompute a new bound for these prices
on the raw arcs. No solver status, cost, graph contraction or LP feasibility flag
is used. All decisions, including the tolerance comparison, use Python integers.
"""
from __future__ import annotations

from fractions import Fraction
from heapq import heappop, heappush
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .network import NetInstance


SCALE = 1 << 48


def supported(inst: NetInstance) -> bool:
    """Scope of the certificate format. The LP generator may be more restrictive."""
    opt = inst.options
    return bool(inst.k_mode in ("exact", "at_most") and opt.end_is_absorbing
                and opt.walk_metric == "network")


def _ratio(value):
    if isinstance(value, (int, np.integer)):
        return int(value), 1
    return value.as_integer_ratio()


def _down(value):
    n, d = _ratio(value)
    return (n * SCALE) // d


def _up(value):
    n, d = _ratio(value)
    return -((-n * SCALE) // d)


def _display(n, d, *, upwards):
    """Even the convenience float bounds round outwards. The integer pair is authoritative."""
    try:
        result = n / d
    except OverflowError as exc:
        raise ValueError("certificate value is too large to report") from exc
    numerator, denominator = result.as_integer_ratio()
    error = numerator * d - n * denominator
    if upwards and error < 0:
        result = math.nextafter(result, math.inf)
    if not upwards and error > 0:
        result = math.nextafter(result, -math.inf)
    if not math.isfinite(result):
        raise ValueError("certificate value is too large to report")
    return result


def _read_prices(inst, witness):
    def array(name, shape, kinds):
        try:
            data = witness[name]
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"missing certificate field {name}") from exc
        if (not isinstance(data, np.ndarray) or data.dtype.kind not in kinds
                or (shape is not None and data.shape != shape) or not np.isfinite(data).all()):
            raise ValueError(f"invalid certificate field {name}")
        return data

    n = inst.n_arcs + 2
    phi = array("phi", (n,), "fiu")
    lam = array("lam", (inst.n_sites,), "fiu")
    if (lam < 0).any():
        raise ValueError("negative site toll in certificate")
    pf = array("pf", None, "fiu")
    if pf.ndim != 2 or pf.shape[0] > inst.n_passengers or not 1 <= pf.shape[1] <= n:
        raise ValueError("invalid price matrix dimensions")
    pr = array("pr", pf.shape, "fiu")
    gid = array("gid", (inst.n_passengers,), "iu").tolist()
    label = array("label", (n,), "iu").tolist()
    if set(gid) != set(range(len(pf))) or min(label) < 0 or max(label) >= pf.shape[1]:
        raise ValueError("invalid certificate group or state index")
    people = [[] for _ in range(len(pf))]
    for i, group in enumerate(gid):
        people[group].append(i)
    for group in people:
        if any(inst.pax_walk_node[i] != inst.pax_walk_node[group[0]]
               or inst.pax_access_cost[i] != inst.pax_access_cost[group[0]] for i in group):
            raise ValueError("passenger group mixes walking origins or access costs")
    return (list(map(_down, phi.tolist())), list(map(_down, lam.tolist())),
            [list(map(_down, row)) for row in pf.tolist()],
            [list(map(_down, row)) for row in pr.tolist()], people, label)


def _reachable(adj, root):
    seen, queue = {root}, [root]
    for u in queue:
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return seen


def _bus(inst, source, sink):
    """Rebuild all legal turns. The destination state of a transition pays the arc cost."""
    adj = [{} for _ in range(sink + 1)]
    rev = [[] for _ in adj]
    ptr = inst.turn_ptr.tolist()
    turns, costs = inst.turn_arc.tolist(), inst.turn_cost.tolist()
    for j, (tail, head) in enumerate(zip(inst.arc_tail.tolist(), inst.arc_head.tolist())):
        if tail == inst.start_node:
            adj[source][j] = 0
        if head == inst.end_node:
            adj[j][sink] = 0
        else:
            for k in range(ptr[j], ptr[j + 1]):
                adj[j][turns[k]] = costs[k]
    for u, row in enumerate(adj):
        for v in row:
            rev[v].append(u)
    return adj, _reachable(adj, source) & _reachable(rev, sink)


def _route(inst, sol, adj, source, sink, site, drive):
    def indices(name):
        values = sol.get(name) if isinstance(sol, dict) else None
        if not isinstance(values, list) or any(type(x) is not int for x in values):
            raise ValueError(f"{name} must be a list of integer IDs")
        return values

    stops, route, assignment = indices("sites"), indices("route_arcs"), indices("assignment")
    chosen = set(stops)
    if (len(stops) > inst.K or (inst.k_mode == "exact" and len(stops) != inst.K)
            or len(chosen) != len(stops) or any(not 0 <= j < len(site) for j in stops)):
        raise ValueError("invalid stop selection")
    if not route or any(not 0 <= v < source for v in route):
        raise ValueError("invalid route arcs")
    if len(assignment) != inst.n_passengers or any(
            j not in chosen and not (j == -1 and inst.options.free_target) for j in assignment):
        raise ValueError("invalid passenger assignment")
    visited = iter(route)
    if not all(site[j] in visited for j in stops):
        raise ValueError("route fails to serve the stops in order")
    ticks = sum(_up(inst.arc_cost[v]) for v in route)
    prev = source
    for v in [*route, sink]:
        if v not in adj[prev]:
            raise ValueError("route violates a turn or an endpoint")
        ticks += _up(adj[prev][v])
        prev = v
    upper = sum(_up(inst.site_cost[j]) for j in stops) + math.ceil(drive * ticks)
    return upper, assignment


def _distances(adj, home):
    distance = [None] * len(adj)
    distance[home] = 0
    queue = [(0, home)]
    while queue:
        cost, u = heappop(queue)
        if cost != distance[u]:
            continue
        for v, edge in adj[u]:
            trial = cost + edge
            if distance[v] is None or trial < distance[v]:
                distance[v] = trial
                heappush(queue, (trial, v))
    return distance


def _walking(inst, assignment, pf, pr, people, label, site, allowed, toll):
    adj = [[] for _ in range(inst.n_walk_nodes)]
    # Binary floats are dyadic. A common denominator makes the walk-limit
    # comparison exact, even for paths within one certificate tick of the limit.
    limit = inst.options.walk_limit
    costs = inst.walk_cost.tolist()
    unit = SCALE
    if limit is not None:
        unit = max(SCALE, max((_ratio(c)[1] for c in costs), default=1))
    divisor = unit // SCALE
    extra = 0
    for u, v, cost in zip(inst.walk_tail.tolist(), inst.walk_head.tolist(), costs):
        n, d = _ratio(cost)
        ticks, remainder = divmod(n * unit, d)
        if remainder:
            # Preserve v1 intervals on unlimited walks. One tick per vertex
            # covers the rounding error on a simple shortest path.
            extra = len(adj)
        adj[u].append((v, ticks))
    walk = int(inst.options.trips_per_period) * Fraction(*_ratio(inst.gamma_walk))
    weights = [walk * Fraction(*_ratio(w)) for w in inst.pax_weight.tolist()]
    target = inst.site_walk_node.tolist()
    q = [_down(fee) + t for fee, t in zip(inst.site_cost.tolist(), toll)]
    lower = upper = 0
    for ids, forward, reverse in zip(people, pf, pr):
        home = int(inst.pax_walk_node[ids[0]])
        access = inst.pax_access_cost[ids[0]]
        dist = _distances(adj, home)
        if limit is not None:
            cutoff = math.floor((Fraction(*_ratio(limit)) - Fraction(*_ratio(access))) * unit)
            dist = [d if d is not None and d <= cutoff else None for d in dist]
        for i in ids:
            j = assignment[i]
            node = inst.walk_end_node if j == -1 else target[j]
            if dist[node] is None:
                raise ValueError(f"passenger {i} cannot reach the assigned destination")
            upper += math.ceil(weights[i] * (-(-dist[node] // divisor) + extra + _up(access)))

        # Identical origins have a common cheapest option. Aggregate only for
        # the lower bound, keeping each individual assignment in the upper bound.
        weight = sum(weights[i] for i in ids)
        numerator, denominator = weight.numerator, weight.denominator
        base = _down(access)
        h = forward[label[-2]] + reverse[label[-1]]
        direct = dist[inst.walk_end_node]
        if inst.options.free_target and direct is not None:
            h = min(h, numerator * (base + direct // divisor) // denominator)
        lower += h
        for j in allowed:
            distance = dist[target[j]]
            if distance is not None:
                node = label[site[j]]
                fee = numerator * (base + distance // divisor) // denominator
                q[j] -= max(0, forward[node] + reverse[node] - fee)
    # With optional stops, a positive reduced cost need never be paid.
    lower += sum(sorted(q[j] for j in allowed if inst.k_mode == "exact" or q[j] < 0)[:int(inst.K)])
    return lower, upper


def _correction(inst, drive, adj, legal, site, phi, toll, label, pf, pr):
    """Account for *all* negative residuals, even on arcs outside the submitted route."""
    arc_toll = dict(zip(site, toll))
    costs = list(map(_down, inst.arc_cost.tolist())) + [0, 0]
    numerator, denominator = drive.numerator, drive.denominator
    penalty, drops = 0, {}
    for u in legal:
        for v, turn in adj[u].items():
            if v not in legal:
                continue
            a, b = label[u], label[v]
            if (a, b) not in drops:
                drops[a, b] = sum(max(0, f[a] - f[b]) + max(0, r[b] - r[a]) for f, r in zip(pf, pr))
            d = numerator * (costs[v] + _down(turn)) // denominator
            slack = d - arc_toll.get(v, 0) - drops[a, b] - phi[u] + phi[v]
            penalty += min(0, slack)
    # Fix an optimal order and replace each leg by a simple shortest path
    # between the same service states. One optimum uses each edge at most K+1 times.
    return (int(inst.K) + 1) * penalty


def check_certificate(inst: NetInstance, sol: dict, witness: dict[str, np.ndarray]) -> dict:
    """Verify the route and derive a fresh objective interval from raw inputs.

    Invalid input, witness structure or assignment raises ValueError. Arbitrary
    finite price changes can produce a valid but weak bound. Use within_1e_9
    to distinguish such bounds from a certificate of optimality to tolerance.
    """
    inst.validate()
    if not supported(inst):
        raise ValueError("certificate requires absorbing B and network walking")
    phi, toll, pf, pr, people, label = _read_prices(inst, witness)
    source, sink = inst.n_arcs, inst.n_arcs + 1
    site = inst.site_arc.tolist()
    drive = int(inst.options.trips_per_period) * Fraction(*_ratio(inst.beta_bus))
    adj, legal = _bus(inst, source, sink)
    allowed = [j for j, v in enumerate(site) if v in legal]
    vehicle, assignment = _route(inst, sol, adj, source, sink, site, drive)
    net, walking = _walking(inst, assignment, pf, pr, people, label, site, allowed, toll)
    correction = _correction(inst, drive, adj, legal, site, phi, toll, label, pf, pr)
    lower = max(0, net + phi[source] - phi[sink] + correction)
    upper = vehicle + walking
    return interval_from_ticks(lower, upper)


def interval_from_ticks(lower: int, upper: int) -> dict:
    """Bounds must already be rounded outwards in SCALE units."""
    if lower > upper:
        raise ValueError("certificate lower bound exceeds the verified upper bound")
    delta = upper - lower
    return {
        "lower_int": lower, "upper_int": upper, "scale": SCALE,
        "lower": _display(lower, SCALE, upwards=False), "upper": _display(upper, SCALE, upwards=True),
        "width": _display(delta, SCALE, upwards=True), "within_1e_9": delta * 10**9 <= max(SCALE, upper),
        "gap_percent": _display(100 * delta, upper, upwards=True) if upper else 0.0,
    }
