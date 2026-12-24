"""Metric layer on the network problem: everything a solver needs, in solver-friendly form.

Candidates are the legal stop sites (numbered 0..S-1 here; `sites[k]` is the index in the instance).
Driving is measured between arcs, and is not symmetric:

  d0[k]        cheapest drive from the start bay until site k has been served (its arc driven)
  drive_from(k)[l]   cheapest drive from "site k just served" until site l has been served
  dT[k]        cheapest drive from "site k just served" to the end bay
  direct       cheapest drive from start to end with no stop

All of them include turn costs. Because the bus may repeat streets, the cheapest route that serves a set of
sites in a given order is the sum of these legs, and the best order is found by Held-Karp.

Walking: C[i, k] is passenger i's cost to site k (door to kerb), c0[i] the cost of walking to the free target
(infinite when not allowed or beyond the walking limit).

Costs are returned in objective units: `drive_scale` = N * beta, `walk_scale` = N * gamma.
"""
from __future__ import annotations

import itertools
from collections import OrderedDict

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .network import NetInstance, legal_sites, turn_graph, useful_arcs, walk_graph
from .walk_limit import LimitedWalks


def scale_cost(cost, scale: float):
    """An unavailable option (inf) remains unavailable even when travel is free."""
    if scale != 0:
        return cost * scale
    if np.ndim(cost) == 0:
        return 0.0 if np.isfinite(cost) else np.inf
    return np.where(np.isfinite(cost), 0.0, np.inf)


class Model:
    def __init__(self, inst: NetInstance, cache_size: int = 4000):
        self.inst = inst
        opt = inst.options
        self.K = int(inst.K)
        self.exact_k = inst.k_mode == "exact"
        self.drive_scale = opt.trips_per_period * float(inst.beta_bus)
        self.walk_scale = opt.trips_per_period * float(inst.gamma_walk)

        self.graph = turn_graph(inst)                       # vertex n_arcs is the start
        self.graph_t = self.graph.T.tocsr()
        self.n_arcs = inst.n_arcs
        useful = useful_arcs(inst, self.graph)
        self.sites = np.flatnonzero(legal_sites(inst, useful))
        self.S = len(self.sites)
        self.site_arc = inst.site_arc[self.sites].astype(np.int64)
        self.setup = inst.site_cost[self.sites].copy()

        from_start = dijkstra(self.graph, directed=True, indices=self.n_arcs)
        self.last_arcs = np.flatnonzero(inst.arc_head == inst.end_node)
        to_end = dijkstra(self.graph_t, directed=True, indices=self.last_arcs, min_only=True)
        self.d0 = from_start[self.site_arc]
        self.dT = to_end[self.site_arc]
        self.direct = float(from_start[self.last_arcs].min())
        self._from, self._to = OrderedDict(), OrderedDict()
        self._cache_size = cache_size
        self.dijkstra_runs = 2

        # walking
        P = inst.n_passengers
        self.w = inst.pax_weight.copy()
        if opt.walk_metric == "network" and opt.walk_limit is not None:
            C, c0 = LimitedWalks(inst).matrix(inst, self.sites)
        elif opt.walk_metric == "network":
            origin, inverse = np.unique(inst.pax_walk_node, return_inverse=True)
            d = dijkstra(walk_graph(inst), directed=True, indices=origin) if P else np.zeros((0, inst.n_walk_nodes))
            d = d.reshape(len(origin), inst.n_walk_nodes)[np.ravel(inverse)]
            C = d[:, inst.site_walk_node[self.sites]] + inst.pax_access_cost[:, None]
            c0 = d[:, inst.walk_end_node] + inst.pax_access_cost
        else:
            C = np.linalg.norm(inst.pax_xyz[:, None, :] - inst.site_xyz[self.sites][None, :, :], axis=2)
            C = C * opt.euclid_cost_per_metre
            c0 = np.linalg.norm(inst.pax_xyz - inst.walk_node_xyz[inst.walk_end_node], axis=1) * opt.euclid_cost_per_metre
        if not opt.free_target:
            c0 = np.full(P, np.inf)
        if opt.walk_metric == "euclidean" and opt.walk_limit is not None:
            C = np.where(C > opt.walk_limit, np.inf, C)
            c0 = np.where(c0 > opt.walk_limit, np.inf, c0)
        self.C, self.c0 = np.ascontiguousarray(C), c0
        self._wpos = self.w > 0

    # ------------------------------------------------------------------ driving
    def _field(self, cache, graph, k):
        hit = cache.get(k)
        if hit is not None:
            cache.move_to_end(k)
            return hit
        out = dijkstra(graph, directed=True, indices=int(self.site_arc[k]))[self.site_arc]
        self.dijkstra_runs += 1
        cache[k] = out
        if len(cache) > self._cache_size:
            cache.popitem(last=False)
        return out

    def drive_from(self, k: int) -> np.ndarray:
        """(S,): drive from site k (just served) until each site has been served."""
        return self._field(self._from, self.graph, k)

    def drive_to(self, k: int) -> np.ndarray:
        """(S,): drive from each site (just served) until site k has been served."""
        return self._field(self._to, self.graph_t, k)

    def leg_matrix(self, stops) -> np.ndarray:
        """(k+1, k+1) legs for Held-Karp. Row/column k is the start (as a row) and the end (as a column)."""
        k = len(stops)
        m = np.full((k + 1, k + 1), np.inf)
        for a, s in enumerate(stops):
            m[a, :k] = self.drive_from(s)[list(stops)]
            m[a, a] = np.inf
            m[a, k] = self.dT[s]
            m[k, a] = self.d0[s]
        m[k, k] = self.direct
        return m

    def best_order(self, stops):
        """Cheapest order to serve `stops`: returns (drive cost, stops in that order)."""
        k = len(stops)
        if k == 0:
            return self.direct, []
        if k == 1:
            return self.order_cost(list(stops)), list(stops)
        m = self.leg_matrix(stops)
        if k <= 3:
            best = (np.inf, None)
            for perm in itertools.permutations(range(k)):
                cost = m[k, perm[0]] + sum(m[perm[i], perm[i + 1]] for i in range(k - 1)) + m[perm[-1], k]
                if cost < best[0]:
                    best = (cost, perm)
            return float(best[0]), ([stops[i] for i in best[1]] if best[1] is not None else list(stops))
        # Held-Karp on plain Python lists (much faster than indexing NumPy arrays one number at a time)
        legs, size, inf = m.tolist(), 1 << k, float("inf")
        dp = [[inf] * k for _ in range(size)]             # dp[mask][j]: served mask, the last one was j
        parent = [[-1] * k for _ in range(size)]
        for j in range(k):
            dp[1 << j][j] = legs[k][j]
        for mask in range(1, size):
            row = dp[mask]
            for j in range(k):
                base = row[j]
                if base == inf:
                    continue
                leg = legs[j]
                for nxt in range(k):
                    bit = 1 << nxt
                    if mask & bit:
                        continue
                    cost = base + leg[nxt]
                    target = dp[mask | bit]
                    if cost < target[nxt]:
                        target[nxt] = cost
                        parent[mask | bit][nxt] = j
        full, last, cost = size - 1, -1, inf
        for j in range(k):
            value = dp[full][j] + legs[j][k]
            if value < cost:
                cost, last = value, j
        if last < 0:
            return np.inf, list(stops)
        order, mask, j = [], full, last
        while j >= 0:
            order.append(stops[j])
            mask, j = mask ^ (1 << j), parent[mask][j]
        return float(cost), order[::-1]

    def order_cost(self, order) -> float:
        """Drive cost of serving `order` exactly in this order."""
        if not order:
            return self.direct
        cost = self.d0[order[0]] + self.dT[order[-1]]
        for a, b in zip(order[:-1], order[1:]):
            cost += self.drive_from(a)[b]
        return float(cost)

    # ------------------------------------------------------------------ walking and totals
    def walk_per_passenger(self, stops) -> np.ndarray:
        if len(stops) == 0:
            return self.c0.copy()
        return np.minimum(self.c0, self.C[:, list(stops)].min(axis=1))

    def weighted_walk(self, per):
        """Weighted cost of one plan or a batch (one column per plan).

        Every passenger must reach an option. A zero weight changes the price
        of a reachable option only. Keep the common all-positive case fast.
        """
        if self._wpos.all():
            return self.w @ per
        cost = self.w[self._wpos] @ per[self._wpos]
        covered = np.isfinite(per[~self._wpos]).all(axis=0)
        return np.where(covered, cost, np.inf)

    def total_cost(self, setup, drive, walk):
        return setup + scale_cost(drive, self.drive_scale) + scale_cost(walk, self.walk_scale)

    def parts(self, order) -> dict:
        """Cost of a solution given as an ordered list of sites (model numbering)."""
        setup = float(self.setup[list(order)].sum())
        drive = self.order_cost(list(order))
        per = self.walk_per_passenger(order)
        walk = float(self.weighted_walk(per))
        total = self.total_cost(setup, drive, walk)
        return {"setup": setup, "drive": drive, "walk": walk, "total": float(total)}

    def evaluate(self, stops):
        """Best order and cost of a set of sites: returns (total, order, parts)."""
        _drive, order = self.best_order(list(stops))
        parts = self.parts(order)
        return parts["total"], order, parts

    def feasible_size(self, k: int) -> bool:
        return k == self.K if self.exact_k else k <= self.K

    # ------------------------------------------------------------------ the route as a list of arcs
    def route_arcs(self, order) -> list:
        """Arcs driven, from the first arc out of the start bay to the arc into the end bay."""
        n = self.n_arcs
        waypoints = [n] + [int(self.site_arc[s]) for s in order]
        route = []
        for src, dst in zip(waypoints[:-1], waypoints[1:]):
            route += self._path(src, dst)
        tail = waypoints[-1]
        if tail == n or self.inst.arc_head[tail] != self.inst.end_node:
            dist, pred = dijkstra(self.graph, directed=True, indices=tail, return_predecessors=True)
            target = int(self.last_arcs[np.argmin(dist[self.last_arcs])])
            route += self._trace(pred, tail, target)
        return route

    def _path(self, src, dst):
        _dist, pred = dijkstra(self.graph, directed=True, indices=src, return_predecessors=True)
        return self._trace(pred, src, dst)

    @staticmethod
    def _trace(pred, src, dst):
        out, v = [], dst
        while v != src:
            if v < 0:
                raise ValueError("no drive between two waypoints")
            out.append(int(v))
            v = int(pred[v])
        return out[::-1]
