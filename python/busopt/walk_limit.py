"""Exact reachability for a hard limit on directed network walks."""
import heapq
import math

import numpy as np


class LimitedWalks:
    """Compare before rounding. All stored costs are dyadics, so the largest
    denominator is a common multiple. Python integers also cover subnormals.
    """

    def __init__(self, inst, *, reverse=False):
        limit = inst.options.walk_limit
        num, den = (int(limit), 1) if isinstance(limit, (int, np.integer)) else limit.as_integer_ratio()
        edges = inst.walk_cost.tolist()
        access = inst.pax_access_cost.tolist()
        self.unit = max(den, max((x.as_integer_ratio()[1] for x in edges), default=1),
                        max((x.as_integer_ratio()[1] for x in access), default=1))

        def ticks(x):
            n, d = x.as_integer_ratio()
            return n * (self.unit // d)

        self.limit = num * (self.unit // den)
        self.access = [ticks(x) for x in access]
        self.adj = [[] for _ in range(inst.n_walk_nodes)]
        tail, head = inst.walk_tail, inst.walk_head
        if reverse:
            tail, head = head, tail
        for u, v, w in zip(tail.tolist(), head.tolist(), edges):
            self.adj[u].append((v, ticks(w)))

    def distances(self, sources):
        # No path above the cap can become usable through a nonnegative edge.
        dist = [self.limit + 1] * len(self.adj)
        queue = []
        for u in sources:
            if dist[u]:
                dist[u] = 0
                heapq.heappush(queue, (0, int(u)))
        while queue:
            d, u = heapq.heappop(queue)
            if d != dist[u]:
                continue
            for v, w in self.adj[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    heapq.heappush(queue, (dist[v], v))
        return dist

    def cost(self, passenger, distance):
        total = self.access[passenger] + distance
        return total / self.unit if total <= self.limit else math.inf

    def matrix(self, inst, sites):
        targets = inst.site_walk_node[sites].tolist()
        targets.append(inst.walk_end_node)
        rows = np.empty((inst.n_passengers, len(targets)))
        homes = {}
        for i, node in enumerate(inst.pax_walk_node.tolist()):
            homes.setdefault(node, []).append(i)
        for node, passengers in homes.items():
            dist = self.distances([node])
            for i in passengers:
                rows[i] = [self.cost(i, dist[t]) for t in targets]
        return rows[:, :-1], rows[:, -1]
