"""Heuristic search on the network problem: greedy start, exact single-stop relocation, iterated local search.

The relocation scan is exact for what it claims: with the other stops and their order fixed, it gives the total
cost of putting one more stop at every candidate site, in the best slot of the order. A move that the scan
accepts is then re-ordered by Held-Karp, which can only lower its cost further.
"""
from __future__ import annotations

import time

import numpy as np

from .model import Model
from .network import longest_site_chain


class Search:
    def __init__(self, model: Model, seed: int = 0):
        self.m = model
        self.rng = np.random.default_rng(seed)
        self.scans = 0
        # for the kicks: the sites nearest to each passenger
        n_near = min(model.S, 40)
        self._near = np.argsort(model.C, axis=1)[:, :n_near] if model.S and len(model.w) else np.zeros((0, 0), dtype=int)

    # ------------------------------------------------------------------ the scan
    def scan(self, rest):
        """Total cost of rest + one more site, for every site: returns (totals (S,), best slot (S,))."""
        total, slot, _ = self._scan(rest)
        return total, slot

    def _scan(self, rest):
        m = self.m
        self.scans += 1
        k = len(rest)
        drive = m.order_cost(rest)
        if not np.isfinite(drive):
            # Inserting a site cannot make a disconnected pair of arcs reachable.
            return np.full(m.S, np.inf), np.zeros(m.S, dtype=int), np.full(m.S, np.inf)
        base = m.walk_per_passenger(rest)
        walk = m.weighted_walk(np.minimum(base[:, None], m.C))
        ins = np.empty((k + 1, m.S))
        for p in range(k + 1):
            head = m.d0 if p == 0 else m.drive_from(rest[p - 1])
            tail = m.dT if p == k else m.drive_to(rest[p])
            if k == 0:
                leg = m.direct
            elif p == 0:
                leg = m.d0[rest[0]]
            elif p == k:
                leg = m.dT[rest[-1]]
            else:
                leg = m.drive_from(rest[p - 1])[rest[p]]
            ins[p] = head + tail - leg
        slot = ins.argmin(axis=0)
        drives = drive + ins.min(axis=0)
        total = m.total_cost(m.setup[rest].sum() + m.setup, drives, walk)
        total[rest] = np.inf
        return total, slot, drives

    # ------------------------------------------------------------------ construction
    def _coverage_move(self, order, drives):
        """When no one-site extension serves everyone, cover the most new passengers first."""
        m = self.m
        missing = ~np.isfinite(m.walk_per_passenger(order))
        gains = np.isfinite(m.C[missing]).sum(axis=0)
        gains[order] = 0
        gains[~np.isfinite(drives)] = 0
        if not gains.any():
            return None
        candidates = np.flatnonzero(gains == gains.max())
        costs = m.setup[candidates] + m.drive_scale * drives[candidates]
        return int(candidates[np.argmin(costs)])

    def greedy(self):
        m, order = self.m, []
        total = m.parts(order)["total"]
        while len(order) < min(m.K, m.S):
            totals, slot, drives = self._scan(order)
            x = int(np.argmin(totals))
            if not np.isfinite(totals[x]):
                if np.isfinite(total) or len(order) + 1 >= m.K:
                    break
                x = self._coverage_move(order, drives)
                if x is None:
                    break
            elif not m.exact_k and totals[x] >= total:
                break
            total, order, _ = m.evaluate(order[:slot[x]] + [x] + order[slot[x]:])
        return total, order

    def random_start(self):
        m = self.m
        return m.evaluate([int(v) for v in self.rng.choice(m.S, size=min(m.K, m.S), replace=False)])[:2]

    def repair_start(self, deadline=None, node_limit=2048):
        """Find one seed after ordinary starts fail. Exhaustion never proves infeasibility."""
        m = self.m
        missing = np.flatnonzero(~np.isfinite(m.c0))
        if not len(missing):
            # Everyone can reach the free target. A maximum chain supplies any required prefix.
            sites = longest_site_chain(m.inst)[:m.K] if m.exact_k else []
            order = np.searchsorted(m.sites, sites).tolist()
            return m.parts(order)["total"], order

        # A set of legal arcs can be served in some order iff each pair is
        # comparable by reachability (the SCCs then form a chain). Intersect
        # this mask lazily, never materialise an S x S reachability matrix.
        cover = np.isfinite(m.C[missing])
        remaining = node_limit

        def visit(stops, available, need):
            nonlocal remaining
            slots = m.K - len(stops)
            if not len(need) and (not m.exact_k or not slots):
                return stops
            if not slots or (m.exact_k and available.sum() < slots):
                return None
            if len(need):
                # Choose the most constrained passenger, including zero weights.
                choices = cover[need] & available
                counts = choices.sum(axis=1)
                pivot = int(counts.argmin())
                if not counts[pivot]:
                    return None
                candidates = np.flatnonzero(choices[pivot])
                gain = choices[:, candidates].sum(axis=0)
                candidates = candidates[np.lexsort((m.setup[candidates], -gain))]
            else:
                candidates = np.flatnonzero(available)  # fill remaining exact-K slots
            for j in candidates:
                if remaining <= 0 or (deadline is not None and time.perf_counter() >= deadline):
                    break
                remaining -= 1
                # Earlier alternatives for this pivot were already explored.
                available[j] = False
                rest = need[~cover[need, j]]
                if slots == 1 and len(rest):
                    continue
                compatible = np.isfinite(m.drive_from(j)) | np.isfinite(m.drive_to(j))
                result = visit(stops + [int(j)], available & compatible, rest)
                if result is not None:
                    return result
            return None

        found = visit([], np.ones(m.S, dtype=bool), np.arange(len(missing)))
        return (np.inf, []) if found is None else m.evaluate(found)[:2]

    # ------------------------------------------------------------------ local search
    def local_search(self, order, total=None):
        m = self.m
        order = list(order)
        if total is None:
            total = m.parts(order)["total"]
        improved = True
        while improved:
            improved = False
            j = 0
            while j < len(order):
                rest = order[:j] + order[j + 1:]
                totals, slot = self.scan(rest)
                x = int(np.argmin(totals))
                best, new = totals[x], rest[:slot[x]] + [x] + rest[slot[x]:]
                if not m.exact_k:                              # with "at most K": dropping the stop is a move too
                    dropped = m.parts(rest)["total"]
                    if dropped <= best:
                        best, new = dropped, rest
                if best < total - 1e-9 * max(1.0, abs(total)):
                    total, order, _ = m.evaluate(new)
                    improved = True
                else:
                    j += 1
            if not m.exact_k and len(order) < min(m.K, m.S):   # ... and so is adding one
                totals, slot = self.scan(order)
                x = int(np.argmin(totals))
                if totals[x] < total - 1e-9 * max(1.0, abs(total)):
                    total, order, _ = m.evaluate(order[:slot[x]] + [x] + order[slot[x]:])
                    improved = True
        return total, order

    # ------------------------------------------------------------------ iterated local search
    def _kick_site(self, taken):
        m = self.m
        for _ in range(100):
            if self._near.size and self.rng.random() < 0.5:    # near a random passenger
                x = int(self._near[self.rng.integers(self._near.shape[0]), self.rng.integers(self._near.shape[1])])
            else:
                x = int(self.rng.integers(m.S))
            if x not in taken and np.isfinite(m.d0[x] + m.dT[x]):
                return x
        return None

    def ils(self, time_budget: float, max_iters: int | None = None, starts=("greedy", "random", "repair"), on_improve=None,
            deadline: float | None = None, *, resume=None, pause_at: float | None = None):
        """Returns (total, order, stats). Deterministic for a fixed seed when `max_iters` ends the run.
        `on_improve(total, order)` is called for every new best solution (used to save it at once).
        An absolute perf_counter deadline limits further starts and kicks even in fixed-iteration mode.
        Resume a previous result on the SAME Search to keep the RNG stream, iteration numbers
        and cumulative active ILS time (excluding proof pauses). pause_at returns control after
        an improving kick reaches this cost, never claiming a proof."""
        m, t0 = self.m, time.perf_counter()
        best_total, best = np.inf, None
        history = []
        iters, elapsed = 0, 0.
        if resume is not None:
            best_total, best, previous = resume
            iters, elapsed = previous["iterations"], previous["seconds"]
            history = list(previous["history"])
            starts = ()
        for name in starts:
            if best is not None and deadline is not None and time.perf_counter() >= deadline:
                break
            if name == "repair":
                if best is not None:
                    continue
                total, order = self.repair_start(deadline)
            else:
                total, order = self.greedy() if name == "greedy" else self.random_start()
            if not np.isfinite(total) or not m.feasible_size(len(order)):
                continue
            total, order = self.local_search(order, total)
            if total < best_total:
                best_total, best = total, order
                history.append((time.perf_counter() - t0, float(total), name))
                if on_improve is not None:
                    on_improve(total, list(order))
        if best is None:
            return np.inf, None, {"iterations": 0, "history": history, "seconds": time.perf_counter() - t0}
        while m.S > len(best) and len(best) > 0:
            if max_iters is not None and iters >= max_iters:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if max_iters is None and time.perf_counter() - t0 >= time_budget:
                break
            iters += 1
            q = int(self.rng.integers(1, min(3, len(best), m.S - len(best)) + 1))
            out = set(int(v) for v in self.rng.choice(len(best), size=q, replace=False))
            cand = [s for i, s in enumerate(best) if i not in out]
            taken = set(best)
            for _ in range(q):
                x = self._kick_site(taken)
                if x is None:
                    break
                taken.add(x)
                cand.insert(int(self.rng.integers(len(cand) + 1)), x)
            if len(cand) != len(best):
                continue
            total, cand, _ = m.evaluate(cand)
            if not np.isfinite(total):
                continue
            total, cand = self.local_search(cand, total)
            if total < best_total - 1e-9 * max(1.0, abs(best_total)):
                best_total, best = total, cand
                history.append((elapsed + (time.perf_counter() - t0), float(total), f"ils {iters}"))
                if on_improve is not None:
                    on_improve(total, list(cand))
                if pause_at is not None and best_total <= pause_at:
                    break
        return best_total, best, {"iterations": iters, "history": history, "scans": self.scans,
                                  "dijkstra_runs": m.dijkstra_runs, "seconds": elapsed + (time.perf_counter() - t0)}
