"""Lower bounds and exact answers for the network problem.

price_bound      the Lagrangian ("price") bound on the network: valid for any prices,
                 improved by subgradient steps. Every passenger has a price h[i] (never above the cost of
                 walking to the free target); a site's net price is its setup cost minus what passengers would pay to use it;
                 a route must reach its farthest site, so the K cheapest net prices are taken among the sites
                 no farther than that.
group_search     exact search: the proof used by the solver.
branch_and_bound a second, simpler exact search; kept as an independent cross-check of the first.
brute_force      every set of K sites and every order: the proven optimum of a small problem.
"""
from __future__ import annotations

import copy
import heapq
import itertools
import math

import numpy as np
from .model import Model, scale_cost


def exactly(model: Model, k: int) -> Model:
    """The same problem with exactly k stops. The copy shares the distance caches of the original.
    "At most K" is handled as the best of "exactly k" for k = 0..K."""
    view = copy.copy(model)
    view.K, view.exact_k = int(k), True
    return view


def no_stop_cost(model: Model) -> float:
    """Exact cost of the solution without any stop: drive straight, everybody walks to the free target."""
    return model.parts([])["total"]


def walk_terms(model: Model):
    """Walking costs in objective units, with passengers who cost the same everywhere merged into one row
    (people at the same door): returns (c (G, S), c0 (G,)). Merging changes no cost, only the size."""
    m = model
    if not len(m.w):
        return np.zeros((0, m.S)), np.zeros(0)
    rows, inverse = np.unique(np.column_stack([m.c0, m.C]), axis=0, return_inverse=True)
    weight = np.bincount(np.ravel(inverse), weights=m.w, minlength=len(rows))
    # Zero price never grants access. Impossible options stay at infinity even for
    # a group of zero-weight passengers, or if the whole walking term is free.
    scaled = np.multiply(m.walk_scale * weight[:, None], rows, out=np.full_like(rows, np.inf),
                         where=np.isfinite(rows))
    return np.ascontiguousarray(scaled[:, 1:]), scaled[:, 0].copy()


def simple_bound(model: Model) -> float:
    """Each part at its own minimum: no stop cheaper than the K cheapest, no route shorter than the direct
    drive, nobody walks less than to their nearest site (or to the free target)."""
    m = model
    walk = np.minimum(m.c0, m.C.min(axis=1)) if m.S else m.c0
    setup = float(np.sort(m.setup)[:m.K].sum()) if m.exact_k else 0.0
    return float(m.total_cost(setup, m.direct, m.weighted_walk(walk)))


def price_bound(model: Model, upper: float, max_iters: int = 300):
    """Returns (bound, info). `upper` must be the cost of a verified solution (it only sets the step length)."""
    m = model
    base = simple_bound(m)
    if m.exact_k and m.K == 0:
        return no_stop_cost(m), {"iterations": 0, "rule": "no stops"}
    if not m.exact_k or m.S < m.K or not np.isfinite(upper) or not np.isfinite(base):
        return base, {"iterations": 0, "rule": "simple"}
    c, c0 = walk_terms(m)                                       # (G, S) in objective units
    f = m.setup
    ell = m.drive_scale * (m.d0 + m.dT)
    order = np.argsort(ell, kind="stable")
    ell_sorted = ell[order]
    K = m.K

    def inner(q):
        """min over prefixes (by distance) of: K smallest net prices in the prefix + the prefix's distance."""
        heap, total, low, at = [], 0.0, np.inf, -1
        qs = q[order]
        for t in range(len(order)):
            v = qs[t]
            if len(heap) < K:
                heapq.heappush(heap, -v)
                total += v
            elif v < -heap[0]:
                total += v + heapq.heappushpop(heap, -v)
            else:
                continue
            if len(heap) == K and total + ell_sorted[t] < low:
                low, at = total + ell_sorted[t], t
        return low, at

    best, best_rule, iters_used, best_h = base, "simple", 0, None
    for rule in ("long", "short"):
        h = np.minimum(c0, c.min(axis=1)) if c.shape[0] else np.zeros(0)
        theta, stall, local_best = 2.0, 0, -np.inf
        for it in range(max_iters if rule == "long" else 40):
            iters_used += 1
            q = f - np.maximum(0.0, h[:, None] - c).sum(axis=0)
            low, at = inner(q)
            bound = float(h.sum() + low)
            if bound > local_best:
                local_best, stall = bound, 0
            else:
                stall += 1
            if bound > best or best_h is None:
                best_h = h.copy()                       # the prices that produced the best bound (kept for B&B)
                if bound > best:
                    best, best_rule = bound, rule
            prefix = order[:at + 1]
            chosen = prefix[np.argsort(q[prefix], kind="stable")[:K]]
            g = 1.0 - (c[:, chosen] < h[:, None]).sum(axis=1)
            norm = float(g @ g)
            if norm == 0.0 or best >= upper:
                break
            if rule == "long":
                if stall >= 10:
                    theta, stall = theta / 2, 0
                    if theta < 1e-4:
                        break
                step = theta * (upper - bound) / norm
            else:
                step = max(1.0, math.floor((upper - bound) / norm))
            h = np.minimum(c0, np.maximum(0.0, h + step * g))
    return best, {"iterations": iters_used, "rule": best_rule, "simple_bound": base, "h": best_h}


def _capped_prices(c, c0, prices):
    """An optional free target caps the price in either exact search."""
    if prices is None:
        cheapest = np.minimum(c0, c.min(axis=1))
        return np.where(np.isfinite(cheapest), cheapest, 0.0)
    h = np.asarray(prices, dtype=float)
    if h.shape != c0.shape or not np.isfinite(h).all():
        raise ValueError("expected one finite price per walking group")
    return np.minimum(h, c0)


def _cutoff(upper):
    """The incumbent may be infinite before the first feasible leaf is found."""
    if not math.isfinite(upper):
        return np.inf
    return max(0.0, upper - 1e-9 * max(1.0, abs(upper)))


def branch_and_bound(model: Model, upper: float, incumbent, time_limit: float = 60.0, prices=None):
    """Exact search for "exactly K": returns (total, order, info); info["finished"] says whether it is a proof.

    Sites are sorted by net price q (setup minus what passengers would pay, at the prices of the price bound).
    A partial choice Y0 with r stops still to pick from the sites after position u costs at least
        sum of prices + q(Y0) + the r smallest later net prices + drive_scale * (best route through Y0),
    because a route that serves more stops is never cheaper. Nodes whose bound reaches the incumbent are cut;
    complete sets are costed exactly. A cut uses a relative margin of 1e-9, which is the tolerance of the proof.
    """
    import time
    m, K, S = model, model.K, model.S
    t0 = time.perf_counter()
    if not m.exact_k or K < 1 or S < K:
        return upper, incumbent, {"finished": False, "nodes": 0, "reason": "only for exactly K stops"}
    if prices is None:
        prices = price_bound(m, upper)[1].get("h")
    c, c0 = walk_terms(m)
    h = _capped_prices(c, c0, prices)
    q = m.setup - np.maximum(0.0, h[:, None] - c).sum(axis=0)
    H = float(h.sum())
    idx = np.argsort(q, kind="stable")
    qs = q[idx]
    prefix = np.concatenate([[0.0], np.cumsum(qs)])
    single = (m.d0 + m.dT)[idx]
    best = {"total": float(upper), "order": list(incumbent) if incumbent is not None else None}
    state = {"nodes": 0, "leaves": 0, "timeout": False}

    def rec(t, chosen, qsum, drive):
        r = K - len(chosen)
        for u in range(t, S - r + 1):
            rest_q = qsum + prefix[u + r] - prefix[u]            # this site and the r - 1 cheapest after it
            cutoff = _cutoff(best["total"])
            if H + rest_q + m.drive_scale * drive >= cutoff:
                return                                           # later sites only cost more
            if H + rest_q + m.drive_scale * max(drive, single[u]) >= cutoff:
                continue
            state["nodes"] += 1
            if state["nodes"] % 256 == 0 and time.perf_counter() - t0 > time_limit:
                state["timeout"] = True
                return
            new = chosen + [int(idx[u])]
            new_drive, order = m.best_order(new)
            if not math.isfinite(new_drive) or H + rest_q + m.drive_scale * new_drive >= cutoff:
                continue
            if r == 1:
                state["leaves"] += 1
                total = m.parts(order)["total"]
                if total < best["total"]:
                    best["total"], best["order"] = float(total), order
            else:
                rec(u + 1, new, qsum + qs[u], new_drive)
                if state["timeout"]:
                    return

    rec(0, [], 0.0, m.direct)
    return best["total"], best["order"], {"finished": not state["timeout"], "nodes": state["nodes"],
                                          "leaves": state["leaves"], "seconds": time.perf_counter() - t0,
                                          "tolerance": 1e-9 * max(1.0, abs(best["total"]))}


def brute_force(model: Model, max_work: float = 4e8, chunk: int = 200_000):
    """The optimum by enumeration: returns (total, order, info), or (None, None, info) when it is too large.

    Work = number of site sets * number of orders. The enumerated flag distinguishes an exhausted
    search with no feasible set from a skipped enumeration. Sums may differ in their last digits
    from the same sums made in another order (reported as a tolerance).
    """
    m, K, S = model, model.K, model.S
    largest = min(K, S)
    sizes = [K] if m.exact_k else range(largest + 1)
    # A list of all permutations at K=10 alone would hold 3,628,800 Python tuples.
    # Let the branch searches use Held-Karp instead, even when there are few sets.
    if largest >= 10:
        return None, None, {"enumerated": False, "reason": "too many permutations to materialize"}
    work = sum(math.perm(S, k) for k in sizes if k <= S)
    info = {"sets": sum(math.comb(S, k) for k in sizes if k <= S), "work": work, "enumerated": False}
    if work > max_work or (m.exact_k and S < K):
        return None, None, info
    if largest >= 2:
        if 8 * S * S > 256 * 1024**2:
            return None, None, {**info, "reason": "drive matrix would exceed 256 MiB"}
        D = np.empty((S, S))
        for k in range(S):
            D[k] = m.drive_from(k)
    # Limit the columns held simultaneously in the walking matrix and one gathered operand.
    chunk = min(chunk, max(1, 128 * 1024**2 // (16 * max(1, len(m.w)))))
    best_total, best_order = np.inf, None
    for k in sizes:
        if k > S:
            continue
        if k == 0:
            total = no_stop_cost(m)
            if total < best_total:
                best_total, best_order = float(total), []
            continue
        perms = list(itertools.permutations(range(k)))
        combos = itertools.combinations(range(S), k)
        while True:
            block = np.fromiter(itertools.chain.from_iterable(itertools.islice(combos, chunk)), dtype=np.int64)
            if block.size == 0:
                break
            block = block.reshape(-1, k)
            drive = np.full(block.shape[0], np.inf)
            which = np.zeros(block.shape[0], dtype=np.int64)
            for pi, perm in enumerate(perms):
                cost = m.d0[block[:, perm[0]]] + m.dT[block[:, perm[-1]]]
                for a, b in zip(perm[:-1], perm[1:]):
                    cost = cost + D[block[:, a], block[:, b]]
                better = cost < drive
                drive[better], which[better] = cost[better], pi
            walk = np.broadcast_to(m.c0[:, None], (len(m.w), block.shape[0])).copy()
            for col in range(k):
                np.minimum(walk, m.C[:, block[:, col]], out=walk)
            total = m.total_cost(m.setup[block].sum(axis=1), drive, m.weighted_walk(walk))
            i = int(np.argmin(total))
            if total[i] < best_total:
                best_total = float(total[i])
                best_order = [int(block[i, p]) for p in perms[which[i]]]
    info["enumerated"] = True
    if best_order is None:
        return None, None, info
    return best_total, best_order, info


def _prefix_smallest(p, k):
    """out[z] = sum of the k smallest of p[:z] (infinite while z < k). Only the few positions where a new
    value enters the k smallest are handled one by one; the stretches between them are filled at once."""
    n = len(p)
    if k == 0:
        return np.zeros(n)
    out = np.full(n, np.inf)
    if n <= k:
        return out
    heap = [-float(x) for x in p[:k]]
    heapq.heapify(heap)
    total = float(np.sum(p[:k]))
    z = k
    while z < n:
        limit, nxt = -heap[0], z
        while nxt < n:
            block = p[nxt:nxt + 4096] < limit
            hit = int(block.argmax())
            if block[hit]:
                nxt += hit
                break
            nxt += len(block)
        out[z:min(nxt, n - 1) + 1] = total
        if nxt >= n:
            break
        total += float(p[nxt]) + heapq.heappushpop(heap, -float(p[nxt]))
        z = nxt + 1
    return out


def group_search(model: Model, upper: float, incumbent, time_limit: float = 60.0, prices=None):
    """Exact search for "exactly K" on the network. Returns (total, order, info).

    info["finished"] says whether the result is a proof; info["lower_bound"] is valid either way (when the
    time runs out it is the smallest bound among the parts of the tree not yet searched, capped by the answer).

    A node has chosen stops R; its candidates carry v (no route through R and this site drives less) and
    p (setup cost minus what passengers would still pay to use it, with each passenger's price capped by the
    stops already chosen, so that no discount is counted twice). Candidates are sorted by v; the group of
    candidate z holds the sets whose last member in that order is z, and costs at least
        base + p[z] + v[z] + the r - 1 smallest p before z.
    """
    import time
    m, K, S = model, model.K, model.S
    t0 = time.perf_counter()
    info = {"finished": False, "nodes": 0, "leaves": 0, "lower_bound": -np.inf}
    if not m.exact_k or K < 1 or S < K:
        return upper, incumbent, {**info, "reason": "only for exactly K stops"}
    c, c0 = walk_terms(m)
    f = m.setup
    if prices is None:
        prices = price_bound(m, upper)[1].get("h")
    h = _capped_prices(c, c0, prices)
    best = {"total": float(upper), "order": list(incumbent) if incumbent is not None else None}
    state = {"nodes": 0, "leaves": 0, "timeout": False}
    scale = m.drive_scale

    def cut():
        """A branch is dropped when its bound reaches this: the tolerance of the proof is 1e-9, relative."""
        return _cutoff(best["total"])

    def two_stop(a, js):
        """Drive cost of the best route that serves a and j only, for each j (infinite if neither order works)."""
        drive = np.minimum(m.d0[a] + m.drive_from(a)[js] + m.dT[js], m.d0[js] + m.drive_to(a)[js] + m.dT[a])
        return scale_cost(drive, scale)

    def rec(R, ids, v, p, t, base, r):
        """Returns the smallest bound among the groups of this subtree that were not searched (inf if none)."""
        order = np.lexsort((ids, v))
        ids, v, p = ids[order], v[order], p[order]
        if r == 1:                                        # complete sets: cost setup and walking exactly
            walked = np.minimum(c0, c[:, R].min(axis=1)) if R else c0
            site = f[R].sum() + f[ids] + np.minimum(walked[:, None], c[:, ids]).sum(axis=0)
            low = site + v
            todo = np.flatnonzero(low < cut())
            todo = todo[np.argsort(low[todo], kind="stable")]
            for pos, z in enumerate(todo):
                if low[z] >= cut():
                    break
                state["leaves"] += 1
                if state["leaves"] % 64 == 0 and time.perf_counter() - t0 > time_limit:
                    state["timeout"] = True
                    return float(low[z])
                drive, stops = m.best_order(R + [int(ids[z])])
                if math.isfinite(drive) and site[z] + scale * drive < best["total"]:
                    total = m.parts(stops)["total"]
                    if total < best["total"]:
                        best["total"], best["order"] = float(total), stops
            return np.inf
        low = base + p + v + _prefix_smallest(p, r - 1)
        todo = np.flatnonzero(low < cut())
        todo = todo[np.argsort(low[todo], kind="stable")]
        for pos, z in enumerate(todo):
            if low[z] >= cut():
                break
            if time.perf_counter() - t0 > time_limit:
                state["timeout"] = True
                return float(low[z])
            state["nodes"] += 1
            a = int(ids[z])
            chosen = R + [a]
            js = ids[:z]
            floor = scale_cost(m.best_order(chosen)[0], scale)  # a route through more stops is never shorter
            v2 = np.maximum(np.maximum(v[z], floor), two_stop(a, js))
            ok = np.isfinite(v2)
            js, v2 = js[ok], v2[ok]
            if len(js) < r - 1:
                continue
            t2 = np.minimum(t, c[:, a])
            p2 = f[js] - np.maximum(0.0, t2[:, None] - c[:, js]).sum(axis=0)
            left = rec(chosen, js, v2, p2, t2, base + p[z], r - 1)
            if state["timeout"]:
                rest = float(low[todo[pos + 1]]) if pos + 1 < len(todo) else np.inf
                return min(left, rest)
        return np.inf

    q = f - np.maximum(0.0, h[:, None] - c).sum(axis=0)
    left = rec([], np.arange(S), scale * (m.d0 + m.dT), q, h.copy(), float(h.sum()), K)
    finished = not state["timeout"]
    lower = cut() if finished else min(cut(), left)
    return best["total"], best["order"], {"finished": finished, "nodes": state["nodes"], "leaves": state["leaves"],
                                          "lower_bound": float(lower), "tolerance": 1e-9 * max(1.0, abs(best["total"])),
                                          "seconds": time.perf_counter() - t0}
