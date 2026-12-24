"""Sparse turn-graph flow relaxation.

HiGHS and the price heuristic only propose a witness. An independent integer
calculation on the ORIGINAL arcs decides what bound may be used (certificate.py).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import time

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

from .bounds import walk_terms
from .model import Model
from .network import useful_arcs


@dataclass
class _Chains:
    tail: np.ndarray
    head: np.ndarray
    cost: np.ndarray
    start: int
    end: int
    site: np.ndarray
    label: np.ndarray
    inner: dict


def _contract(m: Model) -> _Chains:
    """Inside a chain every legal traversal must take every arc, in order.

    Charge all internal travel on entry. Stations remain separate decisions.
    Source and terminal are separate states, even on a single straight road.
    """
    n = m.n_arcs
    graph = m.graph.tocoo()
    useful = np.r_[useful_arcs(m.inst, m.graph), True]
    keep = useful[graph.row] & useful[graph.col]
    u, v = graph.row[keep], graph.col[keep]
    d = graph.data[keep] * m.drive_scale
    inner = ((np.bincount(u, minlength=n+1)[u] == 1) &
             (np.bincount(v, minlength=n+1)[v] == 1) &
             (u != n) & ~np.isin(v, m.last_arcs))
    sub = csr_matrix((np.ones(inner.sum()), (u[inner], v[inner])), shape=(n+1, n+1))
    _, label = connected_components(sub, directed=False)
    _, label[useful] = np.unique(label[useful], return_inverse=True)
    label[~useful] = 0
    end = int(label.max()) + 1
    internal_cost = np.bincount(label[u[inner]], weights=d[inner], minlength=end)
    last = label[m.last_arcs[useful[m.last_arcs]]]
    dst = label[v[~inner]]
    links = {int(i): (int(j), float(w)) for i, j, w in zip(u[inner], v[inner], d[inner])}
    return _Chains(np.r_[label[u[~inner]], last], np.r_[dst, np.full(len(last), end)],
                   np.r_[d[~inner] + internal_cost[dst], np.zeros(len(last))],
                   int(label[n]), end, label[m.site_arc], np.r_[label, end], links)


def _prices(src, tail, head, x, y, site, c, cap, nodes, deadline, *, perturb=1e-6):
    """Heuristic separation using unit passenger flows on the current LP support.

    Perturb *only* the auxiliary capacities. A price vector remains valid even
    if the flow is fractional or truncated. Each forward edge has reverse e^1.
    """
    adj = [[] for _ in range(nodes)]
    initial = []
    for u, v, flow in zip(tail.tolist(), head.tolist(), x.tolist()):
        if u == v:
            continue
        edge = len(initial)
        adj[u].append((v, edge))
        adj[v].append((u, edge + 1))
        initial.extend((max(flow, 0.) + perturb, 0.))
    active = np.flatnonzero(y > 1e-9)
    loc = site[active].tolist()
    capacity = y[active].tolist()
    rows = []
    first_tree = None
    for costs, limit in zip(c[:, active], cap):
        if time.perf_counter() >= deadline:
            return None
        candidates = [j for j in np.argsort(costs, kind="stable").tolist() if costs[j] < limit]
        rem, residual = capacity.copy(), initial.copy()
        need, last = 1., 0.
        for step in range(4000):
            if not candidates or need <= 1e-9:
                break
            if step % 16 == 0 and time.perf_counter() >= deadline:
                return None
            first = next((j for j in candidates if rem[j] > 1e-9), None)
            if first is None:
                break
            if step == 0 and first_tree is not None:
                pred = first_tree
            else:
                pred = [None] * nodes
                pred[src] = (-1, -1)
                queue = [src]
                for u in queue:
                    # Later trees are private. Once the cheapest unsaturated
                    # exit is reached, no remaining path can change our choice.
                    if step and pred[loc[first]] is not None:
                        break
                    for v, e in adj[u]:
                        if pred[v] is None and residual[e] > 1e-10:
                            pred[v] = (u, e)
                            queue.append(v)
                if step == 0:
                    first_tree = pred  # identical unmodified residual for every group
            j = next((j for j in candidates if rem[j] > 1e-9 and pred[loc[j]] is not None), None)
            if j is None:
                break
            amount = min(need, rem[j])
            last = costs[j]
            path = []
            v = loc[j]
            while v != src:
                v, e = pred[v]
                path.append(e)
                amount = min(amount, residual[e])
            for e in path:
                residual[e] -= amount
                residual[e ^ 1] += amount
            rem[j] -= amount
            need -= amount

        # On the residual network, propagate the cheapest unsaturated exit
        # backwards. High prices on paths without an exit help separate the LP.
        p = [limit] * nodes
        for j in candidates:
            price = costs[j]
            if rem[j] <= 1e-9 or p[loc[j]] <= price:
                continue
            p[loc[j]] = price
            queue = [loc[j]]
            for u in queue:
                for v, e in adj[u]:
                    if residual[e ^ 1] > 1e-10 and p[v] > price:
                        p[v] = price
                        queue.append(v)
        rows.append(np.minimum(p, min(last, p[src]) if need <= 1e-9 else p[src]))
    return np.asarray(rows)


def _witness(m, net, gid, history, dual):
    """Lift the proposed prices to the raw graph, with no recursion on long streets."""
    size = (int(gid.max()) + 1, net.end + 1)
    pf, pr = np.zeros(size), np.zeros(size)
    lam = np.zeros(m.inst.n_sites)
    for row, src, ids, prices in history:
        if row + len(ids) > len(dual):
            break  # new rows that could not be solved before the deadline
        weights = np.maximum(dual[row:row+len(ids)], 0.)
        if src < 0:
            lam[m.sites[ids]] = weights
        else:
            target = pf if src == net.start else pr
            target[ids] += prices * weights[:, None]
    phi = dual[net.label].copy()
    toll = np.zeros(m.n_arcs + 2)
    toll[m.inst.site_arc] = lam
    links = net.inner.copy()
    for i in list(links):
        stack = []
        while i in links:
            j, d = links.pop(i)
            stack.append((i, j, d))
            i = j
        for i, j, d in reversed(stack):
            phi[i] = phi[j] + d - toll[j]
    return dict(phi=phi, lam=lam, pf=pf, pr=pr, gid=gid, label=net.label)


@dataclass
class Reprice:
    """One stalled root LP. Both child solves reuse the same rows and basis."""
    site: int
    fraction: float
    column: int
    highs: object
    lift_args: tuple

    def propose(self, fee, deadline):
        import highspy

        h = self.highs
        if h.changeColCost(self.column, fee) != highspy.HighsStatus.kOk:
            raise RuntimeError("cannot change site fee")
        left = deadline - time.perf_counter()
        if left <= 0:
            raise TimeoutError("split deadline")
        if h.setOptionValue("time_limit", h.getRunTime() + left) != highspy.HighsStatus.kOk:
            raise RuntimeError("cannot set split deadline")
        if h.run() == highspy.HighsStatus.kError or h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError("incomplete child LP")
        return _witness(*self.lift_args, np.asarray(h.getSolution().row_dual))


def route_witness(m: Model, order, prices, deadline: float, *, max_rounds: int | None = None,
                  reuse: list[Reprice] | None = None):
    """Return (candidate price vectors or None, diagnostics). Never returns a proof status."""
    import highspy

    start = time.perf_counter()
    net = _contract(m)
    c, c0 = walk_terms(m)
    _, gid = np.unique(np.column_stack([m.c0, m.C]), axis=0, return_inverse=True)
    gid = gid.ravel()
    if not len(c) or len(c) != int(gid.max()) + 1 or not np.all(np.isfinite(prices)):
        raise ValueError("incompatible passenger price rows")
    # A row may coincide for two distinct homes. The independent checker
    # requires that each group has the same home and access cost.
    homes = np.column_stack([m.inst.pax_walk_node, m.inst.pax_access_cost])
    if len(np.unique(np.column_stack([gid, homes]), axis=0)) != len(c):
        raise ValueError("coincident cost rows at different homes")
    a, b, drive = net.tail, net.head, net.cost
    e, s, p, n = len(drive), m.S, len(c), net.end + 1
    count = e + s + p
    h = highspy.Highs()

    def checked(status):
        if status == highspy.HighsStatus.kError:
            raise RuntimeError("HiGHS rejected the LP model or option")

    for opt, value in (("output_flag", False), ("threads", 1), ("solver", "simplex"), ("presolve", "off")):
        checked(h.setOptionValue(opt, value))
    co = np.r_[drive, m.setup, np.ones(p)]
    max_walk = np.maximum(np.where(np.isfinite(c), c, 0.).max(axis=1), np.where(np.isfinite(c0), c0, 0.))
    ub = np.r_[np.full(e, m.K + 1.), np.ones(s), max_walk + 1.]
    checked(h.addCols(count, co, np.zeros(count), ub, 0, [], [], []))
    # Flow balance at A, B and intermediate states, followed by sum(y) = K or <= K.
    mat = coo_matrix((np.r_[np.ones(e), -np.ones(e), np.ones(s)],
                      (np.r_[a, b, np.full(s, n)], np.r_[np.arange(e), np.arange(e), np.arange(e, e+s)])),
                     shape=(n+1, count)).tocsr()
    rhs = np.zeros(n+1)
    rhs[net.start], rhs[net.end], rhs[n] = 1., -1., m.K
    lhs = rhs.copy()
    if not m.exact_k:
        lhs[n] = 0.
    checked(h.addRows(n+1, lhs, rhs, mat.nnz, mat.indptr, mat.indices, mat.data))
    incoming = [[] for _ in range(n)]
    for i, node in enumerate(b):
        incoming[node].append(i)
    billed = np.minimum(c0, c[:, order].min(axis=1)) if len(order) else c0
    cap = np.minimum(c0, np.maximum.reduce([1.6*prices, c.min(axis=1)+1., 1.1*billed]))
    history = []

    def add(matrix, right):
        checked(h.addRows(len(right), right, np.full(len(right), np.inf), matrix.nnz,
                          matrix.indptr, matrix.indices, matrix.data))

    def walk_cuts(pi, u, v, src, sol=None):
        # Drops along the prefix to a boarding site (or the reversed suffix)
        # plus the site's deficit cover its discount relative to pi[src].
        ux = np.maximum(0., pi[:, u] - pi[:, v])
        uy = np.maximum(0., pi[:, net.site] - c)
        ids = np.arange(p)
        if sol is not None:
            violation = pi[:, src] - (ux @ sol[:e] + uy @ sol[e:e+s] + sol[-p:])
            ids = np.flatnonzero(violation > 1e-5)
        if len(ids):
            history.append((h.getNumRow(), src, ids, pi[ids].copy()))
            endcols = np.zeros((len(ids), p))
            endcols[np.arange(len(ids)), ids] = 1.
            add(csr_matrix(np.hstack([ux[ids], uy[ids], endcols])), pi[ids, src])
        return len(ids)

    for factor in (0.65, 1., 1.4):
        initial = np.minimum(prices * factor, c0)
        walk_cuts(np.broadcast_to(initial[:, None], (p, n)), a, b, net.start)

    linked = np.zeros(s, dtype=bool)
    dual = None
    note = {"rounds": 0, "states": n, "edges": e, "groups": p, "stop": "round limit",
            "extra_cuts": 0}
    for it in itertools.count() if max_rounds is None else range(max_rounds):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            note["stop"] = "time limit"
            break
        # HiGHS counts cumulative runtime across h.run() calls. Our wall
        # deadline already accounts for prior solves and cut separation.
        checked(h.setOptionValue("time_limit", h.getRunTime() + remaining))
        checked(h.run())
        status = h.getModelStatus()
        if status != highspy.HighsModelStatus.kOptimal:
            note["stop"] = ("time limit" if status == highspy.HighsModelStatus.kTimeLimit
                            else h.modelStatusToString(status))
            break
        result = h.getSolution()
        dual = np.asarray(result.row_dual)
        sol = np.asarray(result.col_value)
        x, y = sol[:e], sol[e:e+s]
        note.update(fractional_sites=int(np.count_nonzero(abs(y - y.round()) > 1e-5)),
                    fractional_flows=int(np.count_nonzero(abs(x - x.round()) > 1e-5)))
        note.update(rounds=it+1, rows=h.getNumRow(), objective=float(h.getObjectiveValue()))
        if it == 99:
            # Diagnostic only. The LP objective is never exported as a bound.
            note["round100"] = dict(objective=note["objective"], seconds=time.perf_counter() - start)
        if (it + 1) % 25 == 0:
            note.setdefault("progress", []).append(dict(rounds=it+1, rows=note["rows"],
                                                        seconds=time.perf_counter() - start))
        inflow = np.bincount(b, weights=x, minlength=n)
        links = np.flatnonzero((y > inflow[net.site] + 1.e-6) & ~linked)
        if len(links):
            # Each visited chain can host several sites. Link each y individually.
            rows, cols, values = [], [], []
            for k, j in enumerate(links):
                idx = incoming[net.site[j]]
                rows.extend([k] * (len(idx)+1))
                cols.extend(idx + [e+j])
                values.extend([1.] * len(idx) + [-1.])
            history.append((h.getNumRow(), -1, links, None))
            add(csr_matrix((values, (rows, cols)), shape=(len(links), count)), np.zeros(len(links)))
            linked[links] = True
        added = len(links)
        for u, v, src in [(a, b, net.start), (b, a, net.end)]:
            pi = _prices(src, u, v, x, y, net.site, c, cap, n, deadline)
            if pi is None:
                note["stop"] = "time limit"
                break
            added += walk_cuts(pi, u, v, src, sol)
        if note["stop"] == "time limit":
            break
        if not added:
            # The normal price caps depend on the incumbent. Before stopping,
            # check the unperturbed support with a cap covering every finite
            # walk. Generated rows and witnesses have exactly the same form.
            note.setdefault("first_stall", dict(rounds=it+1, objective=note["objective"],
                            fractional_sites=note["fractional_sites"], fractional_flows=note["fractional_flows"]))
            for u, v, src in [(a, b, net.start), (b, a, net.end)]:
                pi = _prices(src, u, v, x, y, net.site, c, np.minimum(c0, max_walk + 1.),
                             n, deadline, perturb=0.)
                if pi is None:
                    note["stop"] = "time limit"
                    break
                added += walk_cuts(pi, u, v, src, sol)
            note["extra_cuts"] += added
            if note["stop"] == "time limit":
                break
        if not added:
            note["stop"] = "no violated cuts found"
            if reuse is not None and note["fractional_sites"]:
                pos = int(np.argmin(np.abs(y - .5)))
                if 1e-5 < y[pos] < 1 - 1e-5:
                    reuse.append(Reprice(int(m.sites[pos]), float(y[pos]), e + pos,
                                         h, (m, net, gid, history)))
            break
    witness = _witness(m, net, gid, history, dual) if dual is not None else None
    note["seconds"] = time.perf_counter() - start
    return witness, note
