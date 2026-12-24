"""Network solver. Every accepted upper bound is independently verified.

Enumeration, sparse LP certificates and grouped branch-and-bound are separate
proof paths. A rejected incumbent cannot be used to claim a completed search.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .bounds import brute_force, exactly, group_search, no_stop_cost, price_bound, simple_bound
from .certificate import supported
from .instance import InvalidInput
from .lp_proof import KIND, SPLIT_FORMAT, SPLIT_KIND, certify, combined_interval, with_fee
from .model import Model
from .network import NetInstance, check_net_feasibility
from .route_lp import route_witness
from .search import Search
from .verify import verify_solution

SOLUTION_VERSION = 1
LP_MODES = ("auto", "on", "off")
_AUTO_LP_SITES = 50
_INITIAL_KICKS = 30
_LP_ERRORS = (ImportError, RuntimeError, ValueError, ArithmeticError, LookupError, TypeError)


def build_solution(model: Model, order) -> dict:
    """Instance IDs in service order, the driven arcs, and one assignment per passenger (-1 = the designated free walking target)."""
    inst = model.inst
    order = list(order)
    assignment = []
    for i in range(inst.n_passengers):
        costs = model.C[i, order] if order else np.zeros(0)
        j = int(np.argmin(costs)) if order else -1
        if not order or model.c0[i] <= costs[j]:
            if not np.isfinite(model.c0[i]):
                raise ValueError(f"passenger {i} has no feasible walking option")
            assignment.append(-1)
        else:
            assignment.append(int(model.sites[order[j]]))
    return {"sites": [int(model.sites[s]) for s in order], "route_arcs": model.route_arcs(order),
            "assignment": assignment, "cost": model.parts(order)}


def _checked(model, order, claimed):
    """Rebuild a candidate and check both its itinerary and the score used for pruning."""
    try:
        if order is None or any(not 0 <= j < model.S for j in order):
            return None
        sol = build_solution(model, order)
        report = verify_solution(model.inst, sol)
        if not report["ok"] or not math.isclose(claimed, report["cost"]["total"], rel_tol=1e-9, abs_tol=1e-9):
            return None
    except (ValueError, IndexError, TypeError, OverflowError):
        return None
    sol.update(cost=report["cost"], upper_bound=report["cost"]["total"], verified=True,
               warnings=report["warnings"])
    return sol


def _tol(upper):
    return 1e-9 * max(1., abs(upper))


def _gap(upper, lower):
    return 100. * (upper - lower) / upper if upper else 0.


def _prices(model, upper):
    sizes = [model.K] if model.exact_k else range(min(model.K, model.S) + 1)
    bounds, prices, detail = {}, {}, {}
    for k in sizes:
        if k == 0:
            bounds[k] = no_stop_cost(model)
        else:
            bounds[k], detail = price_bound(exactly(model, k), upper)
            prices[k] = detail.pop("h", None)
    if not model.exact_k:
        # A forbidden zero-stop alternative has cost +inf internally, null in JSON.
        detail = {"by_number_of_stops": {str(k): float(v) if math.isfinite(v) else None
                                         for k, v in bounds.items()}}
    return bounds, prices, {"value": float(min(bounds.values())), **detail}


def _group_proof(model, bounds, prices, sol, order, deadline):
    """Discard all dependent tree bounds if an improved incumbent cannot be verified."""
    start = time.perf_counter()
    seen = dict(bounds)
    stats = {"kind": "group search", "finished": True, "nodes": 0, "leaves": 0}
    for k in sorted(seen, key=seen.get):
        upper = sol["upper_bound"]
        if seen[k] >= upper - _tol(upper):
            continue
        if k == 0:
            total, candidate = seen[k], []
        else:
            left = deadline - time.perf_counter()
            if left <= 0:
                stats["finished"] = False
                break
            total, candidate, step = group_search(exactly(model, k), upper, order, left, prices[k])
            stats["nodes"] += step["nodes"]
            stats["leaves"] += step["leaves"]
            stats["finished"] &= step["finished"]
            seen[k] = max(seen[k], step["lower_bound"])
        if total < upper:
            better = _checked(model, candidate, total)
            if better is None or len(candidate) != k or better["upper_bound"] > upper + _tol(upper):
                stats.update(finished=False, rejected=True, reason="improved candidate failed verification")
                seen = dict(bounds)
                break
            if better["upper_bound"] < upper:
                sol, order = better, candidate
    upper = sol["upper_bound"]
    tolerance = _tol(upper)
    # Retain a conservative tolerance margin for all pruned parts of the tree.
    lower = max(0., min(upper - tolerance, min(seen.values())))
    stats.update(lower_bound=lower, tolerance=tolerance, seconds=time.perf_counter() - start)
    if stats["finished"] and lower < upper - tolerance:
        stats["finished"] = False
    return sol, stats


def _eligible(model):
    if model.K == 0:
        return "zero cap handled directly"
    if not supported(model.inst):
        return "requires absorbing B and network walking"
    if not model.S or not model.inst.n_passengers or model.drive_scale == 0 or model.walk_scale == 0:
        return "no sites, no passengers or zero objective coefficient"
    if model.inst.options.fixed_point_scale is not None:
        return "fixed-point mode uses the original exact search"
    return None


class _RouteProof:
    """Keep the strongest replayable LP bound across attempts and route improvements."""

    def __init__(self, model):
        self.model = model
        self.witness = self.envelope = self.selected = None
        self.split = self.child_prices = None
        self.attempts = []
        self.cert_seconds = 0.

    @property
    def interval(self):
        return (self.split or self.envelope)["interval"]

    @property
    def closed(self):
        return self.envelope is not None and self.interval["within_1e_9"]

    @property
    def lower(self):
        return self.interval["lower"] if self.envelope is not None else 0.

    def _split(self, sol, root, state, deadline, note):
        """Publish neither child until both certificates pass within the shared budget."""
        start = time.perf_counter()
        site = state.site
        fee = float(self.model.inst.site_cost[site])
        delta = max(1., 5 * root["width"])
        detail = note["split"] = dict(site=site, fraction=state.fraction)
        branches, prices = {}, {}
        try:
            for b in (0, 1):
                now = time.perf_counter()
                # Unused time passes to the next side. Reserve the cost of
                # replaying the prices on the full, uncontracted graph.
                stop = now + (deadline - now) / (2 - b) - max(.05, 1.5 * note["cert_seconds"])
                if stop <= now:
                    raise TimeoutError("insufficient split budget")
                value = max(0., fee + (1 - 2*b) * delta)
                aux = with_fee(self.model.inst, site, value)
                w = state.propose(value, stop)
                if time.perf_counter() >= stop:
                    raise TimeoutError("child solve exceeded its allowance")
                child = certify(aux, sol, w)
                if time.perf_counter() >= deadline:
                    raise TimeoutError("child verification exceeded the proof deadline")
                prices[str(b)] = w
                branches[str(b)] = dict(fee=value, certificate=child)
            interval = combined_interval(self.model.inst, site, root, branches)
            detail["lower_bound"] = interval["lower"]
            if interval["lower_int"] > root["lower_int"]:
                return dict(format=SPLIT_FORMAT, site=site, branches=branches, interval=interval), prices
        except (*_LP_ERRORS, TimeoutError) as exc:
            detail["rejected"] = str(exc)
        finally:
            detail["seconds"] = time.perf_counter() - start
        return None, None

    def attempt(self, sol, order, prices, deadline):
        left = deadline - time.perf_counter()
        if left <= 0:
            return
        try:
            # Leave time to verify the prices on the original graph. Even a
            # completed LP round supplies only a proposal, never a proof.
            inst = self.model.inst
            work = len(np.unique(inst.pax_walk_node)) * inst.n_walk_nodes
            reserve = min(left / 3, max(1.5, work * 1e-6, 1.25 * self.cert_seconds))
            reuse = []
            kwargs = {"reuse": reuse} if self.model.S >= _AUTO_LP_SITES else {}
            witness, note = route_witness(self.model, order, prices, deadline - reserve, **kwargs)
            if witness is not None:
                started = time.perf_counter()
                env = certify(self.model.inst, sol, witness)
                note["cert_seconds"] = time.perf_counter() - started
                self.cert_seconds = max(self.cert_seconds, note["cert_seconds"])
                note["lower_bound"] = env["interval"]["lower"]
                split = children = None
                if reuse and not env["interval"]["within_1e_9"]:
                    split, children = self._split(sol, env["interval"], reuse[0], deadline, note)
                interval = (split or env)["interval"]
                if self.envelope is None or interval["lower_int"] > self.interval["lower_int"]:
                    self.witness, self.envelope, self.selected = witness, env, note
                    self.split, self.child_prices = split, children
                    if split:
                        self.cert_seconds = max(self.cert_seconds, 3 * note["cert_seconds"])
        except _LP_ERRORS as exc:
            note = {"skipped": f"{type(exc).__name__}: {exc}"}
        self.attempts.append(note)

    def rebind(self, sol):
        """Prices may survive a change of itinerary, its hash and upper ticks never do."""
        if self.witness is None:
            return
        try:
            self.envelope = certify(self.model.inst, sol, self.witness)
        except _LP_ERRORS as exc:
            self.selected["rejected"] = str(exc)
            self.witness = self.envelope = self.selected = None
            self.split = self.child_prices = None
            return
        if self.split:
            # Rebind all three witnesses to the new route. If one child
            # fails the newly verified root remains usable on its own.
            try:
                site = self.split["site"]
                branches = {}
                for key, child in self.split["branches"].items():
                    aux = with_fee(self.model.inst, site, child["fee"])
                    env = certify(aux, sol, self.child_prices[key])
                    branches[key] = dict(fee=child["fee"], certificate=env)
                interval = combined_interval(self.model.inst, site, self.envelope["interval"], branches)
                self.split = dict(format=SPLIT_FORMAT, site=site, branches=branches, interval=interval)
            except _LP_ERRORS as exc:
                self.selected["split"]["rejected"] = str(exc)
                self.split = self.child_prices = None

    def export(self, out):
        if self.attempts:
            out["lp"] = self.selected or self.attempts[-1]
        if len(self.attempts) > 1:
            out["lp_attempts"] = self.attempts
        if self.envelope is not None:
            out["lp_certificate"] = self.envelope
        if self.split:
            out["lp_split"] = self.split


def _finite_cost_range(inst):
    """Keep numeric overflow distinct from +inf used to mark unreachable paths."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            k = min(int(inst.K), inst.n_sites)
            drive = (k + 1) * (inst.arc_cost.sum() + inst.turn_cost.sum())
            walk = inst.walk_cost.sum() + inst.pax_access_cost.max(initial=0.)
            if inst.options.walk_metric == "euclidean":
                extent = max(np.abs(x).max(initial=0.) for x in
                             (inst.pax_xyz, inst.site_xyz, inst.walk_node_xyz))
                walk = np.sqrt(3 * (2 * extent)**2) * inst.options.euclid_cost_per_metre
            weighted = inst.pax_weight.sum() * walk
            total = inst.site_cost.sum() + int(inst.options.trips_per_period) * (
                float(inst.beta_bus) * drive + float(inst.gamma_walk) * weighted)
            return math.isfinite(total)
    except (ArithmeticError, ValueError):
        return False


def solve(inst: NetInstance, time_budget: float = 3600.0, seed: int = 0, max_iters: int | None = None,
          exact_work: float = 4e8, proof_time: float | None = None, checkpoint: str | None = None,
          lp: str = "auto") -> dict:
    """Solve a network instance. 'auto' tries LP on medium and large non-enumerated instances.

    'on' tries LP before enumeration for supported instances. 'off' uses the
    original price and group bounds. proof_time=0 disables timed proof stages.
    In large timed runs, the first LP interrupts ILS. An open gap returns control
    to the same search. Explicit max_iters keeps the fixed-iteration experiment.
    The time budget is cooperative: a scan, enumeration or verification can overrun it.
    """
    t0 = time.perf_counter()
    out = {"version": SOLUTION_VERSION, "status": "UNKNOWN", "seed": seed}
    if lp not in LP_MODES:
        raise ValueError(f"lp must be one of {LP_MODES}")
    if any(not math.isfinite(t) or t < 0 for t in (time_budget, proof_time or 0)):
        raise ValueError("time budgets must be finite and nonnegative")
    deadline = t0 + time_budget
    try:
        inst.validate()
    except InvalidInput as exc:
        return {**out, "status": "INVALID_INPUT", "reasons": [str(exc)]}
    if not _finite_cost_range(inst):
        return {**out, "reasons": ["costs may overflow float64, rescale the instance"]}
    res = check_net_feasibility(inst)
    if not res.ok:
        return {**out, "status": res.status, "reasons": res.reasons}

    model = Model(inst)
    # A last kick includes a full Held-Karp ordering and cannot be preempted.
    # The allowance scales with O(k^2 2^k), capped at the tested K=16.
    if max_iters is None and model.S >= 50:
        k = min(model.K, 16)
        slack = .75 + .04 * (k / 8) ** 2 * 2 ** (k - 8)
        deadline -= min(.08 * time_budget, slack, 12.)
    reason = _eligible(model)
    force = lp == "on" and reason is None and proof_time != 0
    if force:
        exact, exact_order, info = None, None, {}
    else:
        exact, exact_order, info = brute_force(model, exact_work)
    if exact is None and info.get("enumerated"):
        return {**out, "status": "INFEASIBLE", "reasons": ["all stop sets and orders exhausted"],
                "proof": {"kind": "enumeration", **info}, "seconds": time.perf_counter()-t0}
    large = model.S >= _AUTO_LP_SITES
    want_lp = (force or (lp == "auto" and large)) and exact is None and proof_time != 0
    use_lp = want_lp and reason is None
    if reason and (want_lp or lp == "on"):
        out["lp"] = {"skipped": reason}
    reserved = min(900., time_budget / 4) if proof_time is None else proof_time
    # Try the first 30 kicks before committing a large budget to either solver.
    # With a time budget and no explicit iteration count, avoid spending most
    # of the hour repeating the same search before the first LP attempt.
    search_limit = max(0., deadline - time.perf_counter() - reserved)
    if use_lp:
        search_limit = min(search_limit, time_budget * 0.25)
    iterations = _INITIAL_KICKS if max_iters is None and (exact is not None or use_lp) else max_iters
    search = Search(model, seed)
    events = []
    last_checked = None

    def keep(total, order):
        nonlocal last_checked
        event = {"found_s": time.perf_counter() - t0, "cost": float(total)}
        events.append(event)
        if checkpoint is None:
            return
        partial = _checked(model, order, total)
        if partial is not None:
            event["verified_s"] = time.perf_counter() - t0
            last_checked = (list(order), total, partial)
            upper = partial["upper_bound"]
            low = min(upper, simple_bound(model))
            save_solution({**out, **partial, "status": "FEASIBLE", "partial": True, "lower_bound": low,
                           "gap_percent": _gap(upper, low), "seconds": time.perf_counter() - t0}, checkpoint)
            event["saved_s"] = time.perf_counter() - t0

    def checked_start(order, total):
        if last_checked is not None and last_checked[:2] == (order, total):
            return last_checked[2]
        result = _checked(model, order, total)
        if result is not None and events:
            events[-1]["verified_s"] = time.perf_counter() - t0
        return result

    search_deadline = deadline if max_iters is not None else time.perf_counter() + search_limit
    total, order, stats = search.ils(search_limit, iterations, on_improve=keep,
                                     deadline=search_deadline)
    method = "greedy + relocation local search + ILS"
    sol = checked_start(order, total) if order is not None else None
    if sol is None and force:
        # An LP check requires a feasible route. If forcing it deferred a small
        # enumeration, still give that enumeration a chance to find an incumbent.
        exact, exact_order, info = brute_force(model, exact_work)
        use_lp = False
        if exact is None and info.get("enumerated"):
            return {**out, "status": "INFEASIBLE", "reasons": ["all stop sets and orders exhausted"],
                    "proof": {"kind": "enumeration", **info}, "seconds": time.perf_counter()-t0}
    if exact is not None and (sol is None or exact < total):
        enumerated = _checked(model, exact_order, exact)
        if enumerated is not None:
            sol, order = enumerated, exact_order
            method += "; improved by enumeration"
        else:
            exact = None
            out["enumeration_rejected"] = True
    if sol is None:
        return {**out, "reasons": ["no verified feasible solution"], "seconds": time.perf_counter()-t0}

    upper = sol["upper_bound"]
    bounds, prices, out["price_bound"] = _prices(model, upper)
    lower = min(upper, min(bounds.values()))
    proof = None
    if exact is not None and abs(upper-exact) <= _tol(upper):
        lower = min(upper, float(exact))
        proof = {"kind": "enumeration", **info, "search_found_it": bool(total <= exact + _tol(exact))}

    # A single proof allowance covers both LP attempts and the tree. Fixed
    # iterations and deliberately forced small LPs have no second search phase.
    adaptive = use_lp and large and max_iters is None
    lp_proof = _RouteProof(model)
    price_k = min(model.K, model.S)
    spent = 0.
    allowance = reserved
    if use_lp and not adaptive and proof_time is None:
        allowance = max(0., deadline - time.perf_counter())
    if use_lp and (force or lower < upper - _tol(upper)):
        start = time.perf_counter()
        lp_proof.attempt(sol, order, prices[price_k], min(deadline, start + allowance))
        spent = time.perf_counter() - start

    if adaptive:
        initial_iters, initial_upper = stats["iterations"], upper
        # On the first improvement try the existing prices, then at most one
        # fresh LP. Later kicks only pause early if they could close the gap.
        retry = lp_proof.witness is not None and spent < allowance
        while not lp_proof.closed and max(min(bounds.values()), lp_proof.lower) < upper - _tol(upper):
            search_until = deadline - max(1.25 * lp_proof.cert_seconds, allowance - spent)
            left = search_until - time.perf_counter()
            if left <= 0:
                break
            target = math.inf if retry else max(min(bounds.values()), lp_proof.lower) + _tol(upper)
            new_total, new_order, stats = search.ils(
                left, deadline=search_until, resume=(total, order, stats), pause_at=target,
                on_improve=keep)
            if new_total >= total:
                break
            better = checked_start(new_order, new_total)
            if better is None or better["upper_bound"] >= upper:
                sol["warnings"].append("resumed ILS candidate failed verification or did not improve")
                break
            total, order, sol, upper = new_total, new_order, better, better["upper_bound"]
            start = time.perf_counter()
            limit = min(deadline, start + max(0., allowance - spent))
            lp_proof.rebind(sol)
            if retry and not lp_proof.closed and time.perf_counter() < limit:
                # Price steps and the LP's walking caps depend on the incumbent.
                # Keep the stronger bound even if the new prices turn out worse.
                fresh, h, detail = _prices(model, upper)
                if min(fresh.values()) > min(bounds.values()):
                    bounds, prices, out["price_bound"] = fresh, h, detail
                if min(fresh.values()) < upper - _tol(upper):
                    lp_proof.attempt(sol, order, h[price_k], limit)
            spent += time.perf_counter() - start
            retry = False
        out["schedule"] = {"initial_iterations": initial_iters, "initial_upper": initial_upper,
                           "resumed_iterations": stats["iterations"] - initial_iters,
                           "proof_budget": allowance, "lp_stage_seconds": spent}

    if proof is None and not lp_proof.closed and reserved > 0 and "enumeration_rejected" not in out:
        limit = min(deadline, time.perf_counter() + max(0., allowance - spent))
        before = sol
        sol, attempt = _group_proof(model, bounds, prices, sol, order, limit)
        upper = sol["upper_bound"]
        if sol is not before:
            method += "; improved by the exact search"
            lp_proof.rebind(sol)
        if attempt.get("rejected"):
            sol["warnings"].append(attempt["reason"] + ", discarded dependent bounds")
        if attempt["finished"]:
            proof = attempt
        else:
            out["proof_attempt"] = attempt
        lower = min(upper, max(min(bounds.values()), lp_proof.lower, attempt["lower_bound"]))
    lp_proof.export(out)
    if lp_proof.closed:
        lower = min(upper, lp_proof.lower)
        proof = {"kind": SPLIT_KIND if lp_proof.split else KIND, "finished": True,
                 "seconds": out["lp"]["seconds"] + out["lp"].get("split", {}).get("seconds", 0.)}
    out.update(sol)
    out.update(method=method, status="FEASIBLE", lower_bound=lower, gap_percent=_gap(upper, lower))
    if proof is not None:
        out.update(status="OPTIMAL_TOL", tolerance=_tol(upper), proof=proof)
    out["search"] = {**stats, "events": events,
                     "history": [[round(t, 3), v, name] for t, v, name in stats["history"]]}
    out["sizes"] = {"legal_sites": model.S, "passengers": inst.n_passengers, "K": model.K}
    out["seconds"] = time.perf_counter() - t0
    return out


def save_solution(sol: dict, path: str) -> None:
    tmp = os.fspath(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sol, fh, indent=1, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def load_solution(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
