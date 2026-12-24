"""Portable, self-contained LP witnesses in solution JSON. No solver dependency for replay."""
from __future__ import annotations

import base64
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import json
import math
import zlib

import numpy as np

from .certificate import SCALE, check_certificate, interval_from_ticks
from .network import ARRAYS, NetInstance

KIND = "route LP certificate"
SPLIT_KIND = "single-site LP certificate"
SPLIT_FORMAT = "busopt-single-site-v1"
FORMAT = "busopt-route-v1"


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=lambda v: v.item()).encode("utf8")


def _fingerprint(inst, sol):
    # Bind the data and the claimed itinerary. Source provenance is descriptive.
    digest = hashlib.sha256(_json([int(inst.start_node), int(inst.end_node), int(inst.walk_end_node),
                                   int(inst.K), inst.k_mode, float(inst.beta_bus), float(inst.gamma_walk),
                                   asdict(inst.options), sol["sites"], sol["route_arcs"], sol["assignment"]]))
    for name in sorted(ARRAYS):
        a = getattr(inst, name)
        digest.update(_json([name, a.dtype.str, a.shape]))
        digest.update(a.tobytes())
    return digest.hexdigest()


def _layout(inst, groups, states):
    n = inst.n_arcs + 2
    if (type(groups) is not int or not 0 <= groups <= inst.n_passengers
            or type(states) is not int or not 1 <= states <= n):
        raise ValueError("invalid certificate dimensions")
    return (("phi", "<f8", (n,)), ("lam", "<f8", (inst.n_sites,)),
            ("pf", "<f8", (groups, states)), ("pr", "<f8", (groups, states)),
            ("gid", "<i8", (inst.n_passengers,)), ("label", "<i8", (n,)))


def certify(inst: NetInstance, sol: dict, witness: dict) -> dict:
    """Encode the proposal, then bound exactly the numbers being saved."""
    expected = ("phi", "lam", "pf", "pr", "gid", "label")
    if (not isinstance(witness, dict) or any(not isinstance(witness.get(k), np.ndarray) for k in expected)
            or witness["pf"].ndim != 2):
        raise ValueError("malformed price proposal")
    groups, states = witness["pf"].shape
    data = {k: np.asarray(witness[k], dtype=t) for k, t, _ in _layout(inst, groups, states)}
    result = check_certificate(inst, sol, data)
    raw = b"".join(a.tobytes() for a in data.values())
    return {"format": FORMAT, "groups": groups, "states": states, "interval": result,
            "problem_and_route_sha256": _fingerprint(inst, sol),
            "prices_sha256": hashlib.sha256(raw).hexdigest(),
            "prices": base64.b64encode(zlib.compress(raw)).decode("ascii")}


def _replay_one(inst, sol, env):
    if not isinstance(env, dict) or env.get("format") != FORMAT:
        raise ValueError("missing or unsupported LP certificate")
    if env.get("problem_and_route_sha256") != _fingerprint(inst, sol):
        raise ValueError("certificate belongs to a different instance or itinerary")
    layout = _layout(inst, env.get("groups"), env.get("states"))
    size = sum(8 * math.prod(shape) for _, _, shape in layout)
    try:
        if not isinstance(env.get("prices"), str):
            raise ValueError("missing price data")
        compressed = base64.b64decode(env["prices"], validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, size + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError("cannot decode LP prices") from exc
    if (not decoder.eof or decoder.unused_data or len(raw) != size
            or env.get("prices_sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("LP witness size or digest mismatch")
    arrays = {}
    offset = 0
    for key, dtype, shape in layout:
        arrays[key] = np.frombuffer(raw, dtype=dtype, count=math.prod(shape), offset=offset).reshape(shape)
        offset += arrays[key].nbytes
    result = check_certificate(inst, sol, arrays)
    if _json(result) != _json(env.get("interval")):
        raise ValueError("claimed LP interval differs from independent recomputation")
    return result


def with_fee(inst, site, fee):
    """Change exactly one original site fee, never a local candidate index."""
    if type(site) is not int or not 0 <= site < inst.n_sites:
        raise ValueError("invalid split site")
    if type(fee) not in (int, float) or not math.isfinite(fee) or fee < 0:
        raise ValueError("invalid split fee")
    costs = inst.site_cost.copy()
    costs[site] = fee
    if float(costs[site]) != fee:
        raise ValueError("inexact split fee")
    return replace(inst, site_cost=costs)


def combined_interval(inst, site, root, branches):
    """Combine already verified child intervals. Only y=1 pays a fee difference.

    Floor after subtracting the exact change of the two binary64 fees. The
    incumbent and upper bound always come from the unmodified instance.
    """
    without = branches["0"]["certificate"]["interval"]["lower_int"]
    opened = branches["1"]
    delta = Fraction(opened["fee"]) - Fraction(float(inst.site_cost[site]))
    with_site = opened["certificate"]["interval"]["lower_int"] - math.ceil(delta * SCALE)
    return interval_from_ticks(max(root["lower_int"], min(without, with_site)), root["upper_int"])


def replay(inst: NetInstance, sol: dict) -> dict:
    """Replay the original instance and, if present, both sides of a split."""
    result = _replay_one(inst, sol, sol.get("lp_certificate"))
    proof = sol.get("proof")
    kind = proof.get("kind") if isinstance(proof, dict) else None
    if "lp_split" in sol:
        split = sol["lp_split"]
        if not isinstance(split, dict) or split.get("format") != SPLIT_FORMAT:
            raise ValueError("unsupported split format")
        site, branches = split.get("site"), split.get("branches")
        if not isinstance(branches, dict) or set(branches) != {"0", "1"}:
            raise ValueError("both split choices are required")
        for choice, child in branches.items():
            if not isinstance(child, dict):
                raise ValueError("invalid split branch")
            problem = with_fee(inst, site, child.get("fee"))
            if ((choice == "0" and child["fee"] < inst.site_cost[site]) or
                    (choice == "1" and child["fee"] > inst.site_cost[site])):
                raise ValueError("split fees assigned to wrong choices")
            _replay_one(problem, sol, child.get("certificate"))
        result = combined_interval(inst, site, result, branches)
        if _json(result) != _json(split.get("interval")):
            raise ValueError("incorrect combined LP interval")
    if kind in (KIND, SPLIT_KIND):
        if (kind == SPLIT_KIND) != ("lp_split" in sol):
            raise ValueError("LP proof kind does not match its evidence")
        if (not result["within_1e_9"] or sol.get("status") != "OPTIMAL_TOL"
                or proof.get("finished") is not True):
            raise ValueError("certificate does not prove optimality within tolerance")
        upper = sol.get("upper_bound")
        if not isinstance(upper, (int, float)) or sol.get("lower_bound") != min(upper, result["lower"]):
            raise ValueError("reported lower bound disagrees with LP certificate")
        gap = 100. * (upper - sol["lower_bound"]) / upper if upper else 0.
        if sol.get("gap_percent") != gap:
            raise ValueError("wrong reported LP gap")
        if sol.get("tolerance") != 1e-9 * max(1., abs(upper)):
            raise ValueError("wrong LP tolerance")
    return result
