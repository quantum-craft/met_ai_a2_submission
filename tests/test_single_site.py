"""Production branch path, including both price checks and failure recovery."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest

from busopt import solve as pipeline, save_net_instance
from busopt.bounds import brute_force, price_bound
from busopt.cli import main
from busopt.lp_proof import SPLIT_KIND, combined_interval
from busopt.certificate import SCALE
from busopt.model import Model
from busopt.network import ARRAYS, NetInstance, NetOptions
from busopt.route_lp import Reprice
from busopt.verify import verify_solution


@pytest.fixture
def example(monkeypatch):
    # Stored copy of the small grid plain_s51_K3. Exercise the large-case
    # schedule here so the entire proof can be compared with enumeration.
    data = json.loads((Path(__file__).parent / "data/branch.json").read_text())
    for name, (dtype, _) in ARRAYS.items():
        data[name] = np.asarray(data[name], dtype=dtype)
    data["options"] = NetOptions(**data["options"])
    monkeypatch.setattr(pipeline, "_AUTO_LP_SITES", 1)
    return NetInstance(**data).validate()


def solve(inst):
    return pipeline.solve(inst, time_budget=10, proof_time=5, exact_work=0, max_iters=0)


def test_split_and_replay_without_solver(example, tmp_path, monkeypatch):
    sol = solve(example)
    assert sol["proof"]["kind"] == SPLIT_KIND
    assert not sol["lp_certificate"]["interval"]["within_1e_9"]
    assert sol["lp_split"]["interval"]["within_1e_9"]
    assert sol["lower_bound"] <= brute_force(Model(example))[0] == sol["upper_bound"] == 3258
    save_net_instance(example, str(tmp_path / "case"))
    pipeline.save_solution(sol, tmp_path / "sol.json")
    monkeypatch.setitem(__import__("sys").modules, "highspy", None)
    assert main(["verify", str(tmp_path / "case"), str(tmp_path / "sol.json"), "--require-certificate"]) == 0


@pytest.mark.parametrize("damage", ["split", "side", "swap", "site", "fee", "negative", "prices",
                                    "root", "child", "combined", "claimed", "type", "route"])
def test_reject_corrupt_split(example, damage):
    sol = solve(example)
    split = sol["lp_split"]
    sides = split["branches"]
    if damage == "split":
        del sol["lp_split"]
    elif damage == "side":
        del sides["0"]
    elif damage == "swap":
        sides["0"], sides["1"] = sides["1"], sides["0"]
    elif damage == "site":
        split["site"] = True
    elif damage == "fee":
        sides["0"]["fee"] += 1.
    elif damage == "negative":
        sides["1"]["fee"] = -1.
    elif damage == "prices":
        sides["1"]["certificate"]["prices"] = "AAAA"
    elif damage == "root":
        del sol["lp_certificate"]
    elif damage == "child":
        sides["0"]["certificate"]["interval"]["lower_int"] += 1
    elif damage == "combined":
        split["interval"]["lower_int"] += 1
    elif damage == "claimed":
        sol["lower_bound"] -= 1
    elif damage == "type":
        sol["proof"]["kind"] = pipeline.KIND
    else:
        sol["route_arcs"].pop()
    assert not verify_solution(example, sol)["ok"]


@pytest.mark.parametrize("failure", ["first", "second", "bad_prices", "deadline"])
def test_child_failure_keeps_root_and_fallback(example, monkeypatch, failure):
    real = Reprice.propose
    clock = SimpleNamespace(offset=0.)
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(perf_counter=lambda: time.perf_counter()+clock.offset))
    calls = []

    def propose(self, fee, deadline):
        calls.append(fee)
        if failure == "first" or (failure == "second" and len(calls) == 2):
            raise RuntimeError("interrupted")
        w = real(self, fee, deadline)
        if failure == "deadline":
            clock.offset += 7.
        if failure == "bad_prices":
            w["phi"][0] = np.nan
        return w

    monkeypatch.setattr(Reprice, "propose", propose)
    sol = solve(example)
    assert len(calls) == (2 if failure == "second" else 1)
    assert "lp_split" not in sol and "rejected" in sol["lp"]["split"]
    assert verify_solution(example, sol)["certificate"]["lower"] == pytest.approx(3249.2)
    if failure != "deadline":
        assert sol["proof"]["kind"] == "group search"


def test_split_rebind_rechecks_both_sides(example, monkeypatch):
    m = Model(example)
    ref = solve(example)
    order = np.searchsorted(m.sites, ref["sites"]).tolist()
    state = pipeline._RouteProof(m)
    state.attempt(ref, order, price_bound(m, ref["upper_bound"])[1]["h"], time.perf_counter()+5)
    assert state.closed and state.split
    previous = deepcopy(state.split)
    different = pipeline.build_solution(m, order[::-1])
    state.rebind(different)
    assert state.split and not state.closed
    out = {}
    state.export(out)
    assert verify_solution(example, {**different, **out})["ok"]
    assert not verify_solution(example, {**different, **out, "lp_split": previous})["ok"]
    state.child_prices["1"]["phi"][0] = np.nan
    state.rebind(ref)
    assert not state.closed and state.split is None and state.lower == pytest.approx(3249.2)


def test_fee_difference_rounds_down_after_subtraction():
    inst = SimpleNamespace(site_cost=[0.])
    root = dict(lower_int=0, upper_int=2*SCALE)
    # A positive sub-tick fee requires subtracting one full tick.
    child = dict(interval=dict(lower_int=SCALE))
    sides = {"0": dict(certificate=child), "1": dict(certificate=child, fee=0.5/SCALE)}
    assert combined_interval(inst, 0, root, sides)["lower_int"] == SCALE-1
