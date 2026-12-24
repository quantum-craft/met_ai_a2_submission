"""End-to-end regression and proof tests for the solver."""
import copy
import json
import time

import numpy as np
import pytest

from busopt import NetOptions, fixtures, save_net_instance
from busopt import solve as pipeline
from busopt.bounds import price_bound
from busopt.cli import main
from busopt.lp_proof import KIND
from busopt.model import Model
from busopt.route_lp import route_witness
from busopt.solve import load_solution, save_solution, solve
from busopt.verify import verify_solution


def counterexample():
    a = fixtures.hand_net()
    a.K, a.beta_bus = 2, 1.0
    a.options = NetOptions(walk_to_B_allowed=False)
    a.site_arc = np.array([0, 4, 5, 6, 2], np.int32)
    a.site_cost = np.array([8., 1., 20., 16., 32.])
    a.site_walk_node = np.arange(5, dtype=np.int32)
    a.site_xyz = np.zeros((5, 3))
    a.walk_node_xyz = np.zeros((10, 3))
    a.walk_end_node = 9
    a.pax_walk_node = np.arange(5, 9, dtype=np.int32)
    a.pax_weight = np.array([1., 1., 1., 0.])
    a.pax_xyz = np.zeros((4, 3))
    a.pax_access_cost = np.zeros(4)
    # Each of passengers 0..2 can reach all five stops. Passenger 3 can only reach 0 and 1.
    a.walk_tail = np.repeat(a.pax_walk_node, 5)[:17]
    a.walk_head = np.tile(a.site_walk_node, 4)[:17]
    a.walk_cost = np.array([90, 10, 70, 10, 30, 80, 60, 90, 100, 10, 60, 60, 20, 30, 100, 1, 1], float)
    return a.validate()


def test_unreachable_free_passenger_cannot_justify_false_proof():
    a = counterexample()
    known = {"sites": [0, 4], "route_arcs": [0, 2], "assignment": [4, 4, 0, 0]}
    assert verify_solution(a, known)["cost"]["total"] == 160
    for lp in ("auto", "off", "on"):
        sol = solve(a, exact_work=0, max_iters=0, proof_time=2, seed=1, lp=lp)
        assert sol["status"] == "OPTIMAL_TOL" and sol["upper_bound"] == 160
        assert sol["lower_bound"] <= 160
        assert verify_solution(a, sol)["ok"]


def test_unreachable_zero_weight_and_exhausted_enumeration():
    inst = fixtures.hand_net()
    inst.options = NetOptions(walk_limit=110)
    inst.pax_weight[0] = 0
    assert solve(inst)["upper_bound"] == 490.
    inst.options = NetOptions(walk_limit=60)
    sol = solve(inst)
    assert sol["status"] == "INFEASIBLE" and sol["proof"]["enumerated"]
    skipped = solve(inst, max_iters=0, exact_work=0)
    assert skipped["status"] == "UNKNOWN"


def test_disallowed_zero_stop_option_is_json_safe(tmp_path):
    inst = fixtures.hand_net()
    inst.k_mode = "at_most"
    inst.options = NetOptions(walk_to_B_allowed=False)
    sol = solve(inst)
    save_solution(sol, tmp_path / "answer.json")
    assert load_solution(tmp_path / "answer.json")["upper_bound"] == 492
    assert sol["price_bound"]["by_number_of_stops"]["0"] is None


def test_zero_objective_checkpoint_and_free_walk(tmp_path):
    inst = fixtures.hand_net()
    inst.options = NetOptions(walk_to_B_allowed=False)
    inst.gamma_walk = 0.
    with np.errstate(invalid="raise"):
        assert solve(inst)["upper_bound"] == 70
        inst.beta_bus = 0.
        inst.site_cost[:] = 0
        name = tmp_path / "partial.json"
        assert solve(inst, checkpoint=name)["gap_percent"] == 0
        assert load_solution(name)["gap_percent"] == 0


def test_at_most_with_no_candidates():
    inst = fixtures.hand_net()
    inst.k_mode = "at_most"
    inst.site_arc = np.array([1, 3], np.int32)
    for name in ("site_walk_node", "site_cost", "site_xyz"):
        setattr(inst, name, getattr(inst, name)[:2])
    sol = solve(inst)
    assert sol["sites"] == [] and sol["assignment"] == [-1, -1, -1]
    assert verify_solution(inst, sol)["ok"]


def test_failed_improvement_invalidates_all_tree_pruning(monkeypatch):
    def bad(*_args):
        return 10., [0], dict(finished=True, nodes=3, leaves=1, lower_bound=10.)
    monkeypatch.setattr(pipeline, "price_bound", lambda *_args: (50., {}))
    monkeypatch.setattr(pipeline, "group_search", bad)
    sol = solve(fixtures.hand_net(), max_iters=0, exact_work=0, proof_time=1.)
    assert sol["status"] == "FEASIBLE" and "proof" not in sol
    assert sol["upper_bound"] == 492. and sol["lower_bound"] == 50.
    assert sol["proof_attempt"]["rejected"]


def test_expired_lp_never_returns_an_objective_as_proof():
    m = Model(fixtures.hand_net())
    h = price_bound(m, 492.)[1]["h"]
    witness, note = route_witness(m, [1], h, time.perf_counter()-1)
    assert witness is None and note["rounds"] == 0


def test_extreme_cost_is_not_infeasibility():
    a = fixtures.hand_net()
    a.beta_bus = 1e308
    result = solve(a)
    assert result["status"] == "UNKNOWN" and "overflow" in result["reasons"][0]


def test_forcing_lp_without_an_incumbent_can_still_enumerate():
    a = fixtures.hand_net()
    a.K = 2
    a.site_arc[:] = [0, 4, 5]
    a.site_cost[:] = 1
    a.site_walk_node[:] = [4, 5, 6]
    a.options = NetOptions(walk_to_B_allowed=False)
    a.walk_node_xyz = np.zeros((8, 3))
    a.walk_end_node = 7
    a.pax_walk_node = np.arange(4, dtype=np.int32)
    a.pax_access_cost = np.zeros(4)
    a.pax_weight = np.ones(4)
    a.pax_xyz = np.zeros((4, 3))
    a.walk_tail = np.array([0, 0, 1, 1, 2, 3], np.int32)
    a.walk_head = np.array([4, 5, 4, 6, 5, 6], np.int32)
    a.walk_cost = np.ones(6)
    sol = solve(a, seed=1, max_iters=0, lp="on")
    assert sol["status"] == "OPTIMAL_TOL" and sol["upper_bound"] == 108
    assert sol["sites"] == [1, 2]


@pytest.mark.parametrize("kind", ["absent", "corrupt", "untrusted_status"])
def test_failed_lp_falls_back_to_group_search(monkeypatch, kind):
    def propose(*_args, **_kwargs):
        if kind == "absent":
            raise ImportError("no highspy")
        if kind == "untrusted_status":
            return None, {"objective": 1e8}
        return {"pf": np.zeros((1, 2))}, {"objective": 1e8}
    monkeypatch.setattr(pipeline, "route_witness", propose)
    a = fixtures.town_net()[0]
    sol = solve(a, lp="on", max_iters=0)
    assert sol["proof"]["kind"] == "group search" and "lp_certificate" not in sol
    assert sol["upper_bound"] == pytest.approx(solve(a, max_iters=0)["upper_bound"])


@pytest.fixture(scope="module")
def certified():
    inst = fixtures.town_net()[0]
    sol = solve(inst, max_iters=10, lp="on")
    assert sol["proof"]["kind"] == KIND
    return inst, sol


def test_lp_bound_closes_original_price_gap(certified):
    inst, sol = certified
    assert sol["lower_bound"] > sol["price_bound"]["value"]
    check = verify_solution(inst, json.loads(json.dumps(sol, allow_nan=False)))
    assert check["ok"] and check["certificate"]["within_1e_9"]


@pytest.mark.parametrize("damage", ["lower", "missing", "interval", "prices", "data", "tolerance", "size",
                                    "gap", "upper", "unfinished"])
def test_tampering_is_rejected(certified, damage):
    inst, sol = copy.deepcopy(certified)
    env = sol["lp_certificate"]
    if damage == "missing":
        del sol["lp_certificate"]
    elif damage == "interval":
        env["interval"]["lower_int"] += 1
    elif damage == "prices":
        env["prices"] = env["prices"][:-8]
    elif damage == "size":
        env["states"] = 10**20
    elif damage == "lower":
        sol["lower_bound"] -= 10
    elif damage == "tolerance":
        sol["tolerance"] = 100
    elif damage == "gap":
        sol["gap_percent"] += 1
    elif damage == "upper":
        # A discrepancy below the normal route verification tolerance is
        # still inconsistent with the solver's reported LP result.
        upper = sol["upper_bound"] = sol["upper_bound"] * (1. + 1e-10)
        sol["gap_percent"] = 100. * (upper - sol["lower_bound"]) / upper
        sol["tolerance"] = 1e-9 * max(1., upper)
    elif damage == "unfinished":
        sol["proof"]["finished"] = False
    else:
        # Change only an unselected site. The route still has the same cost.
        j = next(j for j in range(inst.n_sites) if j not in sol["sites"])
        inst.site_cost[j] += 1
    assert not verify_solution(inst, sol)["ok"]


def test_cli_can_require_replayed_proof(tmp_path):
    a = fixtures.hand_net()
    root, out = str(tmp_path / "input"), str(tmp_path / "answer.json")
    save_net_instance(a, root)
    cmd = ["solve", root, "--iters", "0", "--out", out, "--lp"]
    verify = ["verify", root, out, "--require-certificate"]
    assert main(cmd + ["on"]) == 0
    assert main(verify) == 0
    assert main(cmd + ["off"]) == 0
    assert main(verify) == 4
    assert main(verify[:-1]) == 0
