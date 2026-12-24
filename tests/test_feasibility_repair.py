"""Reproduce missed feasible routes with enumeration disabled. Exercise both proof paths."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from busopt import fixtures, load_net_instance
from busopt.bounds import brute_force
from busopt.model import Model
from busopt.network import longest_site_chain
from busopt.search import Search
from busopt.solve import solve
from busopt.verify import verify_solution


COVERAGE = Path(__file__).parent / "data" / "coverage"
CASES = {
    "u_zone_s26_K2": 8383,
    "u_zone_s27_K3": 4160,
    "u_zone_s35_K3": 9865,
    "walk_limit_s2_K2": 4062,
    "walk_limit_s13_K2": 4814,
    "walk_limit_s20_K2": 3490,
    "walk_limit_s28_K2": 4153,
}


@pytest.mark.parametrize("name,ref", CASES.items())
@pytest.mark.parametrize("lp", ["on", "off"])
def test_saved_non_enumeration_misses(name, ref, lp):
    inst = load_net_instance(COVERAGE / name)
    seed = int(name.split("_s")[-1].split("_")[0])
    old = Search(Model(inst), seed).ils(0, 60, starts=("greedy", "random"))
    assert old[1] is None
    sol = solve(inst, time_budget=30, seed=seed, max_iters=60, lp=lp, proof_time=4, exact_work=0)
    assert sol["search"]["history"][0][2] == "repair"
    assert sol["status"] == "OPTIMAL_TOL" and sol["proof"]["kind"] != "enumeration"
    assert sol["upper_bound"] == ref and sol["lower_bound"] <= ref
    assert ("lp_certificate" in sol) == (lp == "on")
    assert verify_solution(inst, sol)["ok"]


def test_chain_ids_are_legal_and_in_service_order():
    for name in CASES:
        m = Model(load_net_instance(COVERAGE / name))
        chain = longest_site_chain(m.inst)
        assert len(chain) == len(set(chain)) >= m.K
        idx = np.searchsorted(m.sites, chain)
        assert np.array_equal(m.sites[idx], chain)
        assert np.isfinite(m.order_cost(idx.tolist()))


def test_bounded_cover_and_no_false_infeasibility():
    inst = load_net_instance(COVERAGE / "walk_limit_s13_K2")
    inst.pax_weight[:] = 0
    s = Search(Model(inst))
    assert s.repair_start(node_limit=0) == (np.inf, [])
    assert s.repair_start(deadline=0) == (np.inf, [])
    cost, order = s.repair_start()
    assert np.isfinite(cost) and np.isfinite(s.m.walk_per_passenger(order)).all()
    inst.K = 1
    assert solve(inst, exact_work=0, lp="off", max_iters=1)["status"] == "UNKNOWN"


@pytest.mark.parametrize("mode", ["exact", "at_most"])
@pytest.mark.parametrize("limit", [None, 60., 110., 155.])
def test_lp_with_optional_sites_and_limits(mode, limit):
    inst = fixtures.hand_net()
    inst.K = 2
    inst.options = replace(inst.options, walk_limit=limit)
    inst.k_mode = mode
    ref = brute_force(Model(inst))[0]
    sol = solve(inst, lp="on", max_iters=0, proof_time=3., exact_work=0)
    assert sol["upper_bound"] == ref
    assert sol["lp_certificate"]["interval"]["lower"] <= ref
    assert verify_solution(inst, sol)["ok"]


def test_optional_empty_route_with_more_slots_than_sites():
    inst = fixtures.hand_net()
    inst.K, inst.k_mode = 9, "at_most"
    inst.site_cost[:] = 1e5
    sol = solve(inst, lp="on", max_iters=0, exact_work=0, proof_time=3.)
    assert not sol["sites"] and sol["assignment"] == [-1] * inst.n_passengers
    assert sol["lp_certificate"]["interval"]["within_1e_9"]
    assert verify_solution(inst, sol)["ok"]


def test_medium_auto_price_certificate_and_legacy_fallback():
    inst = fixtures.town_net()[0]
    m = Model(inst)
    assert 50 <= m.S < 1000
    ref = solve(inst, lp="off", exact_work=0, max_iters=10, proof_time=5)
    sol = solve(inst, exact_work=0, max_iters=10, proof_time=5)
    assert ref["proof"]["kind"] == "group search"
    assert "lp_certificate" in sol and sol["upper_bound"] == ref["upper_bound"]
    assert verify_solution(inst, sol)["ok"]
