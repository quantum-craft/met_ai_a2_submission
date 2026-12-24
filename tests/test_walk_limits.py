"""Regression corpus for walking-limit boundary cases."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from busopt import fixtures
from busopt.model import Model
from busopt.network import ARRAYS, NetInstance, NetOptions, check_net_feasibility
from busopt.solve import solve
from busopt.verify import verify_solution


BAD = json.loads((Path(__file__).parent / "data/walk_limits.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(BAD))
def test_saved_boundary_case(name):
    assert len(BAD) == 32
    data = BAD[name]["instance"].copy()
    for key, (dtype, _) in ARRAYS.items():
        data[key] = np.asarray(data[key], dtype=dtype)
    data["options"] = NetOptions(**data["options"])
    inst = NetInstance(**data).validate()
    best = BAD[name]["best"]
    for opts in ({}, dict(exact_work=0, lp="on", max_iters=60, proof_time=4)):
        sol = solve(inst, time_budget=30, **opts)
        if best is None:
            assert sol["status"] in ("INFEASIBLE", "UNKNOWN") and "upper_bound" not in sol
        else:
            assert verify_solution(inst, sol)["ok"]
            assert sol["upper_bound"] == pytest.approx(best, rel=1e-9)
            assert sol["lower_bound"] <= best * (1 + 1e-9)


@pytest.mark.parametrize("direct", [False, True])
def test_access_at_limit_and_one_subnormal_beyond(direct):
    inst = fixtures.hand_net()
    inst.pax_walk_node[:] = 4
    inst.pax_access_cost[:] = 0.
    inst.pax_weight[0] = 0.
    inst.walk_cost[6] = 0.
    inst.options = replace(inst.options, walk_to_B_allowed=direct, walk_limit=50.)
    inst.validate()
    assert check_net_feasibility(inst).status == "OK"
    sol = solve(inst)
    assert verify_solution(inst, sol)["ok"]
    assert Model(inst).C[0, 0] == 50.
    if direct:
        assert Model(inst).c0[0] == 50.
    inst.pax_access_cost[0] = np.nextafter(0., 1.)
    assert check_net_feasibility(inst).status == "INFEASIBLE"
    m = Model(inst)
    assert np.isinf(m.C[0, 0]) and np.isinf(m.c0[0])
    assert not verify_solution(inst, sol)["ok"]


@pytest.mark.parametrize("cap,rounds,reason", [(100, 100, "round limit"), (None, 101, "time limit")])
def test_deadline_or_explicit_round_cap(monkeypatch, cap, rounds, reason):
    """Supply a persistently violated row, with one synthetic second per round."""
    import highspy
    from busopt import route_lp
    from busopt.bounds import price_bound
    from busopt.search import Search

    m = Model(fixtures.hand_net())
    total, order, _ = Search(m, 0).ils(0., max_iters=0)
    prices = price_bound(m, total)[1]["h"]
    clock = SimpleNamespace(now=0.)
    clock.perf_counter = lambda: clock.now
    original = highspy.Highs.getSolution

    def solution(h):
        result = original(h)
        col = list(result.col_value)
        col[-1] = -1.  # make the last passenger violate even a zero-price cut
        return SimpleNamespace(row_dual=result.row_dual, col_value=col)

    def separate(src, u, v, x, y, site, c, cap, n, deadline):
        clock.now += .5
        return np.zeros((len(c), n))

    monkeypatch.setattr(highspy.Highs, "getSolution", solution)
    monkeypatch.setattr(route_lp, "time", clock)
    monkeypatch.setattr(route_lp, "_prices", separate)
    kwargs = {} if cap is None else {"max_rounds": cap}
    _, info = route_lp.route_witness(m, order, prices, deadline=101., **kwargs)
    assert info["stop"] == reason and info["rounds"] == rounds
    assert info["round100"]["seconds"] == 99.
