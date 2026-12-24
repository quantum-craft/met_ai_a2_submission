"""Independent route, claim and fixed-point safety checks."""

import numpy as np
import pytest

from busopt import NetOptions, fixtures
from busopt.fixedpoint import quantise
from busopt.verify import verify_solution


def test_serve_on_second_pass():
    inst = fixtures.hand_net()
    inst.K = 2
    inst.site_arc[0] = 4
    inst.turn_arc[-2:] = [2, 4]  # after the loop, either finish or take another lap
    inst.validate()
    sol = {"sites": [2, 0], "route_arcs": [0, 4, 5, 6, 4, 5, 6, 2], "assignment": [0, 2, 2]}
    assert verify_solution(inst, sol)["ok"]
    once = dict(sol, route_arcs=[0, 4, 5, 6, 2])
    assert "declared order" in " ".join(verify_solution(inst, once)["errors"])
    assert verify_solution(inst, dict(once, sites=[0, 2]))["ok"]


@pytest.mark.parametrize("change", [
    {"sites": [False]}, {"assignment": [False, 0, 0]}, {"route_arcs": [False, 2]},
    {"cost": [600]}, {"cost": {"total": "600"}}, {"cost": {"walk": float("nan")}},
    {"cost": {"drive": None}}, {"upper_bound": 601}, {"upper_bound": 0},
    {"upper_bound": None}, {"upper_bound": True}, {"upper_bound": float("inf")},
    {"upper_bound": 10**400},
])
def test_invalid_claims_are_rejected(change):
    inst = fixtures.hand_net()
    sol = {"sites": [0], "route_arcs": [0, 2], "assignment": [0, 0, 0]}
    report = verify_solution(inst, dict(sol, **change))
    assert not report["ok"] and report["errors"]


def test_fixed_point_claims_are_exact():
    inst = fixtures.hand_net()
    inst.options = NetOptions(trips_per_period=3)
    q, unit = quantise(inst, np.int64(10**6))
    total = (30 + 3 * (2 * 20 + 530)) * unit
    sol = {"sites": [0], "route_arcs": [0, 2], "assignment": [0, 0, 0], "upper_bound": total}
    assert verify_solution(q, sol)["ok"]
    assert not verify_solution(q, dict(sol, upper_bound=total + 1))["ok"]
    assert not verify_solution(q, dict(sol, cost={"total": total - 1}))["ok"]


@pytest.mark.parametrize("scale", [0, -1, False, True, 1.5, "1", pytest.param(10**400, id="overflow")])
def test_invalid_scale(scale):
    inst = fixtures.hand_net()
    with pytest.raises(ValueError):
        quantise(inst, scale)
    with pytest.raises(ValueError):
        quantise(inst, 1, scale)


def test_quantisation_checks_all_legs_and_trip_multipliers():
    inst = fixtures.hand_net()
    inst.K = 2
    inst.arc_cost[0] = 2.0**51
    # One copy fits even after applying beta=2, but three legs can reuse arcs.
    with pytest.raises(ValueError, match="exact"):
        quantise(inst, 1, 1)
    inst = fixtures.hand_net()
    inst.options = NetOptions(trips_per_period=2**40)
    with pytest.raises(ValueError, match="exact"):
        quantise(inst, 1)


@pytest.mark.parametrize("name", ["arc_cost", "turn_cost", "walk_cost", "pax_weight", "pax_access_cost"])
def test_zero_coefficients_still_require_exact_intermediate_costs(name):
    inst = fixtures.hand_net()
    inst.beta_bus = inst.gamma_walk = 0.
    getattr(inst, name)[0] = 2.0**53
    with pytest.raises(ValueError, match="exact"):
        quantise(inst, 1, 1)


def test_quantisation_overflow_is_a_value_error():
    inst = fixtures.hand_net()
    inst.arc_cost[0] = 1e308
    with pytest.raises(ValueError, match="overflow"):
        quantise(inst, 1000)
    inst = fixtures.hand_net()
    inst.beta_bus = 1e308
    with pytest.raises(ValueError, match="overflow"):
        quantise(inst, 1000)
