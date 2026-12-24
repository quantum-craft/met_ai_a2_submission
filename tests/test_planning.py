"""Checks for the daily policy and the two deliberately restricted baselines."""
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from busopt.experiment import scenario, solve_case
from busopt.model import Model
from busopt.network import load_net_instance, save_net_instance
from busopt.planning import check_plan, close_road, direct_route, subset, validate_city
from busopt.solve import build_solution
from busopt.verify import verify_solution

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "cpp" / "build" / ("busopt_cpp.exe" if os.name == "nt" else "busopt_cpp")
needs_cpp = pytest.mark.skipif(not CPP.is_file(), reason="build with cmake -P cpp/build.cmake")


@pytest.fixture(scope="module")
def city():
    return validate_city(load_net_instance(ROOT / "examples" / "city"))


@pytest.fixture(scope="module")
def corridor(city):
    path = direct_route(city)
    ids = np.flatnonzero(np.isin(city.site_arc, path))
    return subset(city, ids[np.linspace(0, len(ids) - 1, 9, dtype=int)], K=2)


def test_no_stops_still_pays_for_bus_and_all_walk_to_A(city, tmp_path):
    inst = scenario(city, k=0)
    save_net_instance(inst, tmp_path)
    loaded = load_net_instance(tmp_path)
    assert loaded.identical(inst)
    assert loaded.options.board_at_A and not loaded.options.walk_to_B_allowed
    sol = build_solution(Model(loaded), [])
    sol["upper_bound"] = sol["cost"]["total"]
    cost = check_plan(loaded, sol)
    assert sol["assignment"] == [-1] * loaded.n_passengers
    assert cost["setup"] == 0 and cost["drive"] > 0 and cost["walk"] > 0
    assert cost["total"] == pytest.approx(loaded.beta_bus * cost["drive"] + loaded.gamma_walk * cost["walk"])


def test_legacy_policy_is_not_accepted_as_a_city(city):
    with pytest.raises(ValueError):
        validate_city(replace(city, k_mode="exact"))
    with pytest.raises(ValueError):
        replace(city, options=replace(city.options, walk_to_B_allowed=True)).validate()
    with pytest.raises(ValueError):
        validate_city(replace(city, options=replace(city.options, board_at_A=False)))
    with pytest.raises(ValueError):
        validate_city(replace(city, walk_end_node=int(city.pax_walk_node[0])))


def test_terrain_charge_and_demand_are_separate(city):
    updated = scenario(city, fixed=900.0, k=5, beta=0.6, gamma=1.5)
    assert np.array_equal(updated.pax_xyz, city.pax_xyz)
    assert np.array_equal(updated.pax_weight, city.pax_weight)
    assert np.all(updated.site_cost >= 900.0) and np.ptp(updated.site_cost) > 0
    j = int(updated.site_cost.argmax())
    arc = city.site_arc[j]
    dx, dy, dz = city.bus_node_xyz[city.arc_head[arc]] - city.bus_node_xyz[city.arc_tail[arc]]
    assert updated.site_cost[j] == round(900 * (1 + 5 * abs(dz) / np.hypot(dx, dy)), 2)
    with pytest.raises(ValueError, match="terrain"):
        validate_city(replace(updated, site_cost=city.site_cost))


def test_closure_blocks_turns_in_both_directions_and_preserves_walking(city):
    original = direct_route(city)
    closed = close_road(city, original[len(original) // 2])
    blocked = set(closed.source["planning"]["closed_arcs"])
    assert len(blocked) == 2 and blocked.intersection(original)
    assert not blocked.intersection(direct_route(closed))
    assert not blocked.intersection(closed.site_arc)
    assert np.array_equal(closed.walk_cost, city.walk_cost)
    assert np.array_equal(closed.pax_xyz, city.pax_xyz)
    sol = build_solution(Model(city), [])
    assert not verify_solution(closed, sol)["ok"]
    with pytest.raises(ValueError, match="terminal"):
        close_road(city, original[0])


def test_unverified_cost_and_farther_boarding_are_rejected(city):
    record = json.loads((ROOT / "results" / "cap_8.json").read_text(encoding="utf-8"))
    inst = close_road(city, record["closed_arcs"][0])
    sol = record["solution"]
    check_plan(inst, sol)
    with pytest.raises(ValueError):
        check_plan(inst, dict(sol, upper_bound=0))
    wrong = dict(sol, assignment=[-1] * inst.n_passengers)
    with pytest.raises(ValueError, match="cheapest"):
        check_plan(inst, wrong)


@needs_cpp
@pytest.mark.parametrize("method", ["stops_first", "route_first", "joint"])
def test_zero_stop_comparison_reprices_every_method(corridor, method):
    inst = scenario(corridor, fixed=1e9)
    sol = solve_case(inst, CPP, 5, 0, method)
    assert sol["sites"] == [] and sol["assignment"] == [-1] * inst.n_passengers
    assert check_plan(inst, sol)["total"] == pytest.approx(Model(inst).parts([])["total"])


@needs_cpp
def test_fixed_route_uses_original_site_indices(city):
    sol = solve_case(city, CPP, 2, 0, "route_first")
    assert sol["sites"] and sol["route_arcs"] == direct_route(city)
    check_plan(city, sol)


@needs_cpp
def test_zero_cap_supported_in_cpp(corridor):
    inst = scenario(corridor, k=0)
    sol = solve_case(inst, CPP, 2, 0)
    assert sol["sites"] == [] and sol["assignment"] == [-1] * inst.n_passengers


def test_zero_cap_precheck_and_forced_lp(corridor):
    from busopt.network import check_net_feasibility
    from busopt.solve import solve
    inst = scenario(corridor, k=0)
    sol = solve(inst, time_budget=2, lp="on", max_iters=2)
    assert sol["sites"] == []
    check_plan(inst, sol)
    # Even if paid sites are nearby, they cannot help at K=0.
    isolated = replace(inst, options=replace(inst.options, board_at_A=False))
    assert not check_net_feasibility(isolated).ok
