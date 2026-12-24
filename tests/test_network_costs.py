"""Network problem: metric layer, evaluation, search, bounds, exact answers, independent verification."""
import copy
import itertools
import os

import numpy as np
import pytest

from busopt import AbstractParams, NetOptions, WorldParams, abstract, fixtures, generate_world, save_net_instance
from busopt.bounds import _prefix_smallest, branch_and_bound, brute_force, group_search, price_bound, simple_bound
from busopt.cli import main as cli_main
from busopt.model import Model
from busopt.search import Search
from busopt.solve import build_solution, load_solution, solve
from busopt.verify import verify_solution
from test_network_io import total_cost  # independent brute-force evaluator


@pytest.fixture(scope="module")
def town():
    return fixtures.town_net()[0]


@pytest.fixture(scope="module")
def model(town):
    return Model(town)


# ---------------------------------------------------------------- metric layer and evaluation
def test_model_agrees_with_the_independent_evaluator(town, model):
    rng = np.random.default_rng(0)
    for k in (1, 2, 3):
        for _ in range(6):
            stops = [int(v) for v in rng.choice(model.S, size=k, replace=False)]
            total, order, parts = model.evaluate(stops)
            ref_total, ref_drive = total_cost(town, [int(model.sites[s]) for s in stops])
            assert np.isclose(total, ref_total, rtol=1e-12) and np.isclose(parts["drive"], ref_drive, rtol=1e-12)
            assert sorted(order) == sorted(stops)


def test_driving_is_directed_and_includes_turns(model):
    a, b = 3, 40
    assert model.drive_from(a)[b] == model.drive_to(b)[a]
    assert model.drive_from(a)[b] != model.drive_from(b)[a]
    assert model.direct <= (model.d0 + model.dT).min() + 1e-9          # serving any site is never cheaper than none


def test_held_karp_matches_all_permutations(model):
    rng = np.random.default_rng(1)
    for k in (2, 4, 5, 6):
        stops = [int(v) for v in rng.choice(model.S, size=k, replace=False)]
        cost, order = model.best_order(stops)
        brute = min(model.order_cost(list(p)) for p in itertools.permutations(stops))
        assert np.isclose(cost, brute, rtol=1e-12) and np.isclose(model.order_cost(order), cost, rtol=1e-12)


def test_scan_is_exact_for_what_it_claims(model):
    search, rng = Search(model), np.random.default_rng(2)
    rest = [int(v) for v in rng.choice(model.S, size=2, replace=False)]
    _c, rest = model.best_order(rest)
    totals, slot = search.scan(rest)
    assert np.isinf(totals[rest]).all()
    for x in rng.choice(model.S, size=25, replace=False):
        x = int(x)
        if x in rest:
            continue
        by_slot = [model.parts(rest[:p] + [x] + rest[p:])["total"] for p in range(len(rest) + 1)]
        assert np.isclose(totals[x], min(by_slot), rtol=1e-12) and int(np.argmin(by_slot)) == slot[x]
        assert model.evaluate(rest + [x])[0] <= totals[x] * (1 + 1e-12)   # re-ordering can only help


def test_route_is_a_legal_drive_with_the_claimed_cost(town, model):
    order = model.evaluate([5, 60, 100])[1]
    sol = build_solution(model, order)
    report = verify_solution(town, sol)
    assert report["ok"], report["errors"]
    assert np.isclose(report["cost"]["drive"], model.order_cost(order), rtol=1e-12)


# ---------------------------------------------------------------- answers
def test_hand_network_is_solved_and_proved():
    exp = fixtures.HAND_NET_EXPECTED["total"]
    inst = fixtures.hand_net()
    sol = solve(inst)
    assert sol["status"] == "OPTIMAL_TOL" and sol["sites"] == [2] and sol["verified"]
    assert sol["upper_bound"] == exp["beta=2"]["s2"] == sol["lower_bound"] and sol["route_arcs"] == [0, 4, 5, 6, 2]
    assert sol["assignment"] == [2, 2, 2]
    inst.beta_bus = 10.0
    sol = solve(inst)
    assert sol["sites"] == [0] and sol["upper_bound"] == exp["beta=10"]["s0"] and sol["assignment"] == [0, 0, 0]
    inst.beta_bus, inst.K = 2.0, 2
    sol = solve(inst)
    assert sol["sites"] == [0, 2] and sol["upper_bound"] == exp["beta=2"]["s0+s2"]
    inst.K = 3
    assert solve(inst)["status"] == "INFEASIBLE"
    inst.K = 0
    assert solve(inst)["status"] == "INVALID_INPUT"


def test_at_most_k_can_use_fewer_stops():
    inst = fixtures.hand_net()
    inst.K, inst.k_mode = 2, "at_most"
    inst.site_cost = np.array([30.0, 5.0, 400.0])               # the loop stop is now too dear to be worth it
    sol = solve(inst)
    options = {(): total_cost(inst, ())[0], (0,): total_cost(inst, (0,))[0], (2,): total_cost(inst, (2,))[0],
               (0, 2): total_cost(inst, (0, 2))[0]}
    assert sol["status"] == "OPTIMAL_TOL" and sol["upper_bound"] == min(options.values())
    assert tuple(sorted(sol["sites"])) == min(options, key=options.get) == (0,)


@pytest.mark.parametrize("factor,k", [(1.0, 2), (6.0, 3), (25.0, 3), (400.0, 2)])
def test_at_most_k_is_proved_without_enumeration(town, factor, k):
    inst = copy.copy(town)
    inst.K, inst.k_mode, inst.site_cost = k, "at_most", town.site_cost * factor
    reference = solve(inst, max_iters=10)                               # by enumeration of every size
    assert reference["proof"]["kind"] == "enumeration"
    sol = solve(inst, max_iters=10, exact_work=1.0, proof_time=120.0, lp="off")  # exercise the group proof
    assert sol["status"] == "OPTIMAL_TOL" and sol["proof"]["kind"] == "group search" and sol["verified"]
    assert np.isclose(sol["upper_bound"], reference["upper_bound"], rtol=1e-9)
    assert len(sol["sites"]) == len(reference["sites"]) <= k
    assert sol["lower_bound"] <= sol["upper_bound"] and sol["upper_bound"] - sol["lower_bound"] <= 2 * sol["tolerance"]
    unproved = solve(inst, max_iters=10, exact_work=1.0, proof_time=0.0)
    assert unproved["status"] == "FEASIBLE" and unproved["lower_bound"] <= reference["upper_bound"] * (1 + 1e-9)


def test_search_finds_the_proven_optimum_of_the_small_town(town, model):
    exact, order, info = brute_force(model)
    assert info["sets"] == 287980 and np.isclose(model.evaluate(order)[0], exact, rtol=1e-12)
    found, found_order, stats = Search(model, seed=0).ils(0.0, max_iters=20)
    assert found >= exact * (1 - 1e-12), "a search result below the proven optimum means a wrong cost"
    assert np.isclose(found, exact, rtol=1e-9) and sorted(found_order) == sorted(order)
    again = Search(Model(town), seed=0).ils(0.0, max_iters=20)
    assert again[0] == found and again[1] == found_order      # same seed, same answer


def test_bounds_are_valid_and_ordered(town, model):
    exact = brute_force(model)[0]
    low, info = price_bound(model, exact)
    assert simple_bound(model) <= low <= exact * (1 + 1e-9)
    assert (exact - low) / exact < 0.02, "the price bound is within 2% on this problem"
    no_b = copy.copy(town)
    no_b.options = NetOptions(walk_to_B_allowed=False)
    m2 = Model(no_b)
    exact2 = brute_force(m2)[0]
    assert exact2 >= exact and price_bound(m2, exact2)[0] <= exact2 * (1 + 1e-9)
    weak = price_bound(model, exact * 3)[0]                    # a poor upper bound may weaken it, never break it
    assert weak <= exact * (1 + 1e-9)


@pytest.mark.parametrize("world_seed,seed,k", [(1, 2, 2), (2, 1, 3), (5, 3, 2), (8, 1, 3), (4, 7, 2)])
def test_search_and_bound_against_enumeration_on_other_towns(world_seed, seed, k):
    world = generate_world(WorldParams(seed=world_seed, size_m=1200.0))
    inst, _ = abstract(world, AbstractParams(seed=seed, n_passengers=30, n_origins=10, K=k))
    model = Model(inst)
    exact, _order, _info = brute_force(model)
    found, found_order, _stats = Search(model, seed=0).ils(0.0, max_iters=30)
    assert exact * (1 - 1e-12) <= found <= exact * 1.01
    assert price_bound(model, found)[0] <= exact * (1 + 1e-9)
    # both exact searches prove the same optimum, also when they start from a poor incumbent
    rng = np.random.default_rng(0)
    poor = [int(v) for v in rng.choice(model.S, size=k, replace=False)]
    poor_total, poor_order, _ = model.evaluate(poor)
    for prove in (group_search, branch_and_bound):
        total, _order, info = prove(model, found, found_order)
        assert info["finished"] and np.isclose(total, exact, rtol=1e-9)
        total, order, info = prove(model, poor_total, poor_order)
        assert info["finished"] and np.isclose(total, exact, rtol=1e-9)
        assert np.isclose(model.evaluate(order)[0], exact, rtol=1e-9)
    # stopped at once, the group search still reports a valid bound
    total, _order, info = group_search(model, poor_total, poor_order, time_limit=0.0)
    assert not info["finished"] and info["lower_bound"] <= exact * (1 + 1e-9) and total == poor_total


def test_prefix_sums_of_the_smallest_values():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, k = int(rng.integers(1, 40)), int(rng.integers(0, 6))
        p = rng.normal(size=n).round(1)                         # rounded: ties are common
        want = np.array([np.sort(p[:z])[:k].sum() if z >= k else np.inf for z in range(n)])
        assert np.allclose(_prefix_smallest(p, k), want)


def test_group_search_with_one_stop_and_without_walking_to_b(town):
    for k, walk_to_b in ((1, True), (2, False), (3, False)):
        inst = copy.copy(town)
        inst.K, inst.options = k, NetOptions(walk_to_B_allowed=walk_to_b)
        m = Model(inst)
        exact = brute_force(m)[0]
        start = m.evaluate(list(range(k)))
        total, order, info = group_search(m, start[0], start[1])
        assert info["finished"] and np.isclose(total, exact, rtol=1e-9)
        assert abs(info["lower_bound"] - exact) <= 2e-9 * exact


def test_solve_proves_by_exact_search_when_enumeration_is_too_large(town):
    sol = solve(town, max_iters=10, exact_work=1.0, proof_time=60.0, lp="off")
    assert sol["status"] == "OPTIMAL_TOL" and sol["proof"]["kind"] == "group search" and sol["proof"]["finished"]
    reference = solve(town, max_iters=10)
    assert reference["proof"]["kind"] == "enumeration"
    assert np.isclose(sol["upper_bound"], reference["upper_bound"], rtol=1e-9)
    assert sol["upper_bound"] - sol["lower_bound"] <= sol["tolerance"] * 1.0001
    cut_short = solve(town, max_iters=10, exact_work=1.0, proof_time=0.0)
    assert cut_short["status"] == "FEASIBLE" and cut_short["lower_bound"] < cut_short["upper_bound"]


def test_fixed_point_mode_is_exact(town):
    from busopt.fixedpoint import quantise
    q, unit = quantise(town, 100)
    assert unit == 100 * 1000 and q.options.fixed_point_scale == 100
    for name in ("arc_cost", "turn_cost", "walk_cost", "pax_access_cost", "pax_weight", "site_cost"):
        values = getattr(q, name)
        assert (values == np.rint(values)).all() and values.dtype == np.float64
    assert (q.arc_cost >= 1).all() and np.abs(q.arc_cost / 100 - town.arc_cost).max() <= 0.01 + 1e-12
    sol = solve(q, max_iters=10)
    assert sol["status"] == "OPTIMAL_TOL" and sol["verified"]
    total = sol["upper_bound"]
    assert total == round(total)                                # a whole number, with no rounding error at all
    m = Model(q)
    order = [int(np.flatnonzero(m.sites == s)[0]) for s in sol["sites"]]
    assert m.parts(order)["total"] == total                     # solver and verifier agree to the last bit
    shuffled = np.random.default_rng(0).permutation(q.n_passengers)
    assert float(m.w[shuffled] @ m.walk_per_passenger(order)[shuffled]) == m.parts(order)["walk"]
    # close to the floating-point problem, and the same stops here
    reference = solve(town, max_iters=10)
    assert abs(total / unit / reference["upper_bound"] - 1) < 1e-3 and sorted(sol["sites"]) == sorted(reference["sites"])
    with pytest.raises(ValueError):
        quantise(town, 10 ** 9)
    straight = copy.copy(town)
    straight.options = NetOptions(walk_metric="euclidean")
    with pytest.raises(ValueError):
        quantise(straight, 100)


def test_other_walking_models(town):
    straight = copy.copy(town)
    straight.options = NetOptions(walk_metric="euclidean")
    m = Model(straight)
    k = 7
    want = np.linalg.norm(town.pax_xyz - town.site_xyz[m.sites[k]], axis=1) * 0.72
    assert np.allclose(m.C[:, k], want)
    assert (m.C <= Model(town).C + 1e-9).mean() > 0.95        # straight lines are (almost always) shorter
    limited = copy.copy(town)
    limited.options = NetOptions(walk_limit=400.0)
    sol = solve(limited, max_iters=10)
    assert sol["status"] in ("OPTIMAL_TOL", "FEASIBLE", "INFEASIBLE")
    if "sites" in sol:
        assert sol["verified"] and sol["upper_bound"] >= solve(town, max_iters=10)["upper_bound"] - 1e-6


# ---------------------------------------------------------------- the verifier
def test_verifier_rejects_wrong_solutions(town):
    good = solve(town, max_iters=5)
    assert good["verified"] and verify_solution(town, good)["ok"]

    def broken(**change):
        sol = copy.deepcopy(good)
        if "cost" in change and change["cost"] is None:
            sol.pop("upper_bound")  # recompute the altered assignment without claiming the old price
        sol.update(change)
        return verify_solution(town, sol)

    assert not broken(route_arcs=good["route_arcs"][::-1])["ok"]                      # against the traffic
    assert not broken(route_arcs=good["route_arcs"][:-1])["ok"]                       # stops short of B
    assert not broken(sites=good["sites"][:-1])["ok"]                                 # one stop missing
    assert not broken(sites=good["sites"][:-1] + [good["sites"][0]])["ok"]            # a stop twice
    other = next(s for s in range(town.n_sites) if int(town.site_arc[s]) not in set(good["route_arcs"]))
    assert "not served" in " ".join(broken(sites=good["sites"][:-1] + [other])["errors"])
    assert not broken(assignment=[other] * town.n_passengers)["ok"]                   # sent to a stop not built
    assert not broken(assignment=good["assignment"][:-1])["ok"]
    cheaper = dict(good["cost"], total=good["cost"]["total"] - 1.0)
    assert "differs" in " ".join(broken(cost=cheaper)["errors"])
    first = good["sites"][0]
    far = [first] * town.n_passengers                                                 # chosen, but not the nearest
    report = broken(assignment=far, cost=None)
    assert not report["ok"] and "cheapest option" in " ".join(report["errors"])
    assert report["cost"]["walk"] > good["cost"]["walk"]


def test_verifier_on_the_hand_network():
    inst = fixtures.hand_net()
    ok = verify_solution(inst, {"sites": [0], "route_arcs": [0, 2], "assignment": [0, 0, 0]})
    assert ok["ok"] and ok["cost"] == {"setup": 30.0, "drive": 20.0, "walk": 530.0, "total": 600.0}
    assert not verify_solution(inst, {"sites": [1], "route_arcs": [0, 2], "assignment": [1, 1, 1]})["ok"]   # wrong side
    u_turn = verify_solution(inst, {"sites": [0], "route_arcs": [0, 1, 0, 2], "assignment": [0, 0, 0]})
    assert "forbidden turn" in " ".join(u_turn["errors"])
    past_b = verify_solution(inst, {"sites": [0], "route_arcs": [0, 2, 3, 4], "assignment": [0, 0, 0]})
    assert not past_b["ok"]
    inst.options = NetOptions(walk_to_B_allowed=False)
    assert not verify_solution(inst, {"sites": [0], "route_arcs": [0, 2], "assignment": [0, 0, -1]})["ok"]


def test_best_answer_is_on_disk_before_the_run_ends(tmp_path, town):
    path = str(tmp_path / "partial.json")
    seen = []

    def spy(total, order):
        seen.append(total)

    Search(Model(town), seed=0).ils(0.0, max_iters=5, on_improve=spy)
    assert seen and seen == sorted(seen, reverse=True)                # called for every new best, each better
    # the solver writes the verified best so far; here the final write is prevented to see the earlier one
    import busopt.solve as solve_module
    original = solve_module.price_bound
    solve_module.price_bound = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stopped"))
    try:
        with pytest.raises(RuntimeError):
            solve(town, max_iters=5, checkpoint=path)
    finally:
        solve_module.price_bound = original
    partial = load_solution(path)
    assert partial["partial"] and partial["status"] == "FEASIBLE" and partial["lower_bound"] <= partial["upper_bound"]
    assert verify_solution(town, partial)["ok"] and not os.path.exists(path + ".tmp")


def test_command_line_solve_and_verify(tmp_path, town, capsys):
    folder, out = str(tmp_path / "town"), str(tmp_path / "sol.json")
    save_net_instance(town, folder)
    assert cli_main(["solve", folder, "--iters", "5", "--out", out]) == 0
    assert cli_main(["verify", folder, out]) == 0
    sol = load_solution(out)
    assert sol["status"] == "OPTIMAL_TOL" and "VERIFIED" in capsys.readouterr().out
    sol["route_arcs"] = sol["route_arcs"][:-1]
    import json
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(sol, fh)
    assert cli_main(["verify", folder, out]) == 4
