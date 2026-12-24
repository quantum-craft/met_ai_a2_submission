"""The first LP is a checkpoint, not a permanent stop to a timed ILS run."""
from types import SimpleNamespace

import numpy as np
import pytest

from busopt import AbstractParams, WorldParams, abstract, fixtures, generate_world, save_net_instance
from busopt import route_lp
from busopt import search as search_module
from busopt import solve as pipeline
from busopt.cli import main
from busopt.model import Model
from busopt.search import Search
from busopt.solve import load_solution, save_solution, solve
from busopt.verify import verify_solution


def test_same_rng_and_best_route_after_pause():
    inst = fixtures.town_net()[0]
    run = Search(Model(inst), 9)
    first = run.ils(0, max_iters=30)
    resumed = run.ils(0, max_iters=55, resume=first)
    uninterrupted = Search(Model(inst), 9)
    ref = uninterrupted.ils(0, max_iters=55)
    assert first[2]["iterations"] == 30 and resumed[2]["iterations"] == 55
    assert resumed[:2] == ref[:2]
    for key in ("scans", "dijkstra_runs"):
        assert resumed[2][key] == ref[2][key]
    assert run.rng.bit_generator.state == uninterrupted.rng.bit_generator.state
    assert [r[1:] for r in resumed[2]["history"]] == [r[1:] for r in ref[2]["history"]]


def test_real_seed1_setup_times_16_round_31():
    """Keep the actual failure reproducible without a five-minute wall-clock assertion."""
    inst, _ = abstract(generate_world(WorldParams(seed=1)), AbstractParams(seed=0))
    inst.site_cost *= 16
    run = Search(Model(inst), 0)
    first = run.ils(0, max_iters=30)
    after = run.ils(0, max_iters=31, resume=first)
    assert first[0] == pytest.approx(191833.85, abs=.01)
    assert after[0] == pytest.approx(189997.06, abs=.01)
    assert after[2]["history"][-1][2] == "ils 31"
    assert verify_solution(inst, pipeline.build_solution(run.m, after[1]))["ok"]


def _prices(value):
    """A hand-computed LP witness. value=62 gives the exact 492 bound on hand_net."""
    return {
        "phi": np.array([20., 0., 0., 0., -2., 46., 32., 40., 0.]),
        "lam": np.array([0., 0., value]),
        "gid": np.array([0, 1, 1]), "label": np.zeros(9, dtype=np.int32),
        "pf": np.array([[300.], [400.]]), "pr": np.array([[10.], [20.]]),
    }


@pytest.fixture
def timed(monkeypatch):
    """One second per kick. The first 30 fail, then the correct site is offered."""
    clock = SimpleNamespace(now=0., kicks=0, attempts=[], tree=[], values=[60., 61.])
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(search_module, "time", clock)
    monkeypatch.setattr(pipeline, "_AUTO_LP_SITES", 1)
    monkeypatch.setattr(Search, "greedy", lambda self: (600., [0]))
    monkeypatch.setattr(Search, "random_start", lambda self: (600., [0]))
    monkeypatch.setattr(Search, "local_search", lambda self, order, total: (total, order))

    def kick(self, taken):
        clock.now += 1
        clock.kicks += 1
        return 1 if clock.kicks == 31 else None

    def propose(model, order, h, deadline, **kwargs):
        clock.attempts.append((order, deadline))
        value = clock.values[len(clock.attempts) - 1]
        clock.now += 4
        if value is None:
            raise ImportError("no LP solver")
        return _prices(value), {"seconds": 4, "rounds": 1}

    def group(model, upper, order, left, h):
        clock.tree.append((upper, order, left))
        clock.now += left
        return upper, order, dict(nodes=0, leaves=0, finished=False, lower_bound=200.)

    monkeypatch.setattr(Search, "_kick_site", kick)
    monkeypatch.setattr(pipeline, "price_bound", lambda m, u: (150., {"h": np.zeros(2)}))
    monkeypatch.setattr(pipeline, "route_witness", propose)
    monkeypatch.setattr(pipeline, "group_search", group)
    return clock


@pytest.mark.parametrize("second,expected", [(61., 491.), (50., 490.), (None, 490.)])
def test_retry_keeps_strongest_bound_and_one_budget(timed, tmp_path, second, expected):
    timed.values[1] = second
    inst = fixtures.hand_net()
    partial = tmp_path / "checkpoint.json"
    sol = solve(inst, time_budget=200, exact_work=0, checkpoint=partial)
    assert sol["status"] == "FEASIBLE"
    assert sol["upper_bound"] == 492 and sol["lower_bound"] == expected
    assert sol["lp_certificate"]["interval"]["lower"] == expected
    assert verify_solution(inst, sol)["ok"]
    saved = load_solution(partial)
    assert saved["partial"] and saved["upper_bound"] == 492
    assert "lp_certificate" not in saved and verify_solution(inst, saved)["ok"]
    assert sol["schedule"]["initial_iterations"] == 30
    assert sol["schedule"]["resumed_iterations"] == 120
    assert sol["search"]["history"][-1] == [31., 492., "ils 31"]
    assert sol["search"]["events"][-1] == dict(found_s=35., verified_s=35., saved_s=35., cost=492.)
    assert sol["search"]["seconds"] == 150.
    assert [r[0] for r in timed.attempts] == [[0], [1]]
    assert timed.tree == [(492., [1], 42.)]  # 50 proof seconds less two LP calls
    assert sol["seconds"] == 200.


@pytest.mark.parametrize("values,attempt_count", [([62.], 1), ([60., 62.], 2)])
def test_can_prove_after_resuming_with_old_or_new_prices(timed, values, attempt_count):
    timed.values = values
    inst = fixtures.hand_net()
    sol = solve(inst, time_budget=200, exact_work=0)
    assert sol["status"] == "OPTIMAL_TOL" and sol["upper_bound"] == sol["lower_bound"] == 492
    assert sol["search"]["iterations"] == 31 and timed.tree == []
    assert len(timed.attempts) == attempt_count
    assert verify_solution(inst, sol)["certificate"]["within_1e_9"]


def test_missing_lp_still_resumes(timed):
    timed.values = [None]
    sol = solve(fixtures.hand_net(), time_budget=200, exact_work=0)
    assert sol["upper_bound"] == 492 and sol["search"]["iterations"] == 150
    assert len(timed.attempts) == 1 and timed.tree == [(492., [1], 46.)]
    assert "lp_certificate" not in sol


def test_first_lp_exhausting_proof_budget_still_resumes(timed):
    inst = fixtures.hand_net()
    sol = solve(inst, time_budget=200, exact_work=0, proof_time=4)
    assert sol["search"]["iterations"] == 196
    assert sol["upper_bound"] == 492 and sol["lower_bound"] == 490
    assert len(timed.attempts) == 1 and timed.tree == []
    assert verify_solution(inst, sol)["ok"]


def test_explicit_iteration_cap_remains_a_cap(timed):
    sol = solve(fixtures.hand_net(), time_budget=200, exact_work=0, max_iters=30, proof_time=20)
    assert sol["search"]["iterations"] == 30 and sol["upper_bound"] == 600
    assert len(timed.attempts) == 1 and timed.tree == [(600., [0], 16.)]


def test_lp_off_keeps_original_time_split(timed):
    sol = solve(fixtures.hand_net(), time_budget=200, exact_work=0, lp="off")
    assert sol["search"]["iterations"] == 150 and sol["upper_bound"] == 492
    assert not timed.attempts and timed.tree == [(492., [1], 50.)]
    assert "schedule" not in sol


def test_rejected_rebinding_cannot_leak_the_old_route_certificate(timed, monkeypatch):
    real = pipeline.certify

    def reject_new_route(inst, sol, witness):
        if sol["sites"] == [2]:
            raise ValueError("reject rebound certificate")
        return real(inst, sol, witness)

    monkeypatch.setattr(pipeline, "certify", reject_new_route)
    sol = solve(fixtures.hand_net(), time_budget=200, exact_work=0)
    assert sol["status"] == "FEASIBLE" and sol["upper_bound"] == 492
    assert sol["lower_bound"] == 200. and "lp_certificate" not in sol
    assert "proof" not in sol and verify_solution(fixtures.hand_net(), sol)["ok"]


def test_no_timed_proof_spends_budget_on_search(timed):
    sol = solve(fixtures.hand_net(), time_budget=200, exact_work=0, proof_time=0)
    assert sol["search"]["iterations"] == 200 and sol["upper_bound"] == 492
    assert not timed.attempts and not timed.tree


def test_highs_limit_includes_previous_solve_time(monkeypatch):
    import highspy
    # Simulate the nonzero cumulative timer of a persistent model without
    # depending on the speed or resolution of a real HiGHS solve.
    clock = SimpleNamespace(now=10.)
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr(route_lp, "time", clock)
    limits = []
    original = highspy.Highs.setOptionValue

    def set_option(h, key, value):
        if key == "time_limit":
            limits.append(value)
            clock.now += 3.   # two seconds solving, one separating cuts
        return original(h, key, value)

    monkeypatch.setattr(highspy.Highs, "getRunTime", lambda h: 2. * len(limits))
    monkeypatch.setattr(highspy.Highs, "setOptionValue", set_option)
    m = Model(fixtures.town_net()[0])
    total, order, _ = Search(m, 0).ils(0., max_iters=0)
    prices = pipeline.price_bound(m, total)[1]["h"]
    route_lp.route_witness(m, order, prices, deadline=30., max_rounds=2)
    assert limits == [20., 19.]


def test_cli_does_not_endorse_unverified_optimality(tmp_path, capsys):
    inst = fixtures.hand_net()
    root = str(tmp_path / "net")
    save_net_instance(inst, root)
    sol = pipeline.build_solution(Model(inst), [0])  # 600 vs the true 492
    sol.update(status="OPTIMAL_TOL", upper_bound=600, lower_bound=600,
               proof={"kind": "group search", "finished": True})
    path = str(tmp_path / "unproven.json")
    save_solution(sol, path)
    assert main(["verify", root, path]) == 0
    stdout = capsys.readouterr().out
    assert "VERIFIED route and cost" in stdout and "optimality NOT VERIFIED" in stdout
    assert main(["verify", root, path, "--require-certificate"]) == 4
