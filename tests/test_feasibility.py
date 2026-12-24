"""Coverage, reachability and exact-search regressions."""
import numpy as np
import pytest

from busopt import NetOptions, fixtures
from busopt.bounds import (branch_and_bound, brute_force, group_search, no_stop_cost,
                           price_bound, simple_bound, walk_terms)
from busopt.model import Model
from busopt.search import Search


@pytest.mark.parametrize("weights,gamma", [([0, 0, 0], 1.0), ([2, 3, 1], 0.0), ([0, 3, 1], 1.0)])
@pytest.mark.parametrize("k_mode", ["exact", "at_most"])
def test_greedy_covers_disjoint_neighbourhoods(weights, gamma, k_mode):
    a = fixtures.hand_net()
    a.K, a.k_mode = 2, k_mode
    a.pax_weight[:] = weights
    a.gamma_walk = gamma
    a.options = NetOptions(walk_limit=60)
    m = Model(a)
    expected = 50 + 2 * 51 + gamma * (55 * weights[0] + 15 * sum(weights[1:]))
    with np.errstate(invalid="raise"):
        # Each legal site is needed to cover a different set of passengers.
        search = Search(m)
        assert np.isinf(no_stop_cost(m))
        assert np.isinf(search.scan([])[0]).all()
        assert search.greedy() == (expected, [0, 1])
        assert search.ils(0, max_iters=0, starts=("greedy",))[:2] == (expected, [0, 1])
        assert brute_force(m, chunk=1)[:2] == (expected, [0, 1])
        c, c0 = walk_terms(m)
        assert np.isinf(c0).all() and c.shape == (2, 2)
        assert np.isfinite(c).sum(axis=1).tolist() == [1, 1]
        if m.exact_k:
            low, info = price_bound(m, expected)
            assert simple_bound(m) <= low <= expected
            for prove in (branch_and_bound, group_search):
                total, order, report = prove(m, np.inf, None, prices=info["h"])
                assert report["finished"] and (total, order) == (expected, [0, 1])


def test_enumeration_reports_exhaustion_separately_from_work_limit():
    a = fixtures.hand_net()
    a.options = NetOptions(walk_limit=60)
    a.pax_weight[:] = 0
    m = Model(a)
    # K=1 cannot serve the two disjoint groups, even though every passenger
    # individually has a reachable site and walking costs nothing.
    assert brute_force(m, max_work=0)[2]["enumerated"] is False
    cost, order, info = brute_force(m)
    assert cost is None and order is None and info["enumerated"] is True


def test_zero_drive_price_does_not_join_disconnected_routes():
    a = fixtures.hand_net()
    # Two alternative exits from the common first arc lead directly into B.
    a.arc_head[4] = a.end_node
    a.turn_ptr[1:] = 2
    a.turn_arc = np.array([2, 4], np.int32)
    a.turn_cost = np.zeros(2)
    a.site_arc[:] = [0, 2, 4]
    a.site_cost[:] = [10, 1, 2]
    a.K = 2
    a.beta_bus = a.gamma_walk = 0.0
    m = Model(a.validate())
    with np.errstate(invalid="raise"):
        assert np.isinf(m.evaluate([1, 2])[0])
        assert np.isinf(Search(m).scan([1])[0][2])
        assert np.isinf(Search(m).scan([1, 2])[0]).all()
        assert brute_force(m)[:2] == (11.0, [0, 1])
        for prove in (branch_and_bound, group_search):
            cost, order, info = prove(m, 12.0, [0, 2])
            assert info["finished"] and (cost, order) == (11.0, [0, 1])


def test_both_searches_cap_prices_at_direct_walk_cost():
    a = fixtures.hand_net()
    a.pax_walk_node[:] = a.walk_end_node
    a.pax_access_cost[:] = 0
    a.beta_bus = 0.0
    m = Model(a)
    for prove in (branch_and_bound, group_search):
        cost, order, info = prove(m, 30.0, [0], prices=np.array([1.e6]))
        assert info["finished"] and (cost, order) == (20.0, [1])


def test_one_stop_uses_only_origin_and_terminal_distances():
    m = Model(fixtures.hand_net())
    runs = m.dijkstra_runs
    assert brute_force(m)[:2] == (492.0, [1])
    assert m.evaluate([1])[0] == 492.0
    assert m.dijkstra_runs == runs


def test_deadline_can_stop_fixed_iteration_runs_after_construction():
    m = Model(fixtures.hand_net())
    stopped = Search(m).ils(0.0, max_iters=4, deadline=0.0)
    assert stopped[:2] == (492.0, [1]) and stopped[2]["iterations"] == 0
    assert Search(m).ils(0.0, max_iters=4)[2]["iterations"] == 4


def test_enumeration_guards_before_dense_allocations():
    # These metadata-only cases must be rejected before any fields are requested.
    m = Model(fixtures.hand_net())
    runs = m.dijkstra_runs
    for k, sites in ((2, 16_933), (10, 10)):
        m.K, m.S = k, sites
        cost, order, info = brute_force(m)
        assert cost is None and order is None and not info["enumerated"] and info["reason"]
        assert m.dijkstra_runs == runs
