"""Exercise raw-graph certificates without invoking the LP or search."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from busopt import fixtures
from busopt.certificate import SCALE, check_certificate, supported


def hand():
    inst = fixtures.hand_net()
    sol = {"sites": [2], "route_arcs": [0, 4, 5, 6, 2], "assignment": [2, 2, 2]}
    # The detour via arc 5 costs 62 more than the direct drive. This toll
    # makes the two reduced drives equal. The two rider prices are 310 and 420.
    witness = {
        "phi": np.array([20., 0., 0., 0., -2., 46., 32., 40., 0.]),
        "lam": np.array([0., 0., 62.]),
        "gid": np.array([0, 1, 1]), "label": np.zeros(9, dtype=np.int32),
        "pf": np.array([[300.], [400.]]), "pr": np.array([[10.], [20.]]),
    }
    return inst, sol, witness


def test_raw_certificate_matches_hand_calculation():
    inst, sol, witness = hand()
    bounds = check_certificate(inst, sol, witness)
    assert bounds["lower_int"] == bounds["upper_int"] == 492 * SCALE
    assert bounds["within_1e_9"] and bounds["gap_percent"] == 0.

    # The same prices paired with a legal but worse route cannot certify it.
    other = {"sites": [0], "route_arcs": [0, 2], "assignment": [0, 0, 0],
             "cost": {"total": 492}, "status": "OPTIMAL_TOL", "verified": True}
    checked = check_certificate(inst, other, witness)
    assert checked["lower"] == 492 and checked["upper"] == 600
    assert not checked["within_1e_9"]


def test_integer_comparison_at_tolerance_boundary():
    inst, sol, witness = hand()
    # The ULP at 62 is two ticks. Choose the adjacent representable tolls
    # on opposite sides of the relative tolerance.
    value = 2 * ((492 * SCALE) // (2 * 10**9))
    for diff in (0, 2):
        witness["lam"][2] = 62 - (value + diff) / SCALE
        checked = check_certificate(inst, sol, witness)
        assert checked["upper_int"] - checked["lower_int"] == value + diff
        assert checked["within_1e_9"] == (diff == 0)


@pytest.mark.parametrize("field, value", [
    ("phi", np.zeros(8)),
    ("lam", np.array([0., -1.e-15, 62.])),
    ("lam", np.array([0., np.inf, 62.])),
    ("gid", np.array([0, 0, 1])),
    ("gid", np.array([0, 0, 0])),
    ("gid", np.array([0, 1])),
    ("gid", np.array([0., 1., 1.])),
    ("label", np.full(9, -1)),
    ("label", np.full(9, 1)),
    ("pf", np.array([[np.nan], [0.]])),
    ("pf", np.array([[1], [0]], dtype=object)),
    ("pf", np.array([300., 400.])),
    ("pr", np.zeros((2, 2))),
])
def test_bad_certificate_rejected(field, value):
    inst, sol, witness = hand()
    witness[field] = value
    with pytest.raises(ValueError):
        check_certificate(inst, sol, witness)


def test_missing_prices_and_inconsistent_access_rejected():
    inst, sol, witness = hand()
    with pytest.raises(ValueError, match="missing"):
        check_certificate(inst, sol, {})
    inst.pax_access_cost[2] += 0.1
    with pytest.raises(ValueError, match="access"):
        check_certificate(inst, sol, witness)


@pytest.mark.parametrize("change", [
    {"sites": [True]}, {"sites": [-1]}, {"sites": [0, 2]}, {"sites": []},
    {"route_arcs": []}, {"route_arcs": [4, 5, 6, 2]}, {"route_arcs": [0, 4, 5]},
    {"route_arcs": [0, 1, 0, 4, 5, 6, 2]}, {"route_arcs": [0, 2]},
    {"assignment": [0, 2, 2]}, {"assignment": [2, 2]}, {"assignment": [True, 2, 2]},
])
def test_invalid_solution_rejected(change):
    inst, sol, witness = hand()
    with pytest.raises(ValueError):
        check_certificate(inst, {**sol, **change}, witness)


def test_stops_must_occur_in_claimed_order():
    inst, sol, witness = hand()
    inst.K = 2
    sol.update(sites=[0, 2], assignment=[0, 2, 2])
    assert check_certificate(inst, sol, witness)["upper"] == 322
    with pytest.raises(ValueError, match="in order"):
        check_certificate(inst, {**sol, "sites": [2, 0]}, witness)


def test_artificially_inflated_prices_cannot_strengthen_bound_past_optimum():
    inst, sol, witness = hand()
    witness["phi"][-2] += 10**6
    weak = check_certificate(inst, sol, witness)
    assert weak["lower"] == 0 and not weak["within_1e_9"]

    # Every price array below is untrusted. Both directions have nonzero
    # potential drops, and some negative residuals may lie off the submitted route.
    rng = np.random.default_rng(46)
    witness["label"] = np.arange(9)
    for _ in range(32):
        witness["phi"] = rng.uniform(-10, 100, size=9)
        witness["lam"] = rng.uniform(0, 100, size=3)
        for key in ("pf", "pr"):
            witness[key] = rng.uniform(-10, 500, size=(2, 9))
        checked = check_certificate(inst, sol, witness)
        assert checked["lower_int"] <= 492 * SCALE == checked["upper_int"]


def test_direct_walk_caps_the_price_and_is_optional():
    inst, sol, witness = hand()
    inst.walk_end_node = 4               # the first passenger lives at B
    sol["assignment"][0] = -1
    checked = check_certificate(inst, sol, witness)
    assert checked["upper"] == 192 and checked["lower"] <= 192
    inst.options = replace(inst.options, walk_to_B_allowed=False)
    with pytest.raises(ValueError, match="assignment"):
        check_certificate(inst, sol, witness)


def test_weight_zero_cannot_hide_unreachable_passenger():
    inst, sol, witness = hand()
    inst.pax_weight[0] = 0
    inst.walk_tail[0] = 5               # no walk arc leaves passenger 0's node
    with pytest.raises(ValueError, match="cannot reach"):
        check_certificate(inst, sol, witness)


def test_zero_objective_and_fractional_weights_are_bounded_conservatively():
    inst, sol, witness = hand()
    inst.site_cost.fill(0.)
    inst.beta_bus = inst.gamma_walk = 0.
    zero = check_certificate(inst, sol, witness)
    assert zero["within_1e_9"] and zero["upper_int"] == zero["lower_int"] == 0
    assert zero["gap_percent"] == 0.

    inst.options = replace(inst.options, trips_per_period=53)
    inst.beta_bus, inst.gamma_walk = 1.25, 0.3
    inst.pax_weight[:] = [0., 0.1, 0.2]
    inst.walk_cost[4] = 0.1
    exact = 53 * (Fraction(1.25) * 51 + Fraction(0.3) * (Fraction(0.1) + Fraction(0.2)) * Fraction(0.1))
    checked = check_certificate(inst, sol, witness)
    assert Fraction(checked["lower_int"], SCALE) <= exact <= Fraction(checked["upper_int"], SCALE)
    assert Fraction(checked["upper"]) >= Fraction(checked["upper_int"], SCALE)
    assert Fraction(checked["lower"]) <= Fraction(checked["lower_int"], SCALE)


@pytest.mark.parametrize("option", [dict(walk_metric="euclidean"), dict(end_is_absorbing=False)])
def test_unsupported_options_fail_closed(option):
    inst, sol, witness = hand()
    inst.options = replace(inst.options, **option)
    assert not supported(inst)
    with pytest.raises(ValueError, match="requires"):
        check_certificate(inst, sol, witness)


def test_optional_sites_do_not_force_positive_costs():
    inst, sol, witness = hand()
    inst.k_mode = "at_most"
    inst.K = 3
    assert supported(inst)
    assert check_certificate(inst, sol, witness)["lower"] <= 492
    inst.k_mode = "exact"
    with pytest.raises(ValueError, match="invalid stop selection"):
        check_certificate(inst, sol, witness)


def test_walk_limit_checked_even_for_free_rider():
    inst, sol, witness = hand()
    inst.options = replace(inst.options, walk_limit=200.)
    assert check_certificate(inst, sol, witness)["within_1e_9"]
    inst.pax_weight[:] = 0
    inst.options = replace(inst.options, walk_limit=1.)
    with pytest.raises(ValueError, match="cannot reach"):
        check_certificate(inst, sol, witness)


def test_walk_limit_boundary_smaller_than_certificate_tick():
    inst, sol, witness = hand()
    inst.options = replace(inst.options, walk_limit=155.)
    assert check_certificate(inst, sol, witness)["within_1e_9"]
    # At the first home the walk is 150 + access. One ULP at 5 is
    # smaller than a certificate tick and disappears in float(150 + access).
    inst.pax_access_cost[0] = np.nextafter(5., np.inf)
    assert 150. + inst.pax_access_cost[0] == 155.
    with pytest.raises(ValueError, match="cannot reach"):
        check_certificate(inst, sol, witness)


@pytest.mark.parametrize("k_mode", ["exact", "at_most"])
def test_arbitrary_prices_respect_exact_small_optimum(k_mode):
    inst, sol, witness = hand()
    inst.k_mode = k_mode
    inst.options = replace(inst.options, walk_limit=155.)
    if k_mode == "at_most":
        inst.K = 4
    rng = np.random.default_rng(204)
    for _ in range(60):
        for key in ("pf", "pr", "phi"):
            witness[key] = rng.uniform(-50., 700., size=witness[key].shape)
        witness["lam"] = rng.uniform(0., 300., size=3)
        bounds = check_certificate(inst, sol, witness)
        # With two stops, the first group can walk to site 0 (cost 55)
        # and the second to site 2 (cost 15). Drive 102 + setup 50.
        assert bounds["lower"] <= (492. if k_mode == "exact" else 322.)
