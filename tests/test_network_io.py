"""The realistic chain: 3D world -> abstraction -> network problem (format version 2)."""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from busopt import (AbstractParams, InvalidInput, NetOptions, WorldParams, abstract, check_net_instance,
                    check_net_instance_dir, generate_world, load_net_instance, load_world, save_net_instance,
                    save_world)
from busopt import fixtures, network
from busopt.abstraction import walk_speed
from busopt.cli import main as cli_main
from busopt.world import ARTERIAL, COLLECTOR, FLAG_BRIDGE, FOOTPATH, NARROW

INSTANCES = Path(__file__).parent / "data" / "instances"
WORLD = WorldParams(seed=4, size_m=1200.0)


@pytest.fixture(scope="module")
def world():
    return generate_world(WORLD)


@pytest.fixture(scope="module")
def town(world):
    return abstract(world, fixtures.TOWN_NET)


def files_of(folder):
    return {name: (Path(folder) / name).read_bytes() for name in sorted(os.listdir(folder))}


# ---------------------------------------------------------------- a tiny evaluator, written independently
def total_cost(inst, sites):
    """Cheapest total for this set of sites (best visiting order), by brute force."""
    g = network.turn_graph(inst)
    n = inst.n_arcs
    last = np.flatnonzero(inst.arc_head == inst.end_node)
    best_drive = np.inf
    for order in itertools.permutations(sites):
        cost, cur = 0.0, n
        for s in order:
            cost += dijkstra(g, directed=True, indices=cur)[inst.site_arc[s]]
            cur = int(inst.site_arc[s])
        if cur not in last:
            cost += dijkstra(g, directed=True, indices=cur)[last].min()
        best_drive = min(best_drive, cost)
    d = network.walk_costs_from(inst, inst.pax_walk_node)
    options = [d[np.arange(inst.n_passengers), inst.site_walk_node[s]] for s in sites]
    if inst.options.walk_to_B_allowed:
        options.append(d[:, inst.walk_end_node])
    walk = np.min(options, axis=0) + inst.pax_access_cost
    trips = inst.options.trips_per_period
    return (inst.site_cost[list(sites)].sum() + trips * inst.beta_bus * best_drive
            + trips * inst.gamma_walk * (inst.pax_weight * walk).sum()), best_drive


# ---------------------------------------------------------------- the hand-made network
def test_hand_network_matches_the_hand_calculation():
    inst = load_net_instance(os.path.join(INSTANCES, "hand_net"))
    exp = json.loads((Path(INSTANCES) / "hand_net" / "expected.json").read_text(encoding="utf-8"))
    res = check_net_instance(inst)
    assert res.ok and res.info["max_sites_on_one_route"] == exp["max_sites_on_one_route"]
    assert np.flatnonzero(network.legal_sites(inst)).tolist() == exp["legal_sites"]
    names = {"s0": (0,), "s2": (2,), "s0+s2": (0, 2)}
    for beta_key, beta in (("beta=2", 2.0), ("beta=10", 10.0)):
        inst.beta_bus = beta
        for name, value in exp["total"][beta_key].items():
            total, drive = total_cost(inst, names[name])
            assert total == value and drive == exp["drive"][name], (beta_key, name)
    d = network.walk_costs_from(inst, [4, 5])
    assert d[0, 0] + 5 == exp["walk"]["p0"]["s0"] and d[0, 2] + 5 == exp["walk"]["p0"]["s2"]
    assert d[0, 3] + 5 == exp["walk"]["p0"]["B"] and d[1, 2] == exp["walk"]["p1_p2"]["s2"]
    assert d[1, 0] == exp["walk"]["p1_p2"]["s0"] and d[1, 3] == exp["walk"]["p1_p2"]["B"]


def test_a_stop_serves_one_direction_only():
    inst = fixtures.hand_net()                       # site 1 is on X->A, across the street from site 0
    assert network.legal_sites(inst).tolist() == [True, False, True]
    assert not np.isfinite(total_cost(inst, (1,))[0])
    # allow the bus to turn round at A (arc 1 followed by arc 0): now the far side can be served, at a price
    inst.turn_ptr = np.array([0, 2, 3, 3, 5, 6, 7, 9], dtype=np.int64)
    inst.turn_arc = np.array([2, 4, 0, 1, 4, 5, 6, 1, 2], dtype=np.int32)
    inst.turn_cost = np.array([0, 4, 9, 0, 6, 0, 0, 4, 6], dtype=np.float64)
    inst.validate()
    assert network.legal_sites(inst).all() and network.max_sites_on_a_route(inst) == 3
    assert total_cost(inst, (1,))[1] == 10 + 4 + 21 + 4 + 10 + 9 + 10 + 0 + 10       # in, loop, out to A, back, on to B


def test_k_stops_on_one_route_is_decided_exactly():
    f8, i4 = np.float64, np.int32
    base = fixtures.hand_net()
    # S -> P -> E and S -> Q -> E, all one-way: two legal sites, but no route passes both
    inst = network.NetInstance(
        bus_node_xyz=np.zeros((4, 3)), arc_tail=np.array([0, 1, 0, 2], dtype=i4),
        arc_head=np.array([1, 3, 2, 3], dtype=i4), arc_cost=np.ones(4), arc_length_m=np.ones(4),
        arc_time_s=np.ones(4), turn_ptr=np.array([0, 1, 1, 2, 2], dtype=np.int64),
        turn_arc=np.array([1, 3], dtype=i4), turn_cost=np.zeros(2), start_node=0, end_node=3,
        site_arc=np.array([0, 2], dtype=i4), site_cost=np.ones(2), site_walk_node=np.array([0, 0], dtype=i4),
        site_xyz=np.zeros((2, 3)), walk_node_xyz=np.zeros((1, 3)), walk_tail=np.zeros(0, dtype=i4),
        walk_head=np.zeros(0, dtype=i4), walk_cost=np.zeros(0), walk_end_node=0,
        pax_walk_node=np.zeros(0, dtype=i4), pax_weight=np.zeros(0), pax_access_cost=np.zeros(0),
        pax_xyz=np.zeros((0, 3)), K=2, beta_bus=1.0, gamma_walk=1.0).validate()
    res = check_net_instance(inst)
    assert res.status == "INFEASIBLE" and res.info["legal_sites"] == 2 and res.info["max_sites_on_one_route"] == 1
    inst.K = 1
    assert check_net_instance(inst).ok
    base.K = 3
    assert check_net_instance(base).status == "INFEASIBLE"
    base.k_mode = "at_most"
    assert check_net_instance(base).ok


def test_route_ends_on_first_arrival_and_blocked_turns_are_infeasible_not_invalid():
    inst = fixtures.hand_net()
    assert not network.useful_arcs(inst)[3]                      # B -> X can never be driven: the route ended at B
    inst.options = NetOptions(end_is_absorbing=False)
    assert not network.useful_arcs(inst)[3]                      # ... and after B no turn leads back anyway
    inst = fixtures.hand_net()
    inst.turn_ptr = np.array([0, 1, 1, 1, 3, 4, 5, 6], dtype=np.int64)     # no turn into X->B any more
    inst.turn_arc = np.array([4, 1, 4, 5, 6, 1], dtype=np.int32)
    inst.turn_cost = np.array([4, 0, 6, 0, 0, 4], dtype=np.float64)
    res = check_net_instance(inst)
    assert res.status == "INFEASIBLE" and "start to the end" in res.reasons[0]


def test_walking_rules():
    inst = fixtures.hand_net()
    d = network.walk_costs_from(inst, [0, 2])
    assert d[0, 2] == 100 and d[1, 0] == 90                      # costs depend on the direction
    assert network.walk_cost_to(inst, [3])[4] == 250.0           # home 4 -> kerb 1 -> across -> kerb 0 -> B
    assert network.walk_cost_to(inst, [0, 2]).tolist() == [0.0, 30.0, 0.0, 200.0, 50.0, 15.0]   # to the nearer one
    inst.walk_cost = inst.walk_cost.copy()
    inst.walk_cost[6] = 0.0                                      # a zero-cost arc is still an arc
    assert network.walk_costs_from(inst, [0])[0, 3] == 0.0
    inst = fixtures.hand_net()
    inst.options = NetOptions(walk_limit=100.0)                  # p0 reaches s0 in 55; p1 reaches s2 in 15
    assert check_net_instance(inst).ok
    inst.options = NetOptions(walk_limit=50.0)
    res = check_net_instance(inst)
    assert res.status == "INFEASIBLE" and res.info["stranded_passengers"] == 1
    inst.options = NetOptions(walk_metric="euclidean", walk_limit=50.0)   # straight lines: 40 m * 0.72 = 28.8
    assert check_net_instance(inst).ok


# ---------------------------------------------------------------- invalid input
def _net_mutations():
    def poke(name, index, value):
        def apply(inst):
            a = getattr(inst, name).copy()
            a[index] = value
            setattr(inst, name, a)
        return apply

    def cast(name, dtype):
        return lambda inst: setattr(inst, name, getattr(inst, name).astype(dtype))

    def attr(name, value):
        return lambda inst: setattr(inst, name, value)

    return [
        ("arc_cost", poke("arc_cost", 0, 0.0)),
        ("arc_cost", poke("arc_cost", 0, np.nan)),
        ("arc_cost", cast("arc_cost", np.float32)),
        ("arc_head", poke("arc_head", 0, 9)),
        ("arc_head", poke("arc_head", 0, 0)),
        ("arc_tail", cast("arc_tail", np.int64)),
        ("arc_length_m", poke("arc_length_m", 0, -1.0)),
        ("arc_time_s", attr("arc_time_s", np.ones(3))),
        ("turn_cost", poke("turn_cost", 0, -1.0)),
        ("turn_arc", poke("turn_arc", 0, 3)),                    # arc 0 ends at X, arc 3 starts at B
        ("turn_arc", poke("turn_arc", 1, 2)),                    # the same successor twice
        ("turn_ptr", poke("turn_ptr", 7, 7)),
        ("turn_ptr", poke("turn_ptr", 1, 5)),
        ("site_arc", poke("site_arc", 1, 0)),
        ("site_arc", poke("site_arc", 1, 7)),
        ("site_cost", poke("site_cost", 0, np.inf)),
        ("site_walk_node", poke("site_walk_node", 0, 6)),
        ("site_xyz", attr("site_xyz", np.zeros((3, 2)))),
        ("walk_cost", poke("walk_cost", 0, -0.1)),
        ("walk_head", poke("walk_head", 0, -1)),
        ("pax_weight", poke("pax_weight", 0, -1.0)),
        ("pax_access_cost", poke("pax_access_cost", 0, np.nan)),
        ("pax_weight", attr("pax_weight", np.ones(2))),
        ("pax_walk_node", poke("pax_walk_node", 0, 6)),
        ("start_node", attr("start_node", 5)),
        ("end_node", attr("end_node", 0)),
        ("walk_end_node", attr("walk_end_node", 2.0)),
        ("K", attr("K", 0)),
        ("k_mode", attr("k_mode", "roughly")),
        ("weights.beta_bus", attr("beta_bus", -1.0)),
        ("options.walk_metric", attr("options", NetOptions(walk_metric="grid"))),
        ("options.walk_limit", attr("options", NetOptions(walk_limit=-1.0))),
        ("options.trips_per_period", attr("options", NetOptions(trips_per_period=0))),
        ("source", attr("source", "somewhere")),
    ]


@pytest.mark.parametrize("field,mutate", _net_mutations(), ids=lambda v: v if isinstance(v, str) else "")
def test_invalid_network_values_are_rejected_and_the_field_is_named(field, mutate):
    inst = fixtures.hand_net()
    mutate(inst)
    with pytest.raises(InvalidInput) as err:
        inst.validate()
    assert err.value.field == field
    res = check_net_instance(inst)
    assert res.status == "INVALID_INPUT" and res.info["field"] == field


@pytest.mark.parametrize("field,edit", [
    ("colour", lambda d: d.update(colour="red")),
    ("options.speed", lambda d: d["options"].update(speed=4)),
    ("arrays.extra", lambda d: d["arrays"].update(extra="x.npy")),
    ("version", lambda d: d.update(version=1)),
    ("K", lambda d: d.pop("K")),
    ("arrays.arc_cost", lambda d: d["arrays"].update(arc_cost="missing.npy")),
    ("arrays.arc_cost", lambda d: d["arrays"].update(arc_cost="../arc_cost.npy")),
    ("weights.gamma_walk", lambda d: d["weights"].update(gamma_walk="1")),
], ids=lambda v: v if isinstance(v, str) else "")
def test_bad_network_files_are_rejected(tmp_path, field, edit):
    folder = str(tmp_path / "x")
    save_net_instance(fixtures.hand_net(), folder)
    path = os.path.join(folder, "instance.json")
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    edit(doc)
    Path(path).write_text(json.dumps(doc), encoding="utf-8")
    res = check_net_instance_dir(folder)
    assert res.status == "INVALID_INPUT" and res.info["field"] == field, res.reasons


def test_network_json_with_nan_or_missing_is_invalid(tmp_path):
    folder = str(tmp_path / "x")
    save_net_instance(fixtures.hand_net(), folder)
    path = os.path.join(folder, "instance.json")
    text = Path(path).read_text(encoding="utf-8")
    Path(path).write_text(text.replace('"beta_bus": 2.0', '"beta_bus": Infinity'), encoding="utf-8")
    assert check_net_instance_dir(folder).status == "INVALID_INPUT"
    assert check_net_instance_dir(str(tmp_path / "nowhere")).status == "INVALID_INPUT"


# ---------------------------------------------------------------- the world
def test_world_is_deterministic_and_survives_storage(tmp_path, world):
    again = generate_world(WORLD)
    other = generate_world(WorldParams(seed=5, size_m=1200.0))
    for name in ("dem", "edge_xyz", "edge_class", "edge_oneway", "bld_xy", "bld_pop", "node_signal"):
        assert getattr(world, name).tobytes() == getattr(again, name).tobytes(), name
    assert world.dem.tobytes() != other.dem.tobytes()
    save_world(world, str(tmp_path / "w"))
    back = load_world(str(tmp_path / "w"))
    assert back.params == world.params
    for name in ("dem", "water", "edge_xyz", "edge_ptr", "bld_s", "bld_side", "rail_xy", "centres"):
        a, b = getattr(world, name), getattr(back, name)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name


def test_world_is_a_consistent_3d_town(world):
    size = world.params.size_m
    assert world.dem.shape == (241, 241) and world.dem.max() - world.dem.min() > 20
    assert world.water.any() and len(world.rail_xy) and world.bld_pop.sum() > 500
    assert set(np.unique(world.edge_class)) >= {ARTERIAL, NARROW, FOOTPATH}
    assert ((world.edge_flags & FLAG_BRIDGE) > 0).any() and (world.edge_oneway != 0).any()
    for e in range(len(world.edge_uv)):
        q = world.polyline(e)
        u, v = world.edge_uv[e]
        assert np.allclose(q[0, :2], world.node_xyz[u, :2]) and np.allclose(q[-1, :2], world.node_xyz[v, :2])
        assert q[:, :2].min() >= 0 and q[:, :2].max() <= size
        step = np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1]))
        assert 1.0 < step.min() and step.max() < 12.0                      # centre lines sampled about every 5 m
        if not world.edge_flags[e] & FLAG_BRIDGE:                           # streets lie on the terrain
            assert np.abs(q[:, 2] - world.z_at(q[:, 0], q[:, 1])).max() < 1e-9
    wet = world.raster(world.water.astype(float), world.bld_xy[:, 0], world.bld_xy[:, 1], order=0) > 0
    assert not wet.any(), "no building stands in the river"
    assert (world.bld_floors >= 1).all() and (world.edge_class[world.bld_edge] != FOOTPATH).all()


# ---------------------------------------------------------------- the abstraction
def test_abstraction_is_deterministic_and_stored_exactly(tmp_path, world, town):
    inst, report = town
    again, report2 = abstract(world, fixtures.TOWN_NET)
    assert inst.identical(again) and json.dumps(report) == json.dumps(report2)
    assert not inst.identical(abstract(world, AbstractParams(seed=2, n_passengers=40, n_origins=12, K=3))[0])
    first, second = str(tmp_path / "a"), str(tmp_path / "b")
    save_net_instance(inst, first)
    back = load_net_instance(first)
    assert back.identical(inst)
    save_net_instance(back, second)
    assert files_of(first) == files_of(second)


def test_stored_network_fixtures_match_their_builders(tmp_path):
    fixtures.write_all(str(tmp_path))
    for name in ("hand_net", "town_net"):
        assert files_of(os.path.join(INSTANCES, name)) == files_of(str(tmp_path / name)), name


def test_abstraction_keeps_the_constraints(world, town):
    inst, report = town
    assert check_net_instance(inst).ok
    kept = report["kept"]
    # the bus: never back along the street it came from, never on streets that are too narrow
    owner = np.repeat(np.arange(inst.n_arcs), np.diff(inst.turn_ptr))
    assert not (inst.arc_head[inst.turn_arc] == inst.arc_tail[owner]).any(), "a U-turn is listed"
    assert kept["turns_banned"]["u_turn"] > 0 and kept["closed_to_bus_km"]["too_narrow"] > 0
    assert kept["bus_streets_on_some_route_km"] < kept["bus_streets_km"]
    # the route starts in a bay with one way out and ends in a bay with no way out
    assert (inst.arc_tail == inst.start_node).sum() == 1 and (inst.arc_head == inst.start_node).sum() == 0
    assert (inst.arc_tail == inst.end_node).sum() == 0
    # stops: both directions of a street have their own sites, on opposite kerbs, never on a bridge
    assert kept["stop_sites_rejected"]["near_junction"] > 0 and kept["stop_sites_rejected"]["bridge_tunnel_crossing"] > 0
    road = inst.bus_node_xyz[inst.arc_head[inst.site_arc]]
    assert not (world.raster(world.water.astype(float), road[:, 0], road[:, 1], order=0) > 0).any()
    tails, heads = inst.arc_tail[inst.site_arc], inst.arc_head[inst.site_arc]
    pairs = {(int(t), int(h)): k for k, (t, h) in enumerate(zip(tails, heads))}
    twins = [(k, pairs[(h, t)]) for (t, h), k in pairs.items() if (h, t) in pairs]
    assert twins, "some street carries sites in both directions"
    a, b = twins[0]
    assert np.hypot(*(inst.site_xyz[a, :2] - inst.site_xyz[b, :2])) > 4.0
    # passengers: fractional coordinates, several at the same door
    assert kept["passenger_positions"] < inst.n_passengers == 40
    assert (inst.pax_xyz[:, :2] != np.round(inst.pax_xyz[:, :2])).any() and (inst.pax_access_cost > 0).all()
    # walking: the network is never shorter than the straight line, and differs from it
    simplified = report["simplified"]["walking_network_vs_straight_line"]
    assert simplified["to_terminal_ratio_mean"] > 1.0 and simplified["to_nearest_site_ratio_max"] > 1.2
    assert report["simplified"]["direct_drive_cost"]["ignoring_turn_rules"] <= \
        report["simplified"]["direct_drive_cost"]["with_turn_rules"]
    assert report["simplified"]["max_snap_error_m"] < 5.0


def test_wide_streets_are_crossed_at_junctions_only(world, town):
    inst, _report = town
    # two walking nodes facing each other across an arterial: the walk between them is far longer than the gap
    xy = inst.walk_node_xyz[:, :2]
    art = np.flatnonzero(world.edge_class == ARTERIAL)
    q = world.polyline(int(art[0]))
    mid = q[len(q) // 2, :2]
    near = np.flatnonzero(np.hypot(xy[:, 0] - mid[0], xy[:, 1] - mid[1]) < 16.0)
    assert len(near) >= 2
    d = network.walk_costs_from(inst, near)
    gap = np.hypot(xy[near, None, 0] - xy[None, near, 0], xy[near, None, 1] - xy[None, near, 1])
    across = gap > 20.0                                         # opposite pavements are 27 m apart
    assert across.any() and (d[:, near][across] > 2.0 * gap[across] / 1.39).all()


def test_walking_speed_depends_on_slope_and_direction():
    assert abs(walk_speed(0.0) - 1.4) < 0.01
    assert walk_speed(-0.05) > walk_speed(0.0) > walk_speed(0.05) > walk_speed(0.2)
    assert walk_speed(0.1) < walk_speed(-0.1)                    # uphill is slower than the same slope downhill


def test_options_of_the_abstraction(world):
    base, _ = abstract(world, fixtures.TOWN_NET)
    params = dict(seed=1, n_passengers=40, n_origins=12, K=3)
    by_length, _ = abstract(world, AbstractParams(drive_metric="length", **params))
    assert np.array_equal(by_length.arc_cost, by_length.arc_length_m) and (by_length.turn_cost == 0).all()
    assert by_length.turn_arc.tobytes() == base.turn_arc.tobytes(), "bans stay, only the delays go"
    coarse, rep = abstract(world, AbstractParams(stride=4, **params))
    assert coarse.n_arcs < base.n_arcs / 3 and rep["simplified"]["sample_spacing_m"] > 15
    no_end, _ = abstract(world, AbstractParams(stops_on_endpoints=False, **params))
    assert no_end.n_sites == base.n_sites - 2
    with pytest.raises(ValueError):
        abstract(world, AbstractParams(K=10 ** 6, **{k: v for k, v in params.items() if k != "K"}))


def test_command_line_chain(tmp_path, capsys):
    w, inst, png = str(tmp_path / "w"), str(tmp_path / "inst"), str(tmp_path / "net.png")
    assert cli_main(["world", "--seed", "4", "--size", "1200", "--out", w, "--plot", str(tmp_path / "w.png")]) == 0
    assert cli_main(["abstract", w, "--out", inst, "--k", "3", "--passengers", "30", "--origins", "10"]) == 0
    assert cli_main(["check", inst]) == 0
    assert cli_main(["plot", inst, "--world", w, "--out", png]) == 0
    assert os.path.getsize(png) > 20000 and os.path.getsize(str(tmp_path / "w.png")) > 20000
    assert os.path.exists(os.path.join(inst, "abstraction_report.json"))
    os.remove(os.path.join(inst, "turn_cost.npy"))
    assert cli_main(["check", inst]) == 2
    assert "INVALID_INPUT" in capsys.readouterr().out
