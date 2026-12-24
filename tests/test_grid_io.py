"""Generate, store, load, check and draw a grid instance."""
import heapq
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

import busopt
from busopt import (GenParams, Instance, InvalidInput, Options, check_feasibility, check_instance,
                    check_instance_dir, generate, load_instance, save_instance, to_fixed, unsupported_features)
from busopt import fixtures, grid
from busopt.cli import main as cli_main

INSTANCES = Path(__file__).parent / "data" / "instances"
SMALL = GenParams(seed=1, rows=24, cols=32, n_passengers=60, K=4, n_zones=2)


def files_of(folder):
    return {name: (Path(folder) / name).read_bytes() for name in sorted(os.listdir(folder))}


# ---------------------------------------------------------------- generator
def test_same_seed_gives_the_same_instance():
    a, b = generate(SMALL), generate(SMALL)
    assert a.identical(b)
    assert not a.identical(generate(GenParams(**{**SMALL.__dict__, "seed": 2})))


def test_generated_instance_is_valid_and_looks_like_the_brief():
    inst = generate(GenParams(seed=5, n_one_way=2))
    assert check_instance(inst).ok
    p = inst.passengers
    assert p.shape == (100, 3) and p.dtype == np.float64
    assert (p[:, :2] != np.round(p[:, :2])).any(), "coordinates must be fractional"
    distinct = len(np.unique(p[:, :2], axis=0))
    assert distinct < len(p), "many passengers share a position"
    assert inst.bus_forbidden.any() and np.isfinite(inst.drive_cost).all()
    assert inst.drive_exit_mask is not None and (inst.drive_exit_mask != 255).any()
    assert inst.options.walk_to_B_allowed and inst.options.stops_on_endpoints  # the confirmed defaults
    assert type(inst.rows) is int and type(inst.K) is int and type(inst.cell_size) is float


def test_passenger_count_and_grid_are_adjustable():
    inst = generate(GenParams(seed=3, rows=16, cols=40, n_passengers=250, K=2, cell_size=0.5))
    assert inst.shape == (16, 40) and inst.n_passengers == 250 and inst.cell_size == 0.5


# ---------------------------------------------------------------- storage
@pytest.mark.parametrize("params", [SMALL, GenParams(seed=9, n_one_way=3, cell_size=2.5)])
def test_round_trip_is_exact(tmp_path, params):
    inst = generate(params)
    first, second = str(tmp_path / "a"), str(tmp_path / "b")
    save_instance(inst, first)
    back = load_instance(first)
    assert back.identical(inst)
    save_instance(back, second)
    assert files_of(first) == files_of(second)  # byte for byte


def test_round_trip_keeps_awkward_floats(tmp_path):
    inst = fixtures.hand_t()
    inst.cell_size = 0.1 + 0.2            # 0.30000000000000004
    inst.beta_bus = 1e-7 / 3
    inst.passengers = np.array([[0.1 + 0.2, 2 ** -40, np.nextafter(1.0, 2.0)], [1.0, 1.0, 0.0]])
    save_instance(inst, str(tmp_path / "x"))
    assert load_instance(str(tmp_path / "x")).identical(inst)


def test_stored_fixtures_match_their_builders(tmp_path):
    fixtures.write_all(str(tmp_path))
    for name in ("hand_t", "town_frac25"):
        assert files_of(os.path.join(INSTANCES, name)) == files_of(str(tmp_path / name)), name


# ---------------------------------------------------------------- invalid input
def _mutations():
    def set_arr(name, fn):
        def apply(inst):
            a = getattr(inst, name).copy()
            setattr(inst, name, fn(a))
        return apply

    def poke(name, index, value):
        def fn(a):
            a[index] = value
            return a
        return set_arr(name, fn)

    def attr(name, value):
        return lambda inst: setattr(inst, name, value)

    def opt(**kw):
        return lambda inst: setattr(inst, "options", Options(**kw))

    return [
        ("layers.drive_cost", poke("drive_cost", (3, 3), np.nan)),
        ("layers.drive_cost", poke("drive_cost", (3, 3), 0.0)),
        ("layers.drive_cost", poke("drive_cost", (3, 3), -1.0)),
        ("layers.drive_cost", poke("drive_cost", (3, 3), -np.inf)),
        ("layers.drive_cost", set_arr("drive_cost", lambda a: a.astype(np.float32))),
        ("layers.drive_cost", set_arr("drive_cost", lambda a: a[:-1])),
        ("layers.stop_cost", poke("stop_cost", (0, 0), -0.5)),
        ("layers.stop_cost", poke("stop_cost", (0, 0), np.nan)),
        ("layers.bus_forbidden", set_arr("bus_forbidden", lambda a: a.astype(np.uint8))),
        ("layers.drive_exit_mask", attr("drive_exit_mask", np.zeros((24, 32), dtype=np.int32))),
        ("layers.walk_forbidden/walk_cost", attr("walk_forbidden", np.zeros((24, 32), dtype=bool))),
        ("A", attr("A", (24, 0))),
        ("A", attr("A", (0.0, 1))),
        ("B", lambda inst: setattr(inst, "B", tuple(inst.A))),
        ("passengers", poke("passengers", (0, 2), -1.0)),
        ("passengers", poke("passengers", (0, 0), np.inf)),
        ("passengers", poke("passengers", (0, 1), 40.0)),
        ("passengers", set_arr("passengers", lambda a: a[:, :2])),
        ("passengers", set_arr("passengers", lambda a: a.astype(np.float32))),
        ("K", attr("K", 0)),
        ("K", attr("K", 2.0)),
        ("K", attr("K", True)),
        ("k_mode", attr("k_mode", "about")),
        ("weights.beta_bus", attr("beta_bus", -1.0)),
        ("weights.gamma_walk", attr("gamma_walk", float("nan"))),
        ("grid.cell_size", attr("cell_size", 0.0)),
        ("grid.connectivity", attr("connectivity", 4)),
        ("options.walk_metric", opt(walk_metric="manhattan")),
        ("options.walk_limit", opt(walk_limit=-3.0)),
        ("options.trips_per_period", opt(trips_per_period=0)),
        ("options.fixed_point_scale", opt(fixed_point_scale=2.5)),
        ("options.walk_to_B_allowed", opt(walk_to_B_allowed=1)),
    ]


@pytest.mark.parametrize("field,mutate", _mutations(), ids=lambda v: v if isinstance(v, str) else "")
def test_invalid_values_are_rejected_and_the_field_is_named(field, mutate):
    inst = generate(SMALL)
    mutate(inst)
    with pytest.raises(InvalidInput) as err:
        inst.validate()
    assert err.value.field == field
    res = check_instance(inst)
    assert res.status == "INVALID_INPUT" and res.info["field"] == field


def test_endpoint_on_a_forbidden_cell_is_invalid_input():
    inst = generate(SMALL)
    inst.bus_forbidden = inst.bus_forbidden.copy()
    inst.bus_forbidden[tuple(inst.A)] = True
    assert check_instance(inst).status == "INVALID_INPUT"


def _edit_json(folder, fn):
    path = os.path.join(folder, "instance.json")
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    fn(doc)
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize("field,edit", [
    ("colour", lambda d: d.update(colour="red")),
    ("options.walk_speed", lambda d: d["options"].update(walk_speed=4)),
    ("grid.depth", lambda d: d["grid"].update(depth=3)),
    ("version", lambda d: d.update(version=2)),
    ("K", lambda d: d.pop("K")),
    ("layers.stop_cost", lambda d: d["layers"].update(stop_cost=None)),
    ("layers.drive_cost", lambda d: d["layers"].update(drive_cost="missing.npy")),
    ("layers.drive_cost", lambda d: d["layers"].update(drive_cost="../drive_cost.npy")),
    ("A", lambda d: d.update(A=[1, 2, 3])),
    ("passengers", lambda d: d.update(passengers=5)),
], ids=lambda v: v if isinstance(v, str) else "")
def test_bad_files_are_rejected(tmp_path, field, edit):
    folder = str(tmp_path / "x")
    save_instance(generate(SMALL), folder)
    _edit_json(folder, edit)
    res = check_instance_dir(folder)
    assert res.status == "INVALID_INPUT" and res.info["field"] == field, res.reasons


def test_broken_json_missing_folder_and_nan_literal(tmp_path):
    folder = str(tmp_path / "x")
    save_instance(generate(SMALL), folder)
    path = os.path.join(folder, "instance.json")
    text = Path(path).read_text(encoding="utf-8")
    Path(path).write_text(text.replace('"beta_bus": 8.0', '"beta_bus": NaN'), encoding="utf-8")
    assert check_instance_dir(folder).status == "INVALID_INPUT"
    Path(path).write_text(text[:50], encoding="utf-8")
    assert check_instance_dir(folder).status == "INVALID_INPUT"
    assert check_instance_dir(str(tmp_path / "nowhere")).status == "INVALID_INPUT"


def test_pickled_layer_is_rejected(tmp_path):
    folder = str(tmp_path / "x")
    save_instance(generate(SMALL), folder)
    np.save(os.path.join(folder, "stop_cost.npy"), np.array([{"a": 1}], dtype=object), allow_pickle=True)
    res = check_instance_dir(folder)
    assert res.status == "INVALID_INPUT" and res.info["field"] == "layers.stop_cost"


# ---------------------------------------------------------------- infeasible is not invalid
def test_wall_between_a_and_b_is_infeasible_not_invalid():
    inst = generate(SMALL)
    inst.bus_forbidden = inst.bus_forbidden.copy()
    inst.bus_forbidden[:, inst.cols // 2] = True
    res = check_instance(inst)
    assert res.status == "INFEASIBLE" and "A to B" in res.reasons[0]


def test_too_few_stop_cells_is_infeasible():
    inst = fixtures.hand_t()
    inst.K = 3                                   # only X and Y can hold a stop
    res = check_instance(inst)
    assert res.status == "INFEASIBLE" and res.info["legal_stop_cells"] == 2
    inst.k_mode = "at_most"
    assert check_instance(inst).ok


def test_walking_limit_can_make_it_infeasible():
    inst = fixtures.hand_t()
    inst.passengers = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 4.0], [-0.4, 2.4, 1.0]])
    inst.options = Options(walk_to_B_allowed=False, walk_limit=0.5)
    res = check_instance(inst)
    assert res.status == "INFEASIBLE" and res.info["stranded_passengers"] == 1
    inst.options = Options(walk_to_B_allowed=True, walk_limit=0.6)   # 0.57 from B: may walk there
    assert check_instance(inst).ok


def test_unsupported_settings_are_reported_not_ignored():
    inst = fixtures.hand_t()
    assert unsupported_features(inst) == []
    inst.k_mode = "at_most"
    inst.options = Options(walk_metric="grid", A_is_stop=True, end_is_absorbing=False)
    assert len(unsupported_features(inst)) == 4


# ---------------------------------------------------------------- the bus network
def _dijkstra(inst, source):
    cost = grid.edge_cost(inst)
    dist = {tuple(source): 0.0}
    heap = [(0.0, tuple(source))]
    absorbing = tuple(inst.B) if inst.options.end_is_absorbing else None
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d > dist[(r, c)] or (r, c) == absorbing:
            continue
        for k, (dr, dc) in enumerate(busopt.DIRS):
            w = cost[k, r, c]
            if np.isfinite(w) and d + w < dist.get((r + dr, c + dc), np.inf):
                dist[(r + dr, c + dc)] = d + w
                heapq.heappush(heap, (d + w, (r + dr, c + dc)))
    return dist


def test_hand_instance_matches_the_hand_calculation():
    inst = load_instance(os.path.join(INSTANCES, "hand_t"))
    expected = json.loads((Path(INSTANCES) / "hand_t" / "expected.json").read_text(encoding="utf-8"))
    assert check_feasibility(inst).ok
    legal = grid.legal_stop_cells(inst)
    assert sorted(map(tuple, np.argwhere(legal).tolist())) == [(0, 1), (1, 1)]
    allowed = grid.move_allowed(inst)
    assert not allowed[3, 0, 0], "the diagonal A -> Y would cut a corner"
    for beta_key, beta in (("beta=1", 1.0), ("beta=3", 3.0)):
        for name in ("X", "Y"):
            s = tuple(expected[name])
            drive = _dijkstra(inst, inst.A)[s] + _dijkstra(inst, s)[tuple(inst.B)]
            p = inst.passengers
            walk = inst.gamma_walk * float((p[:, 2] * np.hypot(p[:, 0] - s[0], p[:, 1] - s[1])).sum()) * inst.cell_size
            assert drive == expected["driving_raw"][name] and walk == expected["walking"][name]
            assert inst.stop_cost[s] + beta * drive + walk == expected["total"][beta_key][name]


def test_edge_costs_use_cell_size_and_sqrt2():
    inst = fixtures.hand_t()
    inst.bus_forbidden = np.zeros((2, 3), dtype=bool)
    inst.drive_cost = np.array([[1.0, 2.0, 4.0], [3.0, 5.0, 7.0]])
    inst.cell_size = 2.5
    cost = grid.edge_cost(inst)
    assert cost[2, 0, 0] == 2.5 * 1.5                      # east from (0, 0): mean of 1 and 2
    assert cost[3, 0, 0] == 2.5 * np.sqrt(2.0) * 3.0       # south-east: mean of 1 and 5
    assert np.isinf(cost[0, 0, 0]) and np.isinf(cost[6, 0, 0])   # off the grid


def test_one_way_blocks_the_reverse_direction():
    inst = fixtures.hand_t()
    mask = np.full((2, 3), 255, dtype=np.uint8)
    mask[0, :] &= np.uint8(~((1 << 5) | (1 << 6) | (1 << 7)) & 255)   # top row: never westwards
    inst.drive_exit_mask = mask
    allowed = grid.move_allowed(inst)
    assert allowed[2, 0, 0] and not allowed[6, 0, 1]
    assert check_instance(inst).ok
    assert not grid.reach_forward(inst, (0, 1))[0, 0]
    mask[0, :] = np.uint8(255 & ~((1 << 1) | (1 << 2) | (1 << 3)))    # never eastwards: B is cut off
    assert check_instance(inst).status == "INFEASIBLE"


def test_b_is_absorbing():
    # A B Z in one row: Z can only be reached through B, so it cannot hold a stop
    inst = Instance(rows=1, cols=3, cell_size=1.0, drive_cost=np.ones((1, 3)), stop_cost=np.ones((1, 3)),
                    bus_forbidden=np.zeros((1, 3), dtype=bool), stop_forbidden=np.zeros((1, 3), dtype=bool),
                    A=(0, 0), B=(0, 1), passengers=np.zeros((0, 3)), K=1, beta_bus=1.0, gamma_walk=1.0).validate()
    assert grid.legal_stop_cells(inst).tolist() == [[True, True, False]]
    inst.options = Options(end_is_absorbing=False)
    assert grid.legal_stop_cells(inst).tolist() == [[True, True, True]]
    inst.options = Options(stops_on_endpoints=False)
    assert grid.legal_stop_cells(inst).tolist() == [[False, False, False]]
    assert check_instance(inst).status == "INFEASIBLE"


# ---------------------------------------------------------------- numbers
def test_fixed_point_rounding_rule():
    assert to_fixed(0.0005, 1000) == 1 and to_fixed(0.0025, 1000) == 3      # ties go up; np.rint gives 0 and 2
    assert to_fixed(np.array([2.5, 3.5, 2.4999999]), 1).tolist() == [3, 4, 2]
    assert to_fixed(np.array([1.25]), 1000).dtype == np.int64
    with pytest.raises(TypeError):
        to_fixed(np.float32(1.5), 1000)
    with pytest.raises(ValueError):
        to_fixed(-1.0, 1000)


def test_float32_coordinates_can_change_a_rounded_cost():
    """Why raw data stays float64: find a walking cost whose fixed-point value differs in float32."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 14, size=(20000, 2))
    s = np.array([3.0, 7.0])
    d64 = np.hypot(p[:, 0] - s[0], p[:, 1] - s[1])
    p32 = p.astype(np.float32)
    d32 = np.hypot(p32[:, 0] - np.float32(3.0), p32[:, 1] - np.float32(7.0)).astype(np.float64)
    assert (to_fixed(d64, 1000) != to_fixed(d32, 1000)).any()


def test_snapping_passengers_to_cell_centres_changes_the_walking_cost():
    inst = load_instance(os.path.join(INSTANCES, "town_frac25"))
    p = inst.passengers
    assert inst.cell_size == 2.5 and (p[:, :2] != np.round(p[:, :2])).any()
    assert len(np.unique(p[:, :2], axis=0)) < len(p)
    s = np.argwhere(grid.legal_stop_cells(inst))[0]
    raw = to_fixed(p[:, 2] * np.hypot(p[:, 0] - s[0], p[:, 1] - s[1]) * inst.cell_size, 1000).sum()
    q = np.round(p[:, :2])
    snapped = to_fixed(p[:, 2] * np.hypot(q[:, 0] - s[0], q[:, 1] - s[1]) * inst.cell_size, 1000).sum()
    assert raw != snapped


# ---------------------------------------------------------------- drawing and the command line
def test_plot_and_command_line(tmp_path, capsys):
    folder, png = str(tmp_path / "town"), str(tmp_path / "town.png")
    assert cli_main(["generate", "--seed", "4", "--rows", "20", "--cols", "24", "--passengers", "30",
                     "--k", "3", "--one-way", "1", "--out", folder]) == 0
    assert cli_main(["check", folder]) == 0
    assert cli_main(["plot", folder, "--out", png]) == 0
    assert os.path.getsize(png) > 5000
    shutil.copytree(folder, str(tmp_path / "bad"))
    os.remove(os.path.join(str(tmp_path / "bad"), "passengers.npy"))
    assert cli_main(["check", str(tmp_path / "bad")]) == 2
    out = capsys.readouterr().out
    assert "INVALID_INPUT" in out and "passengers" in out
