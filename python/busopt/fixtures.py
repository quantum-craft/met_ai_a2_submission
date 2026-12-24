"""The fixed test instances kept in `instances/`.

    python -m busopt.fixtures [instances]     writes them again (the tests check that the stored files are identical)

hand_t        the hand-computable example: roads A-X-B plus a branch X-Y, one stop.
town_frac25   a small generated town with fractional passenger coordinates, coincident passengers,
              a one-way road and a cell size of 2.5.
hand_net      a hand-computable network problem: turn costs, no U-turn, a stop on the wrong side of the street.
town_net      a network problem abstracted from a 1.2 km procedural 3D world.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .abstraction import AbstractParams, abstract
from .generator import GenParams, generate
from .instance import Instance, Options
from .io import save_instance
from .network import NetInstance, save_net_instance
from .world import WorldParams, generate_world

HAND_T_EXPECTED = {
    "note": "one stop; total = setup + beta * driving + gamma * weighted walking; cells are [row, col]",
    "X": [0, 1], "Y": [1, 1],
    "driving_raw": {"X": 4.0, "Y": 8.0},
    "setup": {"X": 1.0, "Y": 3.0},
    "walking": {"X": 12.0, "Y": 3.0},
    "total": {"beta=1": {"X": 17.0, "Y": 14.0}, "beta=3": {"X": 25.0, "Y": 30.0}},
    "tie_at_beta": 1.75,
}

TOWN_FRAC25 = GenParams(seed=7, rows=20, cols=28, cell_size=2.5, n_passengers=40, K=3, n_zones=2,
                        road_spacing=7, n_one_way=1, n_neighbourhoods=3, n_buildings=6)


def hand_t() -> Instance:
    """2 x 3 grid:   A X B      every drivable cell has terrain multiplier 2, so each road segment costs 2
                     # Y #      (# = the bus cannot enter; the diagonal A-Y would cut a corner)"""
    inf = np.inf
    forbidden = np.array([[False, False, False], [True, False, True]])
    return Instance(
        rows=2, cols=3, cell_size=1.0,
        drive_cost=np.full((2, 3), 2.0),
        stop_cost=np.array([[inf, 1.0, inf], [inf, 3.0, inf]]),
        bus_forbidden=forbidden.copy(), stop_forbidden=forbidden.copy(),
        A=(0, 0), B=(0, 2),
        passengers=np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 4.0]]),
        K=1, k_mode="exact", beta_bus=1.0, gamma_walk=3.0,
        options=Options(walk_to_B_allowed=False),
    ).validate()


def town_frac25() -> Instance:
    return generate(TOWN_FRAC25)


HAND_NET_EXPECTED = {
    "note": "street A-X-B (two-way) and a one-way loop X-Y-Z-X. Sites: s0 on A->X, s1 on X->A (the other side of "
            "the same street: no route can serve it, because the bus cannot turn round at A), s2 on Y->Z. "
            "total = setup + beta * (arcs + turns) + gamma * sum of weight * walking",
    "legal_sites": [0, 2],
    "max_sites_on_one_route": 2,
    "drive": {"s0": 20.0, "s2": 51.0, "s0+s2": 51.0},
    "walk": {"p0": {"s0": 55.0, "s2": 155.0, "B": 255.0}, "p1_p2": {"s0": 105.0, "s2": 15.0, "B": 305.0}},
    "total": {"beta=2": {"s0": 600.0, "s2": 492.0, "s0+s2": 322.0}, "beta=10": {"s0": 760.0, "s2": 900.0}},
}

TOWN_NET_WORLD = WorldParams(seed=4, size_m=1200.0)
TOWN_NET = AbstractParams(seed=1, n_passengers=40, n_origins=12, K=3)


def hand_net() -> NetInstance:
    """Bus nodes A X B Y Z. Arcs: 0 A->X, 1 X->A, 2 X->B, 3 B->X (10 each); 4 X->Y, 5 Y->Z, 6 Z->X (7 each)."""
    f8, i4 = np.float64, np.int32
    cost = np.array([10, 10, 10, 10, 7, 7, 7], dtype=f8)
    return NetInstance(
        bus_node_xyz=np.array([[0, 0, 0], [100, 0, 0], [200, 0, 0], [100, 70, 0], [150, 70, 0]], dtype=f8),
        arc_tail=np.array([0, 1, 1, 2, 1, 3, 4], dtype=i4), arc_head=np.array([1, 0, 2, 1, 3, 4, 1], dtype=i4),
        arc_cost=cost, arc_length_m=cost * 10, arc_time_s=cost.copy(),
        # after arc 0: straight on to arc 2, or left into the loop (4). No arc is followed by its own reverse.
        turn_ptr=np.array([0, 2, 2, 2, 4, 5, 6, 8], dtype=np.int64),
        turn_arc=np.array([2, 4, 1, 4, 5, 6, 1, 2], dtype=i4),
        turn_cost=np.array([0, 4, 0, 6, 0, 0, 4, 6], dtype=f8),
        start_node=0, end_node=2,
        site_arc=np.array([0, 1, 5], dtype=i4), site_cost=np.array([30, 5, 20], dtype=f8),
        site_walk_node=np.array([0, 1, 2], dtype=i4),
        site_xyz=np.array([[50, -5, 0], [50, 5, 0], [125, 75, 0]], dtype=f8),
        # walking nodes: 0 kerb of s0, 1 kerb of s1 (across the street), 2 kerb of s2, 3 terminal B, 4 and 5 homes
        walk_node_xyz=np.array([[50, -6, 0], [50, 6, 0], [125, 76, 0], [200, 0, 0], [50, 30, 0], [125, 95, 0]],
                               dtype=f8),
        walk_tail=np.array([4, 1, 1, 0, 5, 2, 0, 3, 2, 0], dtype=i4),
        walk_head=np.array([1, 4, 0, 1, 2, 5, 3, 0, 0, 2], dtype=i4),
        walk_cost=np.array([20, 20, 30, 30, 15, 25, 200, 200, 90, 100], dtype=f8),
        walk_end_node=3,
        pax_walk_node=np.array([4, 5, 5], dtype=i4), pax_weight=np.array([2, 3, 1], dtype=f8),
        pax_access_cost=np.array([5, 0, 0], dtype=f8),
        pax_xyz=np.array([[50, 34, 0], [125, 95, 0], [125, 95, 0]], dtype=f8),
        K=1, beta_bus=2.0, gamma_walk=1.0, source={"note": "hand-made, see expected.json"},
    ).validate()


def town_net():
    """Returns (instance, abstraction report)."""
    return abstract(generate_world(TOWN_NET_WORLD), TOWN_NET)


def write_all(root: str) -> None:
    save_instance(hand_t(), os.path.join(root, "hand_t"))
    with open(os.path.join(root, "hand_t", "expected.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(HAND_T_EXPECTED, fh, indent=2)
        fh.write("\n")
    save_instance(town_frac25(), os.path.join(root, "town_frac25"))
    save_net_instance(hand_net(), os.path.join(root, "hand_net"))
    with open(os.path.join(root, "hand_net", "expected.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(HAND_NET_EXPECTED, fh, indent=2)
        fh.write("\n")
    inst, report = town_net()
    save_net_instance(inst, os.path.join(root, "town_net"))
    with open(os.path.join(root, "town_net", "abstraction_report.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    write_all(sys.argv[1] if len(sys.argv) > 1 else "instances")
    print("written")
