"""Synthetic instances that look like a small town.

What a generated map contains:
  * terrain: smooth rough-ground multipliers, crossed by a network of cheap roads (rows and columns);
  * forbidden zones (lakes, closed areas): the bus cannot enter and no stop can be built;
  * optional one-way roads;
  * stop costs: cheap along roads, dearer on rough ground, dearest near the town centre;
  * A and B on roads at opposite sides of the map;
  * passengers with fractional coordinates: most of them live in buildings (many people at exactly
    the same position), the rest are scattered around a few neighbourhood centres.

The same parameters always give the same instance: every random draw comes from one
numpy Generator seeded with `seed`, and nothing depends on hash or dictionary order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .check import check_feasibility
from .instance import DIRS, Instance, Options

_ALL_DIRS = np.uint8(255)


@dataclass(frozen=True)
class GenParams:
    seed: int = 0
    rows: int = 48
    cols: int = 64
    cell_size: float = 1.0
    n_passengers: int = 100
    K: int = 6
    beta_bus: float = 8.0
    gamma_walk: float = 1.0
    n_zones: int = 4                 # forbidden zones
    road_spacing: int = 9            # mean distance between parallel roads, in cells
    n_one_way: int = 0               # how many roads are one-way
    n_neighbourhoods: int = 5
    n_buildings: int = 14
    building_share: float = 0.7      # share of passengers who live in a building (identical coordinates)
    setup_scale: float = 40.0        # typical stop cost
    options: Options = Options()


def _road_lines(rng, n: int, spacing: int) -> list:
    """Road positions along one axis: roughly every `spacing` cells, jittered, never adjacent."""
    lines, pos = [], int(rng.integers(1, max(2, spacing // 2 + 1)))
    while pos < n - 1:
        lines.append(pos)
        pos += int(rng.integers(max(3, spacing - 2), spacing + 3))
    if not lines:
        lines.append(n // 2)
    return lines


def _smooth_field(rng, rows: int, cols: int, bumps: int) -> np.ndarray:
    """Sum of a few Gaussian bumps, scaled to [0, 1]."""
    rr, cc = np.mgrid[0:rows, 0:cols].astype(np.float64)
    f = np.zeros((rows, cols))
    for _ in range(bumps):
        r0, c0 = rng.uniform(0, rows), rng.uniform(0, cols)
        s = rng.uniform(0.12, 0.3) * max(rows, cols)
        f += rng.uniform(0.4, 1.0) * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * s * s))
    f -= f.min()
    top = f.max()
    return f / top if top > 0 else f


def _build(p: GenParams, rng) -> Instance:
    rows, cols = p.rows, p.cols
    rr, cc = np.mgrid[0:rows, 0:cols].astype(np.float64)

    # terrain and roads
    rough = _smooth_field(rng, rows, cols, 6)
    drive = 1.6 + 2.4 * rough                       # off-road multiplier 1.6 .. 4.0
    road_rows, road_cols = _road_lines(rng, rows, p.road_spacing), _road_lines(rng, cols, p.road_spacing)
    is_road = np.zeros((rows, cols), dtype=bool)
    is_road[road_rows, :] = True
    is_road[:, road_cols] = True
    drive[is_road] = 1.0

    # forbidden zones: ellipses that avoid the map border
    forbidden = np.zeros((rows, cols), dtype=bool)
    for _ in range(p.n_zones):
        r0, c0 = rng.uniform(0.15, 0.85) * rows, rng.uniform(0.15, 0.85) * cols
        a, b = rng.uniform(0.05, 0.13) * rows, rng.uniform(0.05, 0.13) * cols
        forbidden |= ((rr - r0) / a) ** 2 + ((cc - c0) / b) ** 2 <= 1.0

    # endpoints: road crossings near the left and the right edge
    def crossing(col_candidates):
        cells = [(r, c) for c in col_candidates for r in road_rows if not forbidden[r, c]]
        if not cells:
            return None
        return cells[int(rng.integers(len(cells)))]

    a_cell, b_cell = crossing(road_cols[:1]), crossing(road_cols[-1:])
    if a_cell is None or b_cell is None or a_cell == b_cell or len(road_cols) < 2:
        return None

    # one-way roads: along such a road the bus may not move against the chosen direction
    exit_mask = None
    if p.n_one_way > 0:
        exit_mask = np.full((rows, cols), _ALL_DIRS, dtype=np.uint8)
        lines = [("row", r) for r in road_rows] + [("col", c) for c in road_cols]
        picks = rng.permutation(len(lines))[:p.n_one_way]
        for i in sorted(int(v) for v in picks):
            kind, pos = lines[i]
            sign = 1 if rng.random() < 0.5 else -1
            banned = np.uint8(0)
            for k, (dr, dc) in enumerate(DIRS):
                if (kind == "row" and dc == -sign) or (kind == "col" and dr == -sign):
                    banned |= np.uint8(1 << k)
            if kind == "row":
                exit_mask[pos, :] &= np.uint8(~banned)
            else:
                exit_mask[:, pos] &= np.uint8(~banned)

    # stop costs
    centre = np.exp(-(((rr - rows / 2) / (0.3 * rows)) ** 2 + ((cc - cols / 2) / (0.3 * cols)) ** 2))
    stop = p.setup_scale * (0.6 + 0.8 * rough + 0.9 * centre) * rng.uniform(0.9, 1.1, size=(rows, cols))
    stop[is_road] *= 0.7
    stop = np.round(stop, 2)

    # passengers
    free = ~forbidden
    centres = []
    while len(centres) < p.n_neighbourhoods:
        r0, c0 = rng.uniform(0, rows - 1), rng.uniform(0, cols - 1)
        if free[int(round(r0)), int(round(c0))]:
            centres.append((r0, c0))
    buildings = []
    while len(buildings) < p.n_buildings:
        r0, c0 = centres[int(rng.integers(len(centres)))]
        r1 = float(np.round(r0 + rng.normal(0, 0.06 * rows), 2))
        c1 = float(np.round(c0 + rng.normal(0, 0.06 * cols), 2))
        if -0.5 <= r1 <= rows - 0.5 and -0.5 <= c1 <= cols - 0.5 and free[int(round(r1)), int(round(c1))]:
            buildings.append((r1, c1))
    pax = np.zeros((p.n_passengers, 3), dtype=np.float64)
    for i in range(p.n_passengers):
        if rng.random() < p.building_share:
            r1, c1 = buildings[int(rng.integers(len(buildings)))]
        else:
            while True:
                r0, c0 = centres[int(rng.integers(len(centres)))]
                r1 = float(r0 + rng.normal(0, 0.09 * rows))
                c1 = float(c0 + rng.normal(0, 0.09 * cols))
                if -0.5 <= r1 <= rows - 0.5 and -0.5 <= c1 <= cols - 0.5 and free[int(round(r1)), int(round(c1))]:
                    break
        pax[i] = (r1, c1, float(rng.choice([1.0, 1.0, 1.0, 1.5, 2.0, 3.0])))

    return Instance(
        rows=int(rows), cols=int(cols), cell_size=float(p.cell_size),
        drive_cost=np.ascontiguousarray(drive, dtype=np.float64),
        stop_cost=np.ascontiguousarray(stop, dtype=np.float64),
        bus_forbidden=forbidden.copy(), stop_forbidden=forbidden.copy(),
        drive_exit_mask=exit_mask,
        A=(int(a_cell[0]), int(a_cell[1])), B=(int(b_cell[0]), int(b_cell[1])),
        passengers=pax, K=int(p.K), k_mode="exact",
        beta_bus=float(p.beta_bus), gamma_walk=float(p.gamma_walk), options=p.options,
    )


def generate(params: GenParams = GenParams(), max_attempts: int = 200) -> Instance:
    """Returns a valid instance that passes the feasibility checks. Deterministic in `params`."""
    if params.rows < 8 or params.cols < 8:
        raise ValueError("the generator needs at least an 8 x 8 grid")
    if params.n_passengers < 0 or params.K < 1:
        raise ValueError("n_passengers must be >= 0 and K >= 1")
    rng = np.random.default_rng(params.seed)
    for _ in range(max_attempts):
        inst = _build(params, rng)  # the generator keeps drawing from the same stream: still deterministic
        if inst is None:
            continue
        inst.validate()
        if check_feasibility(inst).ok:
            return inst
    raise RuntimeError(f"no feasible instance in {max_attempts} attempts for {params}")
