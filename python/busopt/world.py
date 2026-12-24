"""A procedural 3D town: the "world" that problems are abstracted from.

The world is continuous and metric (x east, y north, z up, metres). It holds
  * terrain: a digital elevation model sampled every `res_m`, with a river valley;
  * water (a meandering river), a railway with a station, parks;
  * a street network with a hierarchy (arterial, collector, local, narrow local, alley, footpath),
    curved 3D centre lines, bridges, level crossings, one-way streets, dead ends;
  * buildings with footprint, height (floors), use and population, each fronting a street.

Nothing here knows about buses, stops or passengers: see abstraction.py.
The same parameters always give the same world (one numpy Generator, no hash-order dependence).
"""
from __future__ import annotations

import heapq
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ARTERIAL, COLLECTOR, LOCAL, NARROW, ALLEY, FOOTPATH = range(6)
CLASS_NAMES = ("arterial", "collector", "local", "narrow local", "alley", "footpath")
CLASS_WIDTH = (30.0, 18.0, 10.0, 6.0, 4.0, 2.5)        # metres, kerb to kerb
FLAG_BRIDGE, FLAG_RAIL, FLAG_STAIRS, FLAG_TUNNEL = 1, 2, 4, 8   # RAIL = level crossing, TUNNEL = underpass
SIGNAL_NONE, SIGNAL_PLAIN, SIGNAL_NO_LEFT = 0, 1, 2
WORLD_VERSION = 1


@dataclass(frozen=True)
class WorldParams:
    seed: int = 0
    size_m: float = 5000.0        # the world is size_m x size_m
    res_m: float = 5.0            # sampling of terrain and of road centre lines
    block_m: float = 100.0        # typical distance between street junctions
    relief_m: float = 90.0        # height difference between valley floor and the highest hills
    n_centres: int = 3
    river: bool = True
    rail: bool = True


class _Field:
    """Smooth random field: cubic interpolation of a coarse grid of normal deviates."""

    def __init__(self, rng, size: float, wavelength: float):
        self.w = float(wavelength)
        m = int(np.ceil(size / wavelength)) + 4
        self.g = rng.normal(size=(m, m))

    def at(self, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return ndimage.map_coordinates(self.g, [y / self.w + 1.5, x / self.w + 1.5], order=3, mode="nearest")


@dataclass
class World:
    params: WorldParams
    dem: np.ndarray            # (n, n) float64, dem[iy, ix] = ground height at (ix * res, iy * res)
    water: np.ndarray          # (n, n) bool
    rail_mask: np.ndarray      # (n, n) bool
    park: np.ndarray           # (n, n) bool
    density: np.ndarray        # (n, n) float64 in [0, 1]: how urban the place is (also drives land value)
    node_xyz: np.ndarray       # (Nn, 3) junctions and street ends
    node_signal: np.ndarray    # (Nn,) uint8: SIGNAL_NONE, SIGNAL_PLAIN, SIGNAL_NO_LEFT (no left turn off an arterial)
    edge_uv: np.ndarray        # (Ne, 2) int32
    edge_class: np.ndarray     # (Ne,) uint8
    edge_width: np.ndarray     # (Ne,) float64
    edge_oneway: np.ndarray    # (Ne,) int8: 0 two-way, +1 only u -> v, -1 only v -> u (vehicles; walking is two-way)
    edge_flags: np.ndarray     # (Ne,) uint8: FLAG_BRIDGE | FLAG_RAIL | FLAG_STAIRS
    edge_ptr: np.ndarray       # (Ne + 1,) int64 into edge_xyz
    edge_xyz: np.ndarray       # (S, 3) centre line samples, from u to v
    bld_xy: np.ndarray         # (Nb, 2) centre of the footprint
    bld_size: np.ndarray       # (Nb, 2) frontage, depth
    bld_angle: np.ndarray      # (Nb,) direction of the frontage, radians
    bld_floors: np.ndarray     # (Nb,) int32
    bld_pop: np.ndarray        # (Nb,) int32 residents
    bld_edge: np.ndarray       # (Nb,) int32 street the door opens to
    bld_s: np.ndarray          # (Nb,) float64 position of the door along that street (metres from u)
    bld_side: np.ndarray       # (Nb,) int8: +1 left of the direction u -> v, -1 right
    river_xy: np.ndarray       # (R, 2) centre line (empty without a river)
    rail_xy: np.ndarray        # (Q, 2)
    station_xy: np.ndarray     # (2,)
    centres: np.ndarray        # (k, 3): x, y, strength

    # ------------------------------------------------------------------ helpers
    @property
    def n(self) -> int:
        return self.dem.shape[0]

    def polyline(self, e: int) -> np.ndarray:
        return self.edge_xyz[self.edge_ptr[e]:self.edge_ptr[e + 1]]

    def raster(self, a: np.ndarray, x, y, order: int = 1):
        r = self.params.res_m
        return ndimage.map_coordinates(a, [np.asarray(y, dtype=np.float64) / r, np.asarray(x, dtype=np.float64) / r],
                                       order=order, mode="nearest")

    def z_at(self, x, y):
        scalar = np.ndim(x) == 0
        z = self.raster(self.dem, np.atleast_1d(x), np.atleast_1d(y))
        return float(z[0]) if scalar else z

    def summary(self) -> dict:
        length = np.array([_length(self.polyline(e)) for e in range(len(self.edge_uv))])
        return {
            "size_m": self.params.size_m, "res_m": self.params.res_m,
            "elevation_range_m": [float(self.dem.min()), float(self.dem.max())],
            "water_share": float(self.water.mean()), "park_share": float(self.park.mean()),
            "junctions": int(len(self.node_xyz)), "street_segments": int(len(self.edge_uv)),
            "km_by_class": {CLASS_NAMES[c]: float(length[self.edge_class == c].sum() / 1000) for c in range(6)},
            "bridges": int(((self.edge_flags & FLAG_BRIDGE) > 0).sum()),
            "level_crossings": int(((self.edge_flags & FLAG_RAIL) > 0).sum()),
            "underpasses": int(((self.edge_flags & FLAG_TUNNEL) > 0).sum()),
            "signals": int((self.node_signal > 0).sum()),
            "one_way_segments": int((self.edge_oneway != 0).sum()),
            "buildings": int(len(self.bld_xy)), "residents": int(self.bld_pop.sum()),
        }


def _length(p: np.ndarray) -> float:
    return float(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum())


def _route(n_nodes, adj, cost, src, dst, turn_pen):
    """Least-cost path on the planning lattice with a penalty for changing direction.
    adj[u] = list of (v, edge id, direction code). Returns the list of edge ids."""
    best = {(src, -1): 0.0}
    heap = [(0.0, src, -1)]
    prev = {}
    while heap:
        d, u, din = heapq.heappop(heap)
        if d > best.get((u, din), np.inf):
            continue
        if u == dst:
            out, key = [], (u, din)
            while key in prev:
                key, e = prev[key]
                out.append(e)
            return out[::-1]
        for v, e, dcode in adj[u]:
            c = cost[e]
            if not np.isfinite(c):
                continue
            nd = d + c + (turn_pen if din not in (-1, dcode) else 0.0)
            if nd < best.get((v, dcode), np.inf):
                best[(v, dcode)] = nd
                prev[(v, dcode)] = ((u, din), e)
                heapq.heappush(heap, (nd, v, dcode))
    return None


def generate_world(params: WorldParams = WorldParams()) -> World:
    p = params
    size, res, block = float(p.size_m), float(p.res_m), float(p.block_m)
    n = int(round(size / res)) + 1
    m = int(round(block / res))
    nb = int(round(size / block))
    if m < 4 or m % 2 or nb < 6:
        raise ValueError("block_m / res_m must be an even number >= 4 and size_m / block_m >= 6")
    if abs(nb * block - size) > 1e-9 or abs(m * res - block) > 1e-9:
        raise ValueError("size_m must be a multiple of block_m, and block_m a multiple of res_m")
    rng = np.random.default_rng(p.seed)
    axis = np.arange(n) * res
    X, Y = np.meshgrid(axis, axis)

    # ---------------------------------------------------------------- river and railway (centre lines)
    t = np.linspace(0.0, 1.0, int(size / res) * 2 + 1)
    base = size * rng.uniform(0.35, 0.65)
    a1, a2 = size * rng.uniform(0.05, 0.10), size * rng.uniform(0.015, 0.035)
    f1, f2, ph1, ph2 = rng.uniform(0.8, 1.5), rng.uniform(2.5, 4.0), rng.uniform(0, 1), rng.uniform(0, 1)
    wave1 = a1 * np.sin(2 * np.pi * (f1 * t + ph1))
    course = base + wave1 + a2 * np.sin(2 * np.pi * (f2 * t + ph2))
    flip = bool(rng.random() < 0.5)                      # the river runs west-east or south-north

    def line(along, across):
        return np.column_stack([across, along]) if flip else np.column_stack([along, across])

    river_xy = line(t * size, np.clip(course, 0.08 * size, 0.92 * size))
    rail_side = 1.0 if base < 0.5 * size else -1.0
    rail_off = rail_side * size * rng.uniform(0.14, 0.2)
    rail_xy = line(t * size, np.clip(base + 0.5 * wave1 + rail_off, 0.05 * size, 0.95 * size))
    k_st = int(rng.uniform(0.4, 0.6) * (len(t) - 1))
    station_xy = rail_xy[k_st].copy()

    def near_line(xy, half_width):
        mask = np.ones((n, n), dtype=bool)
        ix = np.clip(np.round(xy[:, 0] / res).astype(int), 0, n - 1)
        iy = np.clip(np.round(xy[:, 1] / res).astype(int), 0, n - 1)
        mask[iy, ix] = False
        dist = ndimage.distance_transform_edt(mask) * res
        return dist, dist <= half_width

    if p.river:
        d_river, water = near_line(river_xy, min(28.0, size / 60.0))
    else:
        d_river, water = np.full((n, n), size), np.zeros((n, n), dtype=bool)
        river_xy = np.zeros((0, 2))
    if p.rail:
        _d, rail_mask = near_line(rail_xy, 9.0)
    else:
        rail_mask = np.zeros((n, n), dtype=bool)
        rail_xy = np.zeros((0, 2))

    # ---------------------------------------------------------------- terrain
    noise = np.zeros((n, n))
    for wl, amp in ((0.5 * size, 1.0), (0.25 * size, 0.5), (0.12 * size, 0.22), (0.06 * size, 0.1), (150.0, 0.03)):
        noise += amp * _Field(rng, size, max(wl, 4 * res)).at(X, Y)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    rise = np.clip(d_river / (0.22 * size), 0.0, 1.0)
    rise = rise * rise * (3 - 2 * rise)                   # smooth step: flat valley floor, hills further out
    dem = p.relief_m * noise * (0.1 + 0.9 * rise) + 2.0
    dem[water] -= 2.0
    dem = ndimage.gaussian_filter(dem, 1.0)

    # ---------------------------------------------------------------- centres, density, parks
    centres = [(float(station_xy[0]) + rng.uniform(-150, 150), float(station_xy[1]) - rail_side * 180.0 *
                (0.0 if flip else 1.0), 1.0)]
    if flip:
        centres[0] = (float(station_xy[0]) - rail_side * 180.0, float(station_xy[1]) + rng.uniform(-150, 150), 1.0)
    tries = 0
    while len(centres) < p.n_centres and tries < 500:
        tries += 1
        cx, cy = rng.uniform(0.15, 0.85, size=2) * size
        if all(np.hypot(cx - c[0], cy - c[1]) > 0.28 * size for c in centres):
            centres.append((float(cx), float(cy), 0.7))
    density = np.full((n, n), 0.06)
    for k, (cx, cy, amp) in enumerate(centres):
        sigma = (0.17 if k == 0 else 0.11) * size
        density = np.maximum(density, amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma * sigma)))
    density = np.clip(density * (0.75 + 0.5 * (_Field(rng, size, 0.1 * size).at(X, Y) * 0.25 + 0.5)), 0.0, 1.0)
    density[water] = 0.0
    park = np.zeros((n, n), dtype=bool)
    for _ in range(max(1, int(round((size / 1000.0) ** 2 / 4)))):
        cx, cy = rng.uniform(0.12, 0.88, size=2) * size
        ra, rb, ang = rng.uniform(70, 170), rng.uniform(70, 170), rng.uniform(0, np.pi)
        u = (X - cx) * np.cos(ang) + (Y - cy) * np.sin(ang)
        v = -(X - cx) * np.sin(ang) + (Y - cy) * np.cos(ang)
        park |= (u / ra) ** 2 + (v / rb) ** 2 <= 1.0
    park &= ~water & ~rail_mask

    # ---------------------------------------------------------------- warped street lattice
    wx_big, wy_big = _Field(rng, size, 0.3 * size), _Field(rng, size, 0.3 * size)
    wx_small, wy_small = _Field(rng, size, 4 * block), _Field(rng, size, 4 * block)
    amp_big, amp_small = 0.045 * size, 0.25 * block

    def warp(bx, by):
        # the displacement is bounded by amp_big + amp_small and fades out towards the map border,
        # so warped points stay inside the map and the lattice never folds over
        edge = np.minimum(np.minimum(bx, size - bx), np.minimum(by, size - by))
        win = np.clip(edge / (1.5 * (amp_big + amp_small)), 0.0, 1.0)
        dx = amp_big * np.tanh(wx_big.at(bx, by)) + amp_small * np.tanh(wx_small.at(bx, by))
        dy = amp_big * np.tanh(wy_big.at(bx, by)) + amp_small * np.tanh(wy_small.at(bx, by))
        return bx + win * dx, by + win * dy

    def lat(i, j):
        return i * (nb + 1) + j

    lat_n = (nb + 1) ** 2
    e_u, e_v, e_dir, e_line = [], [], [], []
    for i in range(nb + 1):
        for j in range(nb + 1):
            if i < nb:
                e_u.append(lat(i, j)); e_v.append(lat(i + 1, j)); e_dir.append(0); e_line.append(("h", j))
            if j < nb:
                e_u.append(lat(i, j)); e_v.append(lat(i, j + 1)); e_dir.append(1); e_line.append(("v", i))
    e_u, e_v, e_dir = np.array(e_u), np.array(e_v), np.array(e_dir)
    n_lat_e = len(e_u)
    bi, bj = np.divmod(np.arange(lat_n), nb + 1)
    base_x, base_y = bi * block, bj * block
    frac = np.linspace(0.0, 1.0, m + 1)

    def sample(bx0, by0, bx1, by1):
        bx = bx0[:, None] + (bx1 - bx0)[:, None] * frac[None, :]
        by = by0[:, None] + (by1 - by0)[:, None] * frac[None, :]
        return warp(bx, by)

    sx, sy = sample(base_x[e_u], base_y[e_u], base_x[e_v], base_y[e_v])

    def attrs(sx, sy):
        z = ndimage.map_coordinates(dem, [sy / res, sx / res], order=1, mode="nearest")
        seg = np.maximum(np.hypot(np.diff(sx, axis=1), np.diff(sy, axis=1)), 1e-9)
        zs = ndimage.uniform_filter1d(z, 5, axis=1, mode="nearest")
        grade = np.abs(np.diff(zs, axis=1)) / seg
        iy = np.clip(np.round(sy / res).astype(int), 0, n - 1)
        ix = np.clip(np.round(sx / res).astype(int), 0, n - 1)
        mid = sx.shape[1] // 2
        return dict(z=z, length=seg.sum(axis=1), grade=grade.max(axis=1), wet=water[iy, ix].any(axis=1),
                    rail=rail_mask[iy, ix].any(axis=1), park=park[iy, ix].mean(axis=1),
                    dens=density[iy[:, mid], ix[:, mid]])

    at = attrs(sx, sy)
    adj = [[] for _ in range(lat_n)]
    for e in range(n_lat_e):
        adj[e_u[e]].append((int(e_v[e]), e, int(e_dir[e])))
        adj[e_v[e]].append((int(e_u[e]), e, int(e_dir[e])))

    def nearest_node(x, y):
        nx, ny = warp(base_x.astype(float), base_y.astype(float))
        return int(np.argmin((nx - x) ** 2 + (ny - y) ** 2))

    cls = np.full(n_lat_e, 255, dtype=np.uint8)

    def plan(cost, src, dst, c, turn):
        path = _route(lat_n, adj, cost, src, dst, turn)
        if path:
            for e in path:
                cls[e] = min(cls[e], c)
        return path

    def planning_cost(max_grade, bridge, crossing):
        c = at["length"] * (1.0 + (at["grade"] / 0.05) ** 2) + bridge * block * at["wet"] + crossing * block * at["rail"]
        c[(at["grade"] > max_grade) | (at["park"] > 0.3)] = np.inf
        return c

    c_art = planning_cost(0.10, 14.0, 5.0)
    hubs = [nearest_node(cx, cy) for cx, cy, _ in centres]
    mid = nb // 2
    gates = [lat(0, int(rng.integers(mid - 3, mid + 4))), lat(nb, int(rng.integers(mid - 3, mid + 4))),
             lat(int(rng.integers(mid - 3, mid + 4)), 0), lat(int(rng.integers(mid - 3, mid + 4)), nb)]
    for gate in gates:                                   # arterials: from each side of the map to the main centre
        plan(c_art, gate, hubs[0], ARTERIAL, 6 * block)
    for h in hubs[1:]:                                   # and between centres
        plan(np.where(cls == ARTERIAL, 0.3 * c_art, c_art), h, hubs[0], ARTERIAL, 6 * block)
    c_col = planning_cost(0.12, 9.0, 4.0)
    picks, tries = [], 0
    want = max(3, int(round((size / 1000.0) ** 2 * 0.9)))
    while len(picks) < want and tries < 4000:
        tries += 1
        i, j = int(rng.integers(1, nb)), int(rng.integers(1, nb))
        x0, y0 = warp(np.array([i * block]), np.array([j * block]))
        ix, iy = min(n - 1, int(round(x0[0] / res))), min(n - 1, int(round(y0[0] / res)))
        if water[iy, ix] or park[iy, ix] or rng.random() > 0.25 + density[iy, ix]:
            continue
        if all(abs(i - a) + abs(j - b) >= 5 for a, b in picks):
            picks.append((i, j))
    for i, j in picks:
        plan(np.where(cls <= COLLECTOR, 0.25 * c_col, c_col), lat(i, j), hubs[0], COLLECTOR, 3 * block)

    # local streets: denser where the town is denser; never across water, rail or parks, never very steep
    keep_p = 0.22 + 0.78 * np.clip(at["dens"] / 0.55, 0.0, 1.0)
    local_ok = (~at["wet"]) & (~at["rail"]) & (at["park"] < 0.15) & (at["grade"] <= 0.16)
    is_local = (cls == 255) & local_ok & (rng.random(n_lat_e) < keep_p)
    cls[is_local] = LOCAL
    cls[(cls == LOCAL) & (rng.random(n_lat_e) < 0.28)] = NARROW
    flags = np.zeros(n_lat_e, dtype=np.uint8)
    flags[(cls <= COLLECTOR) & at["wet"]] |= FLAG_BRIDGE
    flags[(cls == ARTERIAL) & at["rail"] & ~at["wet"]] |= FLAG_TUNNEL      # arterials pass under the railway
    flags[(cls == COLLECTOR) & at["rail"] & ~at["wet"]] |= FLAG_RAIL        # collectors use a level crossing

    # footpaths: park paths, stairs on steep ground, a few footbridges over the river and the railway
    path_p = rng.random(n_lat_e)
    cls[(cls == 255) & (at["park"] >= 0.15) & ~at["wet"] & ~at["rail"]] = FOOTPATH
    stairs = (cls == 255) & ~at["wet"] & ~at["rail"] & (at["grade"] > 0.16) & (at["grade"] < 0.45) & (path_p < 0.5)
    cls[stairs] = FOOTPATH
    flags[stairs] |= FLAG_STAIRS
    for kind, flag in (("wet", FLAG_BRIDGE), ("rail", FLAG_RAIL)):
        cand = np.flatnonzero((cls == 255) & at[kind] & (at["dens"] > 0.2) & ~(at["wet"] & at["rail"]))
        other = flag | (FLAG_TUNNEL if kind == "rail" else 0)
        taken = [(bi[e_u[e]], bj[e_u[e]]) for e in np.flatnonzero((flags & other) > 0)]
        for e in cand[np.argsort(-at["dens"][cand], kind="stable")]:
            here = (bi[e_u[e]], bj[e_u[e]])
            if all(abs(here[0] - a) + abs(here[1] - b) >= 5 for a, b in taken):
                cls[e] = FOOTPATH
                flags[e] |= flag
                taken.append(here)

    # keep the part that hangs together with the main centre
    kept = np.flatnonzero(cls != 255)
    g = coo_matrix((np.ones(len(kept)), (e_u[kept], e_v[kept])), shape=(lat_n, lat_n))
    _nc, comp = connected_components(g, directed=False)
    cls[(cls != 255) & (comp[e_u] != comp[hubs[0]])] = 255

    # one-way streets: whole lattice lines of local streets in the denser parts
    oneway = np.zeros(n_lat_e, dtype=np.int8)
    line_dir = {}
    for e in np.flatnonzero((cls == LOCAL) | (cls == NARROW)):
        key = e_line[e]
        if key not in line_dir:
            line_dir[key] = 0 if rng.random() > 0.3 else (1 if rng.random() < 0.5 else -1)
        if at["dens"][e] > 0.3:
            oneway[e] = line_dir[key]

    # ---------------------------------------------------------------- final node and edge lists (alleys split edges)
    wxn, wyn = warp(base_x.astype(float), base_y.astype(float))
    nodes = [(float(wxn[k]), float(wyn[k])) for k in range(lat_n)]
    mid_node = {}
    alleys = []
    edge_index = {}
    for e in range(n_lat_e):
        edge_index[(int(e_u[e]), int(e_v[e]))] = e
    road = cls <= ALLEY
    for i in range(nb):
        for j in range(nb):
            dens = density[min(n - 1, int((j + 0.5) * block / res)), min(n - 1, int((i + 0.5) * block / res))]
            if dens < 0.5 or rng.random() > 0.3:
                continue
            if rng.random() < 0.5:
                ea, eb = edge_index[(lat(i, j), lat(i + 1, j))], edge_index[(lat(i, j + 1), lat(i + 1, j + 1))]
                b0, b1 = ((i + 0.5) * block, j * block), ((i + 0.5) * block, (j + 1) * block)
            else:
                ea, eb = edge_index[(lat(i, j), lat(i, j + 1))], edge_index[(lat(i + 1, j), lat(i + 1, j + 1))]
                b0, b1 = (i * block, (j + 0.5) * block), ((i + 1) * block, (j + 0.5) * block)
            if not (road[ea] and road[eb]) or (flags[ea] | flags[eb]):
                continue
            ax, ay = sample(np.array([b0[0]]), np.array([b0[1]]), np.array([b1[0]]), np.array([b1[1]]))
            a_at = attrs(ax, ay)
            if a_at["wet"][0] or a_at["rail"][0] or a_at["park"][0] > 0 or a_at["grade"][0] > 0.16:
                continue
            for e in (ea, eb):
                if e not in mid_node:
                    mid_node[e] = len(nodes)
                    nodes.append((float(sx[e, m // 2]), float(sy[e, m // 2])))
            alleys.append((mid_node[ea], mid_node[eb], ax[0], ay[0], a_at["z"][0]))

    out_uv, out_cls, out_one, out_flag, out_poly = [], [], [], [], []

    def add(u, v, c, one, flag, px, py, pz):
        if flag & FLAG_BRIDGE:                           # a bridge deck runs straight between its abutments
            pz = np.linspace(pz[0], pz[-1], len(pz))
        out_uv.append((u, v)); out_cls.append(c); out_one.append(one); out_flag.append(flag)
        out_poly.append(np.column_stack([px, py, pz]))

    for e in np.flatnonzero(cls != 255):
        u, v = int(e_u[e]), int(e_v[e])
        if e in mid_node:
            h = m // 2
            add(u, mid_node[e], cls[e], oneway[e], flags[e], sx[e, :h + 1], sy[e, :h + 1], at["z"][e, :h + 1])
            add(mid_node[e], v, cls[e], oneway[e], flags[e], sx[e, h:], sy[e, h:], at["z"][e, h:])
        else:
            add(u, v, cls[e], oneway[e], flags[e], sx[e], sy[e], at["z"][e])
    for u, v, ax, ay, az in alleys:
        add(u, v, ALLEY, 0, 0, ax, ay, az)

    used = np.zeros(len(nodes), dtype=bool)
    uv = np.array(out_uv, dtype=np.int64)
    used[uv.ravel()] = True
    remap = np.cumsum(used) - 1
    node_xy = np.array(nodes)[used]
    node_xyz = np.column_stack([node_xy, ndimage.map_coordinates(dem, [node_xy[:, 1] / res, node_xy[:, 0] / res],
                                                                 order=1, mode="nearest")])
    edge_uv = remap[uv].astype(np.int32)
    edge_class = np.array(out_cls, dtype=np.uint8)
    edge_ptr = np.concatenate([[0], np.cumsum([len(q) for q in out_poly])]).astype(np.int64)
    edge_xyz = np.vstack(out_poly)
    edge_width = np.array(CLASS_WIDTH)[edge_class]

    # traffic signals: where two or more main streets (arterial, collector) meet another street
    n_nodes = len(node_xyz)
    veh = edge_class <= NARROW
    deg = np.bincount(edge_uv[veh].ravel(), minlength=n_nodes)
    main = np.bincount(edge_uv[edge_class <= COLLECTOR].ravel(), minlength=n_nodes)
    art = np.bincount(edge_uv[edge_class == ARTERIAL].ravel(), minlength=n_nodes)
    node_signal = np.where((deg >= 3) & ((main >= 3) | ((art >= 2) & (deg >= 4))), SIGNAL_PLAIN, SIGNAL_NONE)
    no_left = (node_signal == SIGNAL_PLAIN) & (art >= 2) & (rng.random(n_nodes) < 0.25)
    node_signal = np.where(no_left, SIGNAL_NO_LEFT, node_signal).astype(np.uint8)

    # ---------------------------------------------------------------- buildings
    occupied = water | park
    occupied |= ndimage.binary_dilation(rail_mask, iterations=2)
    for c in range(6):
        sel = np.flatnonzero(edge_class == c)
        if len(sel) == 0:
            continue
        mask = np.ones((n, n), dtype=bool)
        pts = np.vstack([out_poly[e][:, :2] for e in sel])
        mask[np.clip(np.round(pts[:, 1] / res).astype(int), 0, n - 1),
             np.clip(np.round(pts[:, 0] / res).astype(int), 0, n - 1)] = False
        occupied |= ndimage.distance_transform_edt(mask) * res <= CLASS_WIDTH[c] / 2 + 1.5
    gy, gx = np.gradient(dem, res)
    slope = np.hypot(gx, gy)
    b_rows = []
    for e in range(len(edge_uv)):
        c = int(edge_class[e])
        if c == FOOTPATH or out_flag[e]:
            continue
        poly = out_poly[e]
        seg = np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        for side in (1, -1):
            s = rng.uniform(8.0, 16.0)
            while s < total - 8.0:
                k = min(len(seg) - 1, int(np.searchsorted(cum, s) - 1))
                px = np.interp(s, cum, poly[:, 0]); py = np.interp(s, cum, poly[:, 1])
                iy, ix = min(n - 1, int(round(py / res))), min(n - 1, int(round(px / res)))
                dens = density[iy, ix]
                front = float(np.clip(rng.uniform(10.0, 16.0) / (0.35 + dens), 10.0, 42.0))
                depth = float(rng.uniform(10.0, 22.0))
                s_door = s + front / 2
                if s_door > total - 6.0:
                    break
                s += front + rng.uniform(1.0, 5.0)
                if rng.random() < 0.55 * (1.0 - dens):
                    continue                              # an empty lot
                tx, ty = (poly[k + 1, 0] - poly[k, 0]) / seg[k], (poly[k + 1, 1] - poly[k, 1]) / seg[k]
                nx, ny = -ty * side, tx * side            # +1 = left of the direction u -> v
                dx = np.interp(s_door, cum, poly[:, 0]); dy = np.interp(s_door, cum, poly[:, 1])
                off = CLASS_WIDTH[c] / 2 + 3.0 + depth / 2
                cx, cy = dx + nx * off, dy + ny * off
                uu = np.arange(-front / 2 + 1.0, front / 2, 2.5)
                vv = np.arange(-depth / 2 + 1.0, depth / 2, 2.5)
                fx = (cx + uu[:, None] * tx + vv[None, :] * nx).ravel()
                fy = (cy + uu[:, None] * ty + vv[None, :] * ny).ravel()
                if fx.min() < 0 or fy.min() < 0 or fx.max() > size or fy.max() > size:
                    continue
                jy, jx = np.round(fy / res).astype(int), np.round(fx / res).astype(int)
                if occupied[jy, jx].any() or slope[jy, jx].max() > 0.3:
                    continue
                occupied[jy, jx] = True
                floors = 1 + int(rng.poisson(0.8 + 9.0 * dens * dens * (1.5 if c <= COLLECTOR else 1.0)))
                homes = not (dens > 0.55 and rng.random() < 0.45)        # the rest is shops and offices
                pop = int(round(floors * front * depth / 42.0)) if homes else 0
                b_rows.append((cx, cy, front, depth, np.arctan2(ty, tx), floors, pop, e, s_door, side))
    b = np.array(b_rows, dtype=np.float64).reshape(-1, 10)

    return World(
        params=p, dem=dem, water=water, rail_mask=rail_mask, park=park, density=density,
        node_xyz=node_xyz, node_signal=node_signal, edge_uv=edge_uv, edge_class=edge_class, edge_width=edge_width,
        edge_oneway=np.array(out_one, dtype=np.int8), edge_flags=np.array(out_flag, dtype=np.uint8),
        edge_ptr=edge_ptr, edge_xyz=edge_xyz,
        bld_xy=b[:, 0:2].copy(), bld_size=b[:, 2:4].copy(), bld_angle=b[:, 4].copy(),
        bld_floors=b[:, 5].astype(np.int32), bld_pop=b[:, 6].astype(np.int32), bld_edge=b[:, 7].astype(np.int32),
        bld_s=b[:, 8].copy(), bld_side=b[:, 9].astype(np.int8),
        river_xy=river_xy, rail_xy=rail_xy, station_xy=station_xy, centres=np.array(centres),
    )


_ARRAYS = ("dem", "water", "rail_mask", "park", "density", "node_xyz", "node_signal", "edge_uv", "edge_class", "edge_width",
           "edge_oneway", "edge_flags", "edge_ptr", "edge_xyz", "bld_xy", "bld_size", "bld_angle", "bld_floors",
           "bld_pop", "bld_edge", "bld_s", "bld_side", "river_xy", "rail_xy", "station_xy", "centres")


def save_world(world: World, folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, "world.npz"), **{k: getattr(world, k) for k in _ARRAYS})
    with open(os.path.join(folder, "world.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"version": WORLD_VERSION, "params": asdict(world.params), "summary": world.summary()}, fh, indent=2)
        fh.write("\n")


def load_world(folder: str) -> World:
    with open(os.path.join(folder, "world.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("version") != WORLD_VERSION:
        raise ValueError("unknown world version")
    with np.load(os.path.join(folder, "world.npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in _ARRAYS}
    return World(params=WorldParams(**doc["params"]), **arrays)
