"""From a 3D world to the algorithm input (a NetInstance), with a record of what was kept and what was simplified.

Kept from the world (each one is a constraint or a cost the optimiser must see):
  bus      only streets wide enough for a bus, in the legal direction; no U-turns; no sharp turns into or out of
           narrow streets; banned left turns; turn delays (signals, priority); speed by street class, slowed by
           gradient and by bends; a stop at level crossings; streets too steep for a bus are closed to it.
  stops    one candidate per travel direction every `stride` centre-line samples, on the kerb of that direction;
           none on bridges, in underpasses, on level crossings, near junctions or on steep ground;
           the building cost follows land value, street class, gradient and local conditions.
  walking  along streets and footpaths only; wide streets have two pavements and can be crossed only at junctions
           (with a waiting time); rivers and the railway only where a street, a footbridge or a crossing exists;
           speed depends on the gradient and on the direction (Tobler); stairs are slow.
  people   they live in buildings (many at the same door) and enter the walking network at the door.

Simplified (see `report["simplified"]` for the measured sizes of these errors):
  positions along a street are snapped to the centre-line samples (at most half a sample spacing);
  a junction is a point: turning inside it has a delay but no length; lanes are not modelled;
  delays are averages (no traffic, no signal phases, no time of day); a stopped bus costs no time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra

from .network import (NetInstance, NetOptions, check_net_feasibility, legal_sites, turn_graph, useful_arcs,
                      walk_costs_from, walk_graph)
from .world import (ALLEY, ARTERIAL, CLASS_NAMES, COLLECTOR, FLAG_RAIL, FLAG_STAIRS, FOOTPATH, LOCAL, NARROW,
                    SIGNAL_NO_LEFT, World, _Field)

BUS_SPEED = (13.9, 11.1, 8.3, 5.6)            # m/s by street class: 50, 40, 30, 20 km/h
WALK_FLAT = 1.39                               # m/s, 5 km/h


@dataclass(frozen=True)
class AbstractParams:
    seed: int = 0                     # passengers and local cost variation
    stride: int = 1                   # use every stride-th centre-line sample (1 = the world's resolution)
    n_passengers: int = 100
    n_origins: int = 35               # passengers are spread over this many buildings (several per building)
    K: int = 8
    beta_bus: float = 20.0            # cost of one unit of driving cost
    gamma_walk: float = 1.0           # cost of one unit of walking cost per unit of passenger weight
    drive_metric: str = "time"        # "time": seconds, with turn delays; "length": metres, turns only allowed or not
    min_width_two_way: float = 9.0    # a bus needs this much carriageway on a two-way street
    min_width_one_way: float = 5.5
    max_bus_grade: float = 0.12
    max_stop_grade: float = 0.06
    junction_clearance_m: float = 25.0
    stops_on_endpoints: bool = True   # the terminals A and B have candidate stops of their own
    setup_base: float = 600.0
    start_xy: tuple | None = None     # default: the arterial gate at the map border farthest from the end
    end_xy: tuple | None = None       # default: the junction nearest to the railway station
    options: NetOptions = NetOptions()
    k_mode: str = "exact"


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def walk_speed(grade):
    """Tobler's hiking function: 5 km/h on the flat, fastest slightly downhill, slower on any steep slope."""
    return 1.6667 * np.exp(-3.5 * np.abs(grade + 0.05))


def abstract(world: World, params: AbstractParams = AbstractParams()):
    """Returns (NetInstance, report). Deterministic in (world, params)."""
    p = params
    if p.drive_metric not in ("time", "length"):
        raise ValueError("drive_metric must be 'time' or 'length'")
    if p.stride < 1 or p.n_passengers < 0 or p.K < 0 or (p.K == 0 and p.k_mode != "at_most"):
        raise ValueError("stride >= 1, n_passengers >= 0 and a valid station cap are required")
    rng = np.random.default_rng(p.seed)
    n_edges, n_nodes = len(world.edge_uv), len(world.node_xyz)
    cls, width, flags, oneway = world.edge_class, world.edge_width, world.edge_flags, world.edge_oneway

    # ---------------------------------------------------------------- geometry of every street, at the chosen stride
    geo = []
    for e in range(n_edges):
        q = world.polyline(e)
        idx = np.unique(np.append(np.arange(0, len(q) - 1, p.stride), len(q) - 1))
        seg2 = np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1]))
        seg3 = np.sqrt(seg2 ** 2 + np.diff(q[:, 2]) ** 2)
        cum2, cum3 = np.concatenate([[0.0], np.cumsum(seg2)]), np.concatenate([[0.0], np.cumsum(seg3)])
        pts = q[idx]
        hor = np.maximum(np.diff(cum2[idx]), 1e-9)
        chord = np.diff(pts[:, :2], axis=0)
        heading = np.arctan2(chord[:, 1], chord[:, 0])
        bend = np.abs(_wrap(np.diff(heading))) if len(heading) > 1 else np.zeros(0)
        geo.append(dict(pts=pts, s2=cum2[idx], length=np.diff(cum3[idx]), hor=hor, grade=np.diff(pts[:, 2]) / hor,
                        heading=heading, bend=bend, m=len(idx) - 1,
                        out_u=np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]),
                        out_v=np.arctan2(q[-2, 1] - q[-1, 1], q[-2, 0] - q[-1, 0])))

    veh_deg = np.bincount(world.edge_uv[cls <= ALLEY].ravel(), minlength=n_nodes)
    major = np.full(n_nodes, 99)
    for e in np.flatnonzero(cls <= ALLEY):
        for v in world.edge_uv[e]:
            major[v] = min(major[v], int(cls[e]))
    is_junction = (veh_deg >= 3) | (world.node_signal > 0)
    incident = [[] for _ in range(n_nodes)]          # per junction: (outward bearing, street, which end of it)
    for e in range(n_edges):
        u, v = world.edge_uv[e]
        incident[u].append((geo[e]["out_u"], e, 0))
        incident[v].append((geo[e]["out_v"], e, 1))

    # ---------------------------------------------------------------- which streets a bus may use
    wide_enough = np.where(oneway != 0, width >= p.min_width_one_way, width >= p.min_width_two_way)
    steep = np.array([np.abs(g["grade"]).max() > p.max_bus_grade for g in geo])
    bus_edge = (cls <= NARROW) & wide_enough & ~steep

    # ---------------------------------------------------------------- bus nodes and arcs
    node_id = {}
    bus_xyz = []

    def bus_node(key, xyz):
        if key not in node_id:
            node_id[key] = len(bus_xyz)
            bus_xyz.append(xyz)
        return node_id[key]

    a_tail, a_head, a_len, a_time, a_edge, a_dir, a_j, a_grade = [], [], [], [], [], [], [], []
    chain = {}                                   # (edge, direction) -> arc ids in travel order
    out_arcs = [[] for _ in range(n_nodes)]      # first arcs of chains leaving a world node
    in_arcs = [[] for _ in range(n_nodes)]       # last arcs of chains arriving at a world node
    for e in np.flatnonzero(bus_edge):
        g, (u, v), m = geo[e], world.edge_uv[e], geo[e]["m"]
        ids = [bus_node(("n", int(u)), world.node_xyz[u])]
        ids += [bus_node(("e", int(e), h), g["pts"][h]) for h in range(1, m)]
        ids.append(bus_node(("n", int(v)), world.node_xyz[v]))
        joint = np.zeros(m + 1)
        joint[1:m] = g["bend"]
        for direction in (1, -1):
            if oneway[e] == -direction:
                continue
            arcs = []
            for j in (range(m) if direction == 1 else range(m - 1, -1, -1)):
                grade = direction * g["grade"][j]
                speed = BUS_SPEED[cls[e]] / (1.0 + 7.0 * max(grade, 0.0) + 3.0 * max(-grade - 0.05, 0.0))
                turn = max(joint[j], joint[j + 1])
                if turn > 1e-6:
                    speed = min(speed, np.sqrt(1.2 * g["hor"][j] / turn))      # lateral acceleration <= 1.2 m/s2
                time = g["length"][j] / max(speed, 1.0)
                if (flags[e] & FLAG_RAIL) and j == m // 2:
                    time += 15.0                                               # a bus stops before a level crossing
                arcs.append(len(a_tail))
                a_tail.append(ids[j] if direction == 1 else ids[j + 1])
                a_head.append(ids[j + 1] if direction == 1 else ids[j])
                a_len.append(g["length"][j]); a_time.append(time); a_edge.append(int(e)); a_dir.append(direction)
                a_j.append(j); a_grade.append(grade)
            chain[(int(e), direction)] = arcs
            out_arcs[u if direction == 1 else v].append(arcs[0])
    if not a_tail:
        raise ValueError("no street of this world can carry a bus")
    n_street_arcs = len(a_tail)

    # ---------------------------------------------------------------- turns between street arcs
    banned = {"u_turn": 0, "too_sharp": 0, "sharp_for_a_bus": 0, "no_left_turn": 0}
    succ = []                                    # per arc: [(next arc, turn cost)], next arcs in increasing order
    for a in range(n_street_arcs):
        e, d, arcs = a_edge[a], a_dir[a], chain[(a_edge[a], a_dir[a])]
        pos = a_j[a] if d == 1 else geo[e]["m"] - 1 - a_j[a]
        if pos + 1 < len(arcs):
            succ.append([(arcs[pos + 1], 0.0)])
            continue
        node = int(world.edge_uv[e][1] if d == 1 else world.edge_uv[e][0])
        in_arcs[node].append(a)
        g = geo[e]
        h_in = g["heading"][-1] if d == 1 else g["heading"][0] + np.pi
        signal = int(world.node_signal[node])
        rows = []
        for b in out_arcs[node]:
            eb, db = a_edge[b], a_dir[b]
            if eb == e:
                banned["u_turn"] += 1
                continue
            h_out = geo[eb]["heading"][0] if db == 1 else geo[eb]["heading"][-1] + np.pi
            delta = float(np.degrees(_wrap(h_out - h_in)))           # > 0: left turn (traffic keeps right)
            if abs(delta) > 150.0:
                banned["too_sharp"] += 1
                continue
            if abs(delta) > 110.0 and min(width[e], width[eb]) < 9.0:
                banned["sharp_for_a_bus"] += 1
                continue
            kind = 0 if abs(delta) <= 35.0 else (1 if delta > 0 else 2)        # straight, left, right
            if signal:
                if signal == SIGNAL_NO_LEFT and kind == 1 and cls[e] == ARTERIAL:
                    banned["no_left_turn"] += 1
                    continue
                cost = (12.0, 25.0, 8.0)[kind]
            elif veh_deg[node] <= 2:
                cost = (0.0, 3.0, 3.0)[kind]
            elif cls[e] <= major[node]:
                cost = (0.0, 10.0, 4.0)[kind]                                   # on the priority street
            else:
                cost = (8.0, 14.0, 6.0)[kind]                                   # giving way
            rows.append((b, cost if p.drive_metric == "time" else 0.0))
        succ.append(sorted(rows))

    # ---------------------------------------------------------------- terminals
    # A and B are off-street bays (a depot, a station forecourt), each joined to its junction by one short arc.
    # Driving past the junction of B is therefore not "arriving at B"; only entering the bay ends the route.
    # Both are placed on the core of the bus network: the largest set of arcs that can all reach each other.
    rows_i = np.array([a for a in range(n_street_arcs) for _b in succ[a]], dtype=np.int64)
    cols_i = np.array([b for a in range(n_street_arcs) for b, _c in succ[a]], dtype=np.int64)
    link = csr_matrix((np.ones(len(rows_i)), (rows_i, cols_i)), shape=(n_street_arcs + 1,) * 2)
    _n, comp = connected_components(link[:n_street_arcs, :n_street_arcs], directed=True, connection="strong")
    core = comp == np.bincount(comp).argmax()
    hub = n_street_arcs                                       # an extra vertex tied to every core arc

    def reach(graph):
        tied = csr_matrix((np.ones(int(core.sum())), (np.full(int(core.sum()), hub), np.flatnonzero(core))),
                          shape=graph.shape)
        seen = np.zeros(n_street_arcs + 1, dtype=bool)
        seen[breadth_first_order(graph + tied, hub, directed=True, return_predecessors=False)] = True
        return seen[:n_street_arcs]

    from_core, to_core = reach(link), reach(link.T.tocsr())
    can_end = np.array([any(from_core[a] for a in in_arcs[v]) for v in range(n_nodes)])
    can_start = np.array([any(to_core[a] for a in out_arcs[v]) for v in range(n_nodes)])
    size = world.params.size_m

    def nearest(mask, xy):
        pool = np.flatnonzero(mask)
        if len(pool) == 0:
            raise ValueError("the bus network of this world has no usable core")
        return int(pool[np.argmin(((world.node_xyz[pool, :2] - np.asarray(xy)) ** 2).sum(axis=1))])

    end_w = nearest(can_end, p.end_xy if p.end_xy is not None else world.station_xy)
    if p.start_xy is not None:
        start_w = nearest(can_start, p.start_xy)
    else:
        xy = world.node_xyz[:, :2]
        border = np.minimum(np.minimum(xy[:, 0], size - xy[:, 0]), np.minimum(xy[:, 1], size - xy[:, 1]))
        on_arterial = np.zeros(n_nodes, dtype=bool)
        on_arterial[np.unique(world.edge_uv[bus_edge & (cls == ARTERIAL)])] = True
        gates = can_start & on_arterial & (border <= 0.02 * size)
        gates[end_w] = False
        pool = np.flatnonzero(gates if gates.any() else can_start & (np.arange(n_nodes) != end_w))
        if len(pool) == 0:
            raise ValueError("no junction can serve as the start")
        start_w = int(pool[np.argmax(((xy[pool] - xy[end_w]) ** 2).sum(axis=1))])
    if start_w == end_w:
        raise ValueError("start and end fall on the same junction")

    def bay(node_w):
        """A dry point 15 m from the junction, in the widest free gap between its streets."""
        th = sorted(t for t, _e, _end in incident[node_w])
        gaps = sorted(((((th[(k + 1) % len(th)] - th[k]) % (2 * np.pi)) or 2 * np.pi, th[k])
                       for k in range(len(th))), reverse=True)
        for gap, first in gaps:
            x = world.node_xyz[node_w, 0] + 15.0 * np.cos(first + gap / 2)
            y = world.node_xyz[node_w, 1] + 15.0 * np.sin(first + gap / 2)
            if 0.0 <= x <= size and 0.0 <= y <= size and \
                    not world.raster((world.water | world.rail_mask).astype(float), [x], [y], order=0)[0] > 0:
                return np.array([x, y, world.node_xyz[node_w, 2]])
        return world.node_xyz[node_w].copy()

    start_node, end_node = len(bus_xyz), len(bus_xyz) + 1
    bus_xyz.extend((bay(start_w), bay(end_w)))
    arc_out, arc_in = n_street_arcs, n_street_arcs + 1        # leaving the bay of A, entering the bay of B
    a_tail.extend((start_node, node_id[("n", end_w)]))
    a_head.extend((node_id[("n", start_w)], end_node))
    a_len.extend((20.0, 20.0)); a_time.extend((8.0, 8.0)); a_edge.extend((-1, -2)); a_dir.extend((1, 1))
    a_j.extend((0, 0)); a_grade.extend((0.0, 0.0))
    bay_turn = 5.0 if p.drive_metric == "time" else 0.0
    for a in in_arcs[end_w]:
        succ[a].append((arc_in, bay_turn))                    # arc_in has the largest id: the row stays sorted
    succ.append([(b, bay_turn) for b in sorted(out_arcs[start_w])])
    succ.append([])                                           # the route ends in the bay of B

    a_edge, a_dir, a_j = np.array(a_edge), np.array(a_dir), np.array(a_j)
    arc_length, arc_time = np.array(a_len), np.array(a_time)
    arc_cost = arc_time if p.drive_metric == "time" else arc_length
    n_arcs = len(a_tail)
    t_ptr = np.concatenate([[0], np.cumsum([len(r) for r in succ])])
    t_arc = [b for r in succ for b, _c in r]
    t_cost = [c for r in succ for _b, c in r]


    # ---------------------------------------------------------------- walking network
    w_xyz, w_tail, w_head, w_cost = [], [], [], []

    def walk_node(xyz):
        w_xyz.append(xyz)
        return len(w_xyz) - 1

    def walk_arc(a, b, cost_ab, cost_ba):
        if a != b:
            w_tail.extend((a, b)); w_head.extend((b, a)); w_cost.extend((cost_ab, cost_ba))

    slot, corners = {}, []
    for v in range(n_nodes):
        inc = sorted(incident[v])
        ids = []
        for k, (theta, e, end) in enumerate(inc):
            slot[(e, end)] = k
            nxt = inc[(k + 1) % len(inc)][0]
            mid = theta + (((nxt - theta) % (2 * np.pi)) or 2 * np.pi) / 2
            reach = 0.5 * max(width[e], width[inc[(k + 1) % len(inc)][1]])
            ids.append(walk_node(world.node_xyz[v] + np.array([reach * np.cos(mid), reach * np.sin(mid), 0.0])))
        corners.append(ids)
        for k, (theta, e, end) in enumerate(inc):                 # crossing street e at this junction
            if len(inc) > 1:
                c = int(cls[e])
                if world.node_signal[v]:
                    wait = (35.0, 25.0, 15.0, 15.0, 5.0, 0.0)[c]
                else:
                    wait = (20.0, 10.0, 2.0, 2.0, 0.0, 0.0)[c]
                cost = width[e] / 1.3 + wait
                walk_arc(ids[k - 1], ids[k], cost, cost)

    wide = cls <= COLLECTOR
    side_nodes = {}                                # (edge, side) -> list over h = 0..m of lists of walking nodes
    for e in range(n_edges):
        g, (u, v), m = geo[e], world.edge_uv[e], geo[e]["m"]
        ku, kv, cu, cv = slot[(e, 0)], slot[(e, 1)], corners[u], corners[v]
        for side in ((1, -1) if wide[e] else (0,)):
            if side == 1:
                ends = ([cu[ku]], [cv[kv - 1]])
            elif side == -1:
                ends = ([cu[ku - 1]], [cv[kv]])
            else:
                ends = (sorted({cu[ku], cu[ku - 1]}), sorted({cv[kv], cv[kv - 1]}))
            off = side * (width[e] / 2 - 1.5)
            nodes = [ends[0]]
            for h in range(1, m):
                th = g["heading"][min(h, m - 1)]
                nodes.append([walk_node(g["pts"][h] + np.array([-off * np.sin(th), off * np.cos(th), 0.0]))])
            nodes.append(ends[1])
            side_nodes[(e, side)] = nodes
            slow = 2.2 if flags[e] & FLAG_STAIRS else 1.0
            for j in range(m):
                fwd = slow * g["length"][j] / walk_speed(g["grade"][j])
                bwd = slow * g["length"][j] / walk_speed(-g["grade"][j])
                if (flags[e] & FLAG_RAIL) and j == m // 2:
                    fwd, bwd = fwd + 20.0, bwd + 20.0              # waiting at the level crossing
                for a in nodes[j]:
                    for b in nodes[j + 1]:
                        walk_arc(a, b, fwd, bwd)
    walk_end = walk_node(bus_xyz[end_node].copy())                # the bay of B: next to every corner of its junction
    walk_start = walk_node(bus_xyz[start_node].copy())
    for bay_node, node_w in ((walk_end, end_w), (walk_start, start_w)):
        for c in corners[node_w]:
            walk_arc(bay_node, c, 0.0, 0.0)

    def kerb_node(e, side, h):
        """Walking node at sample h of street e on `side` (+1 left of u->v, -1 right; ignored on narrow streets)."""
        return side_nodes[(e, side if wide[e] else 0)][h][0]

    # ---------------------------------------------------------------- stop sites
    local_field = _Field(rng, world.params.size_m, 150.0)
    rejected = {"bridge_tunnel_crossing": 0, "near_junction": 0, "steep": 0, "no_interior_point": 0}
    s_arc, s_cost, s_node, s_xyz = [], [], [], []
    class_factor = (1.6, 1.3, 1.0, 1.1)
    for a in range(n_arcs):
        e, d, j = int(a_edge[a]), int(a_dir[a]), int(a_j[a])
        if e < 0:                                            # a terminal has a stop sign of its own
            if p.stops_on_endpoints:
                pt = bus_xyz[start_node if a == arc_out else end_node]
                dens = float(world.raster(world.density, [pt[0]], [pt[1]])[0])
                s_arc.append(a); s_node.append(walk_start if a == arc_out else walk_end); s_xyz.append(pt)
                s_cost.append(p.setup_base * (1.0 + 2.0 * dens))
            continue
        g, m = geo[e], geo[e]["m"]
        if flags[e]:
            rejected["bridge_tunnel_crossing"] += 1
            continue
        head, tail = (j + 1, j) if d == 1 else (j, j + 1)
        h = head if 0 < head < m else (tail if 0 < tail < m else None)
        if h is None:
            rejected["no_interior_point"] += 1
            continue
        s = g["s2"][h]
        near = False
        for end_w_node, dist in ((int(world.edge_uv[e][0]), s), (int(world.edge_uv[e][1]), g["s2"][-1] - s)):
            if is_junction[end_w_node] and dist < p.junction_clearance_m:
                near = True
        if near:
            rejected["near_junction"] += 1
            continue
        grade = abs(g["grade"][j])
        if grade > p.max_stop_grade:
            rejected["steep"] += 1
            continue
        pt = g["pts"][h]
        th = g["heading"][min(h, m - 1)] + (0.0 if d == 1 else np.pi)
        kerb = pt + np.array([0.5 * width[e] * np.sin(th), -0.5 * width[e] * np.cos(th), 0.0])   # right of travel
        dens = float(world.raster(world.density, [pt[0]], [pt[1]])[0])
        cost = p.setup_base * (1.0 + 2.0 * dens) * class_factor[cls[e]] * (1.0 + 5.0 * grade)
        cost *= float(np.exp(0.25 * local_field.at([pt[0]], [pt[1]])[0]))
        s_arc.append(a); s_node.append(kerb_node(e, -d, h)); s_xyz.append(kerb); s_cost.append(cost)
    s_cost = np.array(s_cost)
    s_cost = np.round(s_cost * np.where(rng.random(len(s_cost)) < 0.06, 1.6, 1.0), 2)     # utilities in the way

    # ---------------------------------------------------------------- passengers
    homes = np.flatnonzero(world.bld_pop > 0)
    if p.n_passengers and len(homes) == 0:
        raise ValueError("the world has no residents")
    pax_node, pax_w, pax_access, pax_xyz = [], [], [], []
    if p.n_passengers:
        prob = world.bld_pop[homes] / world.bld_pop[homes].sum()
        origins = rng.choice(homes, size=min(max(1, p.n_origins), len(homes)), replace=False, p=prob)
        share = world.bld_pop[origins] / world.bld_pop[origins].sum()
        for b in rng.choice(origins, size=p.n_passengers, p=share):
            e, g = int(world.bld_edge[b]), geo[int(world.bld_edge[b])]
            h = int(np.argmin(np.abs(g["s2"] - world.bld_s[b])))
            node = kerb_node(e, int(world.bld_side[b]), h)
            setback = 3.0 + (1.5 if wide[e] else width[e] / 2)
            pax_node.append(node)
            pax_access.append((abs(g["s2"][h] - world.bld_s[b]) + setback) / WALK_FLAT)
            pax_xyz.append((world.bld_xy[b, 0], world.bld_xy[b, 1], world.z_at(world.bld_xy[b, 0], world.bld_xy[b, 1])))
            pax_w.append(float(rng.choice([1.0, 1.0, 1.0, 1.5, 2.0, 3.0])))

    def arr(values, dtype, cols=None):
        a = np.asarray(values, dtype=dtype)
        return np.ascontiguousarray(a.reshape(-1, cols) if cols else a.reshape(-1))

    source = {"world": asdict(world.params),
              "abstraction": {k: v for k, v in asdict(p).items() if k != "options"},
              "units": {"drive_cost": "seconds" if p.drive_metric == "time" else "metres", "walk_cost": "seconds",
                        "coordinates": "metres (x east, y north, z up)"}}
    source["abstraction"]["start_xy"] = None if p.start_xy is None else [float(v) for v in p.start_xy]
    source["abstraction"]["end_xy"] = None if p.end_xy is None else [float(v) for v in p.end_xy]
    inst = NetInstance(
        bus_node_xyz=arr(bus_xyz, np.float64, 3),
        arc_tail=arr(a_tail, np.int32), arc_head=arr(a_head, np.int32), arc_cost=arr(arc_cost, np.float64),
        arc_length_m=arr(arc_length, np.float64), arc_time_s=arr(arc_time, np.float64),
        turn_ptr=arr(t_ptr, np.int64), turn_arc=arr(t_arc, np.int32), turn_cost=arr(t_cost, np.float64),
        start_node=int(start_node), end_node=int(end_node),
        site_arc=arr(s_arc, np.int32), site_cost=arr(s_cost, np.float64), site_walk_node=arr(s_node, np.int32),
        site_xyz=arr(s_xyz, np.float64, 3),
        walk_node_xyz=arr(w_xyz, np.float64, 3),
        walk_tail=arr(w_tail, np.int32), walk_head=arr(w_head, np.int32), walk_cost=arr(w_cost, np.float64),
        walk_end_node=int(walk_start if p.options.board_at_A else walk_end),
        pax_walk_node=arr(pax_node, np.int32), pax_weight=arr(pax_w, np.float64),
        pax_access_cost=arr(pax_access, np.float64), pax_xyz=arr(pax_xyz, np.float64, 3),
        K=int(p.K), k_mode=p.k_mode, beta_bus=float(p.beta_bus), gamma_walk=float(p.gamma_walk),
        options=p.options, source=source,
    ).validate()

    res = check_net_feasibility(inst)
    if not res.ok:
        raise ValueError("the abstracted problem has no solution: " + "; ".join(res.reasons))

    km = lambda mask: float(sum(geo[e]["s2"][-1] for e in np.flatnonzero(mask)) / 1000.0)   # noqa: E731
    on_route = np.zeros(n_edges, dtype=bool)
    used = a_edge[useful_arcs(inst)]
    on_route[used[used >= 0]] = True
    report = {
        "kept": {
            "bus_streets_km": km(bus_edge),
            "bus_streets_on_some_route_km": km(on_route),     # the rest cannot be left again without a U-turn
            "closed_to_bus_km": {"too_narrow": km((cls <= NARROW) & ~wide_enough),
                                 "too_steep": km((cls <= NARROW) & wide_enough & steep),
                                 "alleys_and_footpaths": km(cls >= ALLEY)},
            "bus_arcs": n_arcs, "turns_allowed": len(t_arc), "turns_banned": banned,
            "stop_sites": inst.n_sites, "stop_sites_legal": res.info["legal_sites"],
            "stop_sites_rejected": rejected,
            "walking_nodes": inst.n_walk_nodes, "walking_arcs": len(w_tail),
            "passengers": inst.n_passengers,
            "passenger_positions": int(len(np.unique(inst.pax_xyz, axis=0))) if inst.n_passengers else 0,
        },
        "simplified": measure_simplifications(inst, geo, world, p),
        "feasibility": res.info,
    }
    return inst, report


def measure_simplifications(inst: NetInstance, geo, world: World, p: AbstractParams) -> dict:
    """How large are the errors of the simplifications, and what would cruder models have got wrong?"""
    out = {}
    spacing = float(np.mean([g["hor"].mean() for g in geo]))
    out["sample_spacing_m"] = spacing
    out["max_snap_error_m"] = float(max(g["hor"].max() for g in geo) / 2)
    out["max_snap_error_walk_s"] = out["max_snap_error_m"] / WALK_FLAT
    chord = sum(float(np.hypot(*(g["pts"][-1, :2] - g["pts"][0, :2]))) for g in geo)
    out["street_length_over_straight_chords"] = float(sum(g["length"].sum() for g in geo) / chord)

    # the bus: what ignoring turn rules would claim for the direct drive from start to end
    g_turn = turn_graph(inst)
    d = dijkstra(g_turn, directed=True, indices=inst.n_arcs)
    last = inst.arc_head == inst.end_node
    with_rules = float(d[:-1][last].min())
    plain = csr_matrix((inst.arc_cost, (inst.arc_tail, inst.arc_head)), shape=(inst.n_bus_nodes,) * 2)
    no_rules = float(dijkstra(plain, directed=True, indices=inst.start_node)[inst.end_node])
    out["direct_drive_cost"] = {"with_turn_rules": with_rules, "ignoring_turn_rules": no_rules,
                                "underestimate_percent": 100.0 * (1.0 - no_rules / with_rules)}

    # walking: the street network against straight lines
    if inst.n_passengers:
        g_walk = walk_graph(inst)
        origin, inverse = np.unique(inst.pax_walk_node, return_inverse=True)
        dist = walk_costs_from(inst, origin, g_walk)                       # (origins, walking nodes)
        legal = legal_sites(inst)
        net = dist[inverse][:, inst.site_walk_node[legal]] + inst.pax_access_cost[:, None]
        xyz = inst.site_xyz[legal]
        straight = np.linalg.norm(inst.pax_xyz[:, None, :] - xyz[None, :, :], axis=2) / WALK_FLAT
        best_net, best_line = net.argmin(axis=1), straight.argmin(axis=1)
        rows = np.arange(inst.n_passengers)
        ratio = net[rows, best_net] / np.maximum(straight[rows, best_line], 1e-9)
        end_net = dist[inverse, inst.walk_end_node] + inst.pax_access_cost
        end_line = np.linalg.norm(inst.pax_xyz - inst.walk_node_xyz[inst.walk_end_node], axis=1) / WALK_FLAT
        out["walking_network_vs_straight_line"] = {
            "to_nearest_site_ratio_mean": float(ratio.mean()), "to_nearest_site_ratio_max": float(ratio.max()),
            "to_terminal_ratio_mean": float((end_net / end_line).mean()),
            "to_terminal_ratio_max": float((end_net / end_line).max()),
            "passengers_whose_nearest_site_differs": int((best_net != best_line).sum()),
            "extra_cost_if_sent_to_straight_line_nearest_percent_mean":
                float(100.0 * (net[rows, best_line] / net[rows, best_net] - 1.0).mean()),
            "unreachable_on_foot_but_close_in_a_straight_line": int((~np.isfinite(net[rows, best_line])).sum()),
        }
    return out


def describe(report: dict) -> str:
    """Plain-text summary of an abstraction report."""
    k, s = report["kept"], report["simplified"]
    lines = [
        f"bus streets {k['bus_streets_km']:.1f} km, of which {k['bus_streets_on_some_route_km']:.1f} km can lie on a "
        f"route from start to end (no U-turns); closed to the bus: "
        + ", ".join(f"{name.replace('_', ' ')} {v:.1f} km" for name, v in k["closed_to_bus_km"].items()),
        f"bus arcs {k['bus_arcs']}, turns allowed {k['turns_allowed']}, banned: "
        + ", ".join(f"{name.replace('_', ' ')} {v}" for name, v in k["turns_banned"].items()),
        f"stop sites {k['stop_sites']} ({k['stop_sites_legal']} on some route); rejected: "
        + ", ".join(f"{name.replace('_', ' ')} {v}" for name, v in k["stop_sites_rejected"].items()),
        f"walking network {k['walking_nodes']} nodes, {k['walking_arcs']} arcs; "
        f"{k['passengers']} passengers at {k['passenger_positions']} positions",
        f"sample spacing {s['sample_spacing_m']:.2f} m, snapping error at most {s['max_snap_error_m']:.2f} m "
        f"({s['max_snap_error_walk_s']:.1f} s on foot)",
        "direct drive start to end: {with_turn_rules:.0f} with turn delays and bans, {ignoring_turn_rules:.0f} "
        "without them ({underestimate_percent:.1f}% too low)".format(**s["direct_drive_cost"]),
    ]
    if "walking_network_vs_straight_line" in s:
        w = s["walking_network_vs_straight_line"]
        lines.append(f"walking to the nearest site: network / straight line = {w['to_nearest_site_ratio_mean']:.2f} "
                     f"on average, {w['to_nearest_site_ratio_max']:.2f} at worst; "
                     f"{w['passengers_whose_nearest_site_differs']} passenger(s) have a different nearest site")
    return "\n".join(lines)


__all__ = ["AbstractParams", "abstract", "describe", "walk_speed", "CLASS_NAMES", "FOOTPATH", "LOCAL"]
