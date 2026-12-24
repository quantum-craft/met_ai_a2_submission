"""The network problem: the algorithm input abstracted from a 3D world (format version 2).

Why a network and not a grid of cells: a bus may not turn round on the spot, turning costs time, some turns
are forbidden, and a stop serves one direction of travel only. All of that lives on directed arcs.

  bus network   directed arcs between nodes; a turn table lists, for every arc, the arcs that may follow it
                and what the turn costs. A turn that is not listed is forbidden (so U-turns are simply absent).
                The route starts on any arc that leaves `start_node` and ends the first time it arrives
                at `end_node`.
  stop sites    a site sits on one arc: the bus serves it by driving along that arc, in that direction.
                Passengers reach it at `site_walk_node`, a node of the walking network on that side of the road.
  walking       directed arcs with costs (uphill and downhill differ). A passenger starts at `pax_walk_node`
                after `pax_access_cost` (door to network) and walks to a chosen stop, or straight to
                `walk_end_node` (A for free boarding, or B for optional direct walking).

  total cost = sum of site_cost over chosen sites
             + N * beta_bus   * (arc costs and turn costs along the route)
             + N * gamma_walk * sum over passengers of weight * walking cost        (N = trips_per_period)

All indices are 0-based. Costs and coordinates are float64, indices int32, turn_ptr int64.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra

from .check import CheckResult
from .instance import K_MODES, STATUS_INFEASIBLE, STATUS_INVALID_INPUT, STATUS_OK, InvalidInput

NET_VERSION = 2
NET_KIND = "network"
NET_WALK_METRICS = ("network", "euclidean")

# name -> (dtype, number of columns or None for a vector)
ARRAYS = {
    "bus_node_xyz": (np.float64, 3),
    "arc_tail": (np.int32, None), "arc_head": (np.int32, None), "arc_cost": (np.float64, None),
    "arc_length_m": (np.float64, None), "arc_time_s": (np.float64, None),
    "turn_ptr": (np.int64, None), "turn_arc": (np.int32, None), "turn_cost": (np.float64, None),
    "site_arc": (np.int32, None), "site_cost": (np.float64, None), "site_walk_node": (np.int32, None),
    "site_xyz": (np.float64, 3),
    "walk_node_xyz": (np.float64, 3),
    "walk_tail": (np.int32, None), "walk_head": (np.int32, None), "walk_cost": (np.float64, None),
    "pax_walk_node": (np.int32, None), "pax_weight": (np.float64, None), "pax_access_cost": (np.float64, None),
    "pax_xyz": (np.float64, 3),
}


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_real(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


@dataclass(frozen=True)
class NetOptions:
    walk_metric: str = "network"              # "euclidean": straight lines between pax_xyz and site_xyz (comparison)
    euclid_cost_per_metre: float = 0.72       # used only by the euclidean metric (seconds per metre at 5 km/h)
    walk_limit: float | None = None           # largest allowed walking cost of one passenger, in cost units
    walk_to_B_allowed: bool = True
    end_is_absorbing: bool = True
    trips_per_period: int = 1
    fixed_point_scale: int | None = None

    board_at_A: bool = False

    @property
    def free_target(self) -> bool:
        """The optional assignment -1 refers to exactly one designated walking node."""
        return self.board_at_A or self.walk_to_B_allowed

    def validate(self) -> "NetOptions":
        if self.walk_metric not in NET_WALK_METRICS:
            raise InvalidInput("options.walk_metric", f"must be one of {NET_WALK_METRICS}")
        if not _is_real(self.euclid_cost_per_metre) or not np.isfinite(self.euclid_cost_per_metre) \
                or self.euclid_cost_per_metre <= 0:
            raise InvalidInput("options.euclid_cost_per_metre", "must be a finite number > 0")
        if self.walk_limit is not None and (not _is_real(self.walk_limit) or not np.isfinite(self.walk_limit)
                                            or self.walk_limit < 0):
            raise InvalidInput("options.walk_limit", "must be null or a finite number >= 0")
        for name in ("walk_to_B_allowed", "end_is_absorbing", "board_at_A"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise InvalidInput(f"options.{name}", "must be true or false")
        if self.board_at_A and self.walk_to_B_allowed:
            raise InvalidInput("options", "free boarding at A and direct walking to B are mutually exclusive")
        if not _is_int(self.trips_per_period) or self.trips_per_period < 1:
            raise InvalidInput("options.trips_per_period", "must be an integer >= 1")
        if self.fixed_point_scale is not None and (not _is_int(self.fixed_point_scale) or self.fixed_point_scale < 1):
            raise InvalidInput("options.fixed_point_scale", "must be null or an integer >= 1")
        return self


NET_OPTION_NAMES = tuple(f.name for f in fields(NetOptions))


@dataclass
class NetInstance:
    bus_node_xyz: np.ndarray
    arc_tail: np.ndarray
    arc_head: np.ndarray
    arc_cost: np.ndarray           # what the objective uses (seconds or metres, see source.drive_metric)
    arc_length_m: np.ndarray       # for reports
    arc_time_s: np.ndarray         # for reports
    turn_ptr: np.ndarray           # CSR over arcs: successors of arc a are turn_arc[turn_ptr[a]:turn_ptr[a + 1]]
    turn_arc: np.ndarray           # strictly increasing within a row
    turn_cost: np.ndarray
    start_node: int
    end_node: int
    site_arc: np.ndarray           # at most one site per arc
    site_cost: np.ndarray
    site_walk_node: np.ndarray
    site_xyz: np.ndarray
    walk_node_xyz: np.ndarray
    walk_tail: np.ndarray
    walk_head: np.ndarray
    walk_cost: np.ndarray
    walk_end_node: int
    pax_walk_node: np.ndarray
    pax_weight: np.ndarray
    pax_access_cost: np.ndarray
    pax_xyz: np.ndarray
    K: int
    beta_bus: float
    gamma_walk: float
    k_mode: str = "exact"
    options: NetOptions = NetOptions()
    source: dict = field(default_factory=dict)   # provenance (world, abstraction parameters); not used by solvers

    # ------------------------------------------------------------------ sizes
    @property
    def n_bus_nodes(self) -> int:
        return self.bus_node_xyz.shape[0]

    @property
    def n_arcs(self) -> int:
        return self.arc_tail.shape[0]

    @property
    def n_sites(self) -> int:
        return self.site_arc.shape[0]

    @property
    def n_walk_nodes(self) -> int:
        return self.walk_node_xyz.shape[0]

    @property
    def n_passengers(self) -> int:
        return self.pax_walk_node.shape[0]

    # ------------------------------------------------------------------ validation
    def validate(self) -> "NetInstance":
        for name, (dtype, ncol) in ARRAYS.items():
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.dtype != np.dtype(dtype):
                raise InvalidInput(name, f"must be a numpy array of {np.dtype(dtype).name}")
            if (ncol is None and a.ndim != 1) or (ncol is not None and (a.ndim != 2 or a.shape[1] != ncol)):
                raise InvalidInput(name, "must be a vector" if ncol is None else f"must have shape (n, {ncol})")
            if a.dtype == np.float64 and not np.isfinite(a).all():
                raise InvalidInput(name, "contains NaN or infinity")

        def same_length(group):
            n = getattr(self, group[0]).shape[0]
            for name in group[1:]:
                if getattr(self, name).shape[0] != n:
                    raise InvalidInput(name, f"must have as many entries as {group[0]} ({n})")
            return n

        def in_range(name, upper, what):
            a = getattr(self, name)
            if a.size and (a.min() < 0 or a.max() >= upper):
                raise InvalidInput(name, f"refers to a {what} that does not exist (valid: 0..{upper - 1})")

        n_arcs = same_length(("arc_tail", "arc_head", "arc_cost", "arc_length_m", "arc_time_s"))
        same_length(("turn_arc", "turn_cost"))
        same_length(("site_arc", "site_cost", "site_walk_node", "site_xyz"))
        same_length(("walk_tail", "walk_head", "walk_cost"))
        same_length(("pax_walk_node", "pax_weight", "pax_access_cost", "pax_xyz"))
        in_range("arc_tail", self.n_bus_nodes, "bus node")
        in_range("arc_head", self.n_bus_nodes, "bus node")
        if (self.arc_tail == self.arc_head).any():
            raise InvalidInput("arc_head", "an arc must join two different nodes")
        if (self.arc_cost <= 0).any():
            raise InvalidInput("arc_cost", "every arc cost must be > 0")
        for name in ("arc_length_m", "arc_time_s", "turn_cost", "site_cost", "walk_cost", "pax_weight",
                     "pax_access_cost"):
            if (getattr(self, name) < 0).any():
                raise InvalidInput(name, "must be >= 0")

        ptr = self.turn_ptr
        if ptr.shape[0] != n_arcs + 1 or ptr[0] != 0 or ptr[-1] != self.turn_arc.shape[0] or (np.diff(ptr) < 0).any():
            raise InvalidInput("turn_ptr", "must have one entry per arc plus one, start at 0, never decrease, "
                                           "and end at the number of turns")
        in_range("turn_arc", n_arcs, "arc")
        owner = np.repeat(np.arange(n_arcs), np.diff(ptr))
        if (self.arc_head[owner] != self.arc_tail[self.turn_arc]).any():
            raise InvalidInput("turn_arc", "a turn must lead to an arc that starts where the previous arc ends")
        if self.turn_arc.size > 1:
            same_row = owner[1:] == owner[:-1]
            if (np.diff(self.turn_arc.astype(np.int64))[same_row] <= 0).any():
                raise InvalidInput("turn_arc", "the successors of an arc must be listed in increasing order, once each")

        for name, upper in (("start_node", self.n_bus_nodes), ("end_node", self.n_bus_nodes),
                            ("walk_end_node", self.n_walk_nodes)):
            v = getattr(self, name)
            if not _is_int(v) or not 0 <= v < upper:
                raise InvalidInput(name, f"must be an integer in 0..{upper - 1}")
        if self.start_node == self.end_node:
            raise InvalidInput("end_node", "must differ from start_node")
        in_range("site_arc", n_arcs, "arc")
        if np.unique(self.site_arc).size != self.site_arc.size:
            raise InvalidInput("site_arc", "at most one stop site per arc")
        in_range("site_walk_node", self.n_walk_nodes, "walking node")
        in_range("walk_tail", self.n_walk_nodes, "walking node")
        in_range("walk_head", self.n_walk_nodes, "walking node")
        in_range("pax_walk_node", self.n_walk_nodes, "walking node")

        if not _is_int(self.K) or self.K < 0 or (self.K == 0 and self.k_mode != "at_most"):
            raise InvalidInput("K", "must be positive (zero also allowed for at_most)")
        if self.k_mode not in K_MODES:
            raise InvalidInput("k_mode", f"must be one of {K_MODES}")
        for name in ("beta_bus", "gamma_walk"):
            v = getattr(self, name)
            if not _is_real(v) or not np.isfinite(v) or v < 0:
                raise InvalidInput(f"weights.{name}", "must be a finite number >= 0")
        if not isinstance(self.options, NetOptions):
            raise InvalidInput("options", "must be a NetOptions object")
        self.options.validate()
        if self.options.board_at_A:
            if not np.array_equal(self.walk_node_xyz[self.walk_end_node], self.bus_node_xyz[self.start_node]):
                raise InvalidInput("walk_end_node", "free boarding must be at the bay of A")
            if (self.arc_tail[self.site_arc] == self.start_node).any() or (self.arc_head[self.site_arc] == self.end_node).any():
                raise InvalidInput("site_arc", "terminal bays cannot be paid intermediate stops")
        if not isinstance(self.source, dict):
            raise InvalidInput("source", "must be an object")
        return self

    def identical(self, other: "NetInstance") -> bool:
        if not isinstance(other, NetInstance):
            return False
        for name in ARRAYS:
            a, b = getattr(self, name), getattr(other, name)
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
        scalars = ("start_node", "end_node", "walk_end_node", "K", "k_mode", "options", "source")
        if any(getattr(self, n) != getattr(other, n) for n in scalars):
            return False
        return all(np.float64(getattr(self, n)).tobytes() == np.float64(getattr(other, n)).tobytes()
                   for n in ("beta_bus", "gamma_walk"))


# ---------------------------------------------------------------------- semantics of the bus network
def turn_graph(inst: NetInstance, absorbing: bool | None = None) -> csr_matrix:
    """Arc-to-arc graph with one extra vertex (index n_arcs) as the common source.

    Vertex a = "the bus has just driven arc a". Edge a -> b costs turn_cost(a, b) + arc_cost[b].
    The source leads to every arc that leaves start_node at the cost of that arc.
    With an absorbing end, arcs that arrive at end_node have no successors.
    """
    n = inst.n_arcs
    absorbing = inst.options.end_is_absorbing if absorbing is None else absorbing
    owner = np.repeat(np.arange(n), np.diff(inst.turn_ptr))
    keep = np.ones(owner.shape[0], dtype=bool)
    if absorbing:
        keep = inst.arc_head[owner] != inst.end_node
    first = np.flatnonzero(inst.arc_tail == inst.start_node)
    rows = np.concatenate([owner[keep], np.full(first.shape[0], n)])
    cols = np.concatenate([inst.turn_arc[keep].astype(np.int64), first])
    data = np.concatenate([inst.turn_cost[keep] + inst.arc_cost[inst.turn_arc[keep]], inst.arc_cost[first]])
    return csr_matrix((data, (rows, cols)), shape=(n + 1, n + 1))


def useful_arcs(inst: NetInstance, graph: csr_matrix | None = None) -> np.ndarray:
    """Arcs that can be on a route: reachable from the start, and the end can still be reached afterwards."""
    n = inst.n_arcs
    g = turn_graph(inst) if graph is None else graph
    fwd = np.zeros(n + 1, dtype=bool)
    fwd[breadth_first_order(g, n, directed=True, return_predecessors=False)] = True
    last = np.flatnonzero(inst.arc_head == inst.end_node)
    back = csr_matrix((np.ones(g.nnz + last.shape[0]),
                       (np.concatenate([g.tocoo().col, np.full(last.shape[0], n + 1)]),
                        np.concatenate([g.tocoo().row, last]))), shape=(n + 2, n + 2))
    bwd = np.zeros(n + 2, dtype=bool)
    bwd[breadth_first_order(back, n + 1, directed=True, return_predecessors=False)] = True
    return fwd[:n] & bwd[:n]


def legal_sites(inst: NetInstance, useful: np.ndarray | None = None) -> np.ndarray:
    useful = useful_arcs(inst) if useful is None else useful
    return useful[inst.site_arc]


def max_sites_on_a_route(inst: NetInstance, useful: np.ndarray | None = None) -> int:
    """The largest number of different stop sites one route can serve. Exact.

    Arcs that can reach each other (a strongly connected component) can be driven in any order, so a route
    collects all sites of every component it passes; between components it can only move forward.
    The answer is the heaviest path in the component graph, each component weighing its number of sites.
    """
    return len(longest_site_chain(inst, useful))


def longest_site_chain(inst: NetInstance, useful: np.ndarray | None = None) -> np.ndarray:
    """Instance site IDs along one maximum-cardinality route, in service order."""
    n = inst.n_arcs
    g = turn_graph(inst)
    useful = useful_arcs(inst, g) if useful is None else useful
    if not useful.any():
        return np.empty(0, dtype=np.int64)
    coo = g.tocoo()
    inner = (coo.row < n) & (coo.col < n)
    row, col = coo.row[inner], coo.col[inner]
    ok = useful[row] & useful[col]
    row, col = row[ok], col[ok]
    sub = csr_matrix((np.ones(row.shape[0]), (row, col)), shape=(n, n))
    n_comp, comp = connected_components(sub, directed=True, connection="strong")
    weight = np.bincount(comp[inst.site_arc[useful[inst.site_arc]]], minlength=n_comp)
    cross = comp[row] != comp[col]
    edges = np.column_stack([comp[row[cross]], comp[col[cross]]]).astype(np.int64).reshape(-1, 2)
    if edges.shape[0]:
        edges = np.unique(edges, axis=0)
    indeg = np.bincount(edges[:, 1], minlength=n_comp)
    order = np.argsort(edges[:, 0], kind="stable")
    edges = edges[order]
    ptr = np.searchsorted(edges[:, 0], np.arange(n_comp + 1))
    is_useful_comp = np.zeros(n_comp, dtype=bool)
    is_useful_comp[comp[useful]] = True
    best = weight.astype(np.int64).copy()
    stack = [int(c) for c in np.flatnonzero((indeg == 0) & is_useful_comp)]
    parent = np.full(n_comp, -1, dtype=np.int64)
    while stack:                                   # topological order (Kahn)
        c = stack.pop()
        for d in edges[ptr[c]:ptr[c + 1], 1]:
            if best[c] + weight[d] > best[d]:
                best[d] = best[c] + weight[d]
                parent[d] = c
            indeg[d] -= 1
            if indeg[d] == 0:
                stack.append(int(d))
    rank = np.full(n_comp, -1, dtype=np.int64)
    c = int(best.argmax())
    while c >= 0:
        rank[c] = best[c]
        c = parent[c]
    # Positive-weight components have strictly increasing ranks along the path.
    r = rank[comp[inst.site_arc]]
    sites = np.flatnonzero((r >= 0) & useful[inst.site_arc])
    return sites[np.argsort(r[sites], kind="stable")]


# ---------------------------------------------------------------------- semantics of walking
def walk_graph(inst: NetInstance) -> csr_matrix:
    """Directed walking graph; parallel arcs are merged to the cheapest. Zero-cost arcs are kept as arcs."""
    n = inst.n_walk_nodes
    key = inst.walk_tail.astype(np.int64) * n + inst.walk_head
    order = np.lexsort((inst.walk_cost, key))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = key[order][1:] != key[order][:-1]
    sel = order[first]
    return csr_matrix((inst.walk_cost[sel], (inst.walk_tail[sel], inst.walk_head[sel])), shape=(n, n))


def walk_cost_to(inst: NetInstance, targets: np.ndarray, graph: csr_matrix | None = None) -> np.ndarray:
    """Cheapest walking cost from every walking node to the nearest of `targets` (inf if none can be reached)."""
    g = walk_graph(inst) if graph is None else graph
    targets = np.unique(np.asarray(targets, dtype=np.int64))
    if targets.size == 0:
        return np.full(inst.n_walk_nodes, np.inf)
    return dijkstra(g.T.tocsr(), directed=True, indices=targets, min_only=True)


def walk_costs_from(inst: NetInstance, sources: np.ndarray, graph: csr_matrix | None = None) -> np.ndarray:
    """(len(sources), n_walk_nodes): cheapest walking cost from each source to every node."""
    g = walk_graph(inst) if graph is None else graph
    return dijkstra(g, directed=True, indices=np.asarray(sources, dtype=np.int64))


# ---------------------------------------------------------------------- feasibility
def check_net_feasibility(inst: NetInstance) -> CheckResult:
    """`inst` must be valid. INFEASIBLE is only reported with a proof.

    The bus part is exact: K stops can be served by one route if and only if this check passes.
    The walking part is a necessary condition: every passenger must be able to reach some legal site
    (or the terminal, when walking there is allowed) within the walking limit.
    """
    g = turn_graph(inst)
    useful = useful_arcs(inst, g)
    info = {"arcs": inst.n_arcs, "useful_arcs": int(useful.sum()), "sites": inst.n_sites,
            "passengers": inst.n_passengers}
    if not useful[inst.arc_head == inst.end_node].any():
        return CheckResult(STATUS_INFEASIBLE, ["the bus cannot drive from the start to the end"], info)
    legal = legal_sites(inst, useful)
    info["legal_sites"] = int(legal.sum())
    reasons = []
    need = inst.K if inst.k_mode == "exact" else \
        (0 if (inst.options.free_target or inst.n_passengers == 0) else 1)
    best = max_sites_on_a_route(inst, useful)
    info["max_sites_on_one_route"] = best
    if best < need:
        reasons.append(f"{need} stop(s) are required but one route can serve at most {best} "
                       f"({info['legal_sites']} site(s) lie on some route from the start to the end)")

    if inst.n_passengers:
        opt = inst.options
        if inst.K == 0:
            legal = np.zeros_like(legal)
        if opt.walk_metric == "network":
            targets = inst.site_walk_node[legal]
            if opt.free_target:
                targets = np.append(targets, inst.walk_end_node)
            if opt.walk_limit is None:
                nearest = walk_cost_to(inst, targets)[inst.pax_walk_node] + inst.pax_access_cost
            else:
                from .walk_limit import LimitedWalks
                walks = LimitedWalks(inst, reverse=True)
                dist = walks.distances(targets)
                nearest = np.array([walks.cost(i, dist[u]) for i, u in enumerate(inst.pax_walk_node)])
        else:
            nearest = np.full(inst.n_passengers, np.inf)
            pts = inst.site_xyz[legal]
            if opt.free_target:
                pts = np.vstack([pts, inst.walk_node_xyz[inst.walk_end_node]])
            for start in range(0, pts.shape[0], 4096):
                d = np.linalg.norm(inst.pax_xyz[:, None, :] - pts[None, start:start + 4096, :], axis=2)
                nearest = np.minimum(nearest, d.min(axis=1) * opt.euclid_cost_per_metre)
        stranded = ~np.isfinite(nearest)
        if opt.walk_metric == "euclidean" and opt.walk_limit is not None:
            stranded |= nearest > opt.walk_limit
        info["stranded_passengers"] = int(stranded.sum())
        if stranded.any():
            what = "cannot reach any stop site" if opt.walk_limit is None else \
                f"cannot reach any stop site within the walking limit {opt.walk_limit:g}"
            reasons.append(f"{int(stranded.sum())} passenger(s) {what}"
                           + ("" if not opt.free_target else " or the terminal"))
    return CheckResult(STATUS_INFEASIBLE if reasons else STATUS_OK, reasons, info)


def check_net_instance(inst: NetInstance) -> CheckResult:
    try:
        inst.validate()
    except InvalidInput as exc:
        return CheckResult(STATUS_INVALID_INPUT, [str(exc)], {"field": exc.field})
    return check_net_feasibility(inst)


# ---------------------------------------------------------------------- files
NET_JSON = "instance.json"
NET_TOP_KEYS = ("version", "kind", "arrays", "start_node", "end_node", "walk_end_node", "K", "k_mode", "weights",
                "options", "source")


def save_net_instance(inst: NetInstance, folder: str) -> None:
    inst.validate()
    os.makedirs(folder, exist_ok=True)
    for name in ARRAYS:
        with open(os.path.join(folder, name + ".npy"), "wb") as fh:
            np.save(fh, np.ascontiguousarray(getattr(inst, name)), allow_pickle=False)
    doc = {
        "version": NET_VERSION, "kind": NET_KIND,
        "arrays": {name: name + ".npy" for name in ARRAYS},
        "start_node": int(inst.start_node), "end_node": int(inst.end_node), "walk_end_node": int(inst.walk_end_node),
        "K": int(inst.K), "k_mode": inst.k_mode,
        "weights": {"beta_bus": float(inst.beta_bus), "gamma_walk": float(inst.gamma_walk)},
        "options": {name: getattr(inst.options, name) for name in NET_OPTION_NAMES},
        "source": inst.source,
    }
    with open(os.path.join(folder, NET_JSON), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, allow_nan=False)
        fh.write("\n")


def _keys(obj, name, allowed, required=None):
    if not isinstance(obj, dict):
        raise InvalidInput(name, "must be an object")
    for key in obj:
        if key not in allowed:
            raise InvalidInput(f"{name}.{key}" if name else key, "unknown field")
    for key in (allowed if required is None else required):
        if key not in obj:
            raise InvalidInput(f"{name}.{key}" if name else key, "missing")


def _reject_constant(text):
    raise ValueError(f"{text} is not allowed")


def load_net_instance(folder: str) -> NetInstance:
    path = os.path.join(folder, NET_JSON)
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh, parse_constant=_reject_constant)
    except OSError as exc:
        raise InvalidInput(NET_JSON, f"cannot be read ({exc.strerror})") from None
    except ValueError as exc:
        raise InvalidInput(NET_JSON, f"is not valid JSON ({exc})") from None
    _keys(doc, "", NET_TOP_KEYS)
    if doc["version"] != NET_VERSION or doc["kind"] != NET_KIND:
        raise InvalidInput("version", f"this reader handles version {NET_VERSION} of kind '{NET_KIND}'")
    _keys(doc["arrays"], "arrays", tuple(ARRAYS))
    _keys(doc["weights"], "weights", ("beta_bus", "gamma_walk"))
    _keys(doc["options"], "options", NET_OPTION_NAMES, required=())
    arrays = {}
    for name in ARRAYS:
        fname = doc["arrays"][name]
        if not isinstance(fname, str) or os.path.basename(fname) != fname or not fname.endswith(".npy"):
            raise InvalidInput(f"arrays.{name}", "must be the bare name of a .npy file in the same folder")
        try:
            arrays[name] = np.load(os.path.join(folder, fname), allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise InvalidInput(f"arrays.{name}", f"cannot be read ({exc})") from None

    def number(group, name):
        v = doc[group][name]
        if not _is_real(v):
            raise InvalidInput(f"{group}.{name}", "must be a number")
        return float(v)

    options = dict(doc["options"])
    if _is_int(options.get("euclid_cost_per_metre")):
        options["euclid_cost_per_metre"] = float(options["euclid_cost_per_metre"])
    return NetInstance(
        **arrays, start_node=doc["start_node"], end_node=doc["end_node"], walk_end_node=doc["walk_end_node"],
        K=doc["K"], k_mode=doc["k_mode"], beta_bus=number("weights", "beta_bus"),
        gamma_walk=number("weights", "gamma_walk"), options=NetOptions(**options), source=doc["source"],
    ).validate()


def check_net_instance_dir(folder: str) -> CheckResult:
    try:
        inst = load_net_instance(folder)
    except InvalidInput as exc:
        return CheckResult(STATUS_INVALID_INPUT, [str(exc)], {"field": exc.field})
    return check_net_feasibility(inst)


def instance_kind(folder: str) -> str:
    """'network', 'grid' or 'unknown', from the header of instance.json (no validation)."""
    try:
        with open(os.path.join(folder, NET_JSON), encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict) and doc.get("kind") == NET_KIND:
            return "network"
        return "grid" if isinstance(doc, dict) and doc.get("version") == 1 else "unknown"
    except (OSError, ValueError):
        return "unknown"
