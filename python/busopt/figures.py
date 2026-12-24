"""Headless plots for the daily-cost scenarios, where -1 means boarding at A."""
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from scipy.sparse.csgraph import dijkstra

from .network import walk_graph


INK, MUTED, RULE = "#142f42", "#486270", "#dce5e7"
SETUP, DRIVE, WALK, CLOSED = "#edb640", "#d94620", "#097d90", "#8b32a4"
PARTS = (("setup", "New stops", SETUP), ("drive", "Bus travel", DRIVE), ("walk", "Walking", WALK))


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")


def _walks(inst, assignment):
    """One reverse Dijkstra per boarding point. Keep ties assigned to different stops."""
    reverse = walk_graph(inst).T.tocsr()
    assignment = np.asarray(assignment)
    paths = []
    for site in np.unique(assignment):
        riders = np.flatnonzero(assignment == site)
        target = int(inst.walk_end_node if site == -1 else inst.site_walk_node[site])
        if inst.options.walk_metric == "euclidean":
            point = inst.walk_node_xyz[target] if site == -1 else inst.site_xyz[site]
            paths.extend([inst.pax_xyz[i, :2], point[:2]] for i in riders)
            continue
        _, successor = dijkstra(reverse, indices=target, return_predecessors=True)
        for i in riders:
            nodes = [int(inst.pax_walk_node[i])]
            while nodes[-1] != target:
                nxt = int(successor[nodes[-1]])
                if nxt < 0:
                    raise ValueError("An assigned boarding point is unreachable on foot")
                nodes.append(nxt)
            paths.append(np.vstack((inst.pax_xyz[i, :2], inst.walk_node_xyz[nodes, :2])))
    return paths


def _labels(ax, xy, forbidden, route):
    """Keep stop numbers apart in screen space. A leader locates any offset label."""
    anchors = ax.transData.transform(xy)
    blocked = list(ax.transData.transform(forbidden))
    road = ax.transData.transform(route)
    radius = 12 * ax.figure.dpi / 72
    theta = np.arange(8) * np.pi / 4
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    for i, anchor in enumerate(anchors):
        position = anchor
        for offset in (0, 2.2, 3.5, 5):
            trials = anchor + directions * radius * offset
            obstacles = blocked + list(anchors[i + 1:])
            if obstacles:
                distances = np.linalg.norm(trials[:, None] - np.array(obstacles), axis=2)
                # Move the endpoint label if it would hide a nearby new stop.
                trials = trials[distances.min(axis=1) > 2 * radius]
            trials = [p for p in trials if ax.bbox.padded(-radius).contains(*p)]
            if trials:
                # Prefer an offset facing away from the road so bends remain visible.
                space = np.linalg.norm(np.array(trials)[:, None] - road, axis=2).min(axis=1)
                position = trials[np.argmax(space)]
                break
        blocked.append(position)
        point = ax.transData.inverted().transform(position)
        if not np.array_equal(position, anchor):
            ax.plot(*np.vstack((xy[i], point)).T, "-o", ms=3, lw=1, color=INK, zorder=7)
        endpoint = i < 2
        ax.text(*point, "AB"[i] if endpoint else str(i - 1), ha="center", va="center",
                size=11, weight="bold", color="white" if endpoint else INK, zorder=8,
                bbox=dict(boxstyle=("round" if endpoint else "circle") + ",pad=.31",
                          fc=INK if endpoint else "#ffda72", ec="white" if endpoint else INK, lw=1.1))


def plot_map(inst, solution, path, *, closed_arcs=()):
    """Map a verified solution. Closed arcs retain their original geometry in inst."""
    sites = solution["sites"]
    route = solution["route_arcs"]
    closed = np.asarray(list(closed_arcs), dtype=int)
    if np.intersect1d(closed, route).size:
        raise ValueError("A closed arc appears in the proposed route")
    fig = Figure(figsize=(15, 8))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.024, .07, .53, .89), aspect="equal")
    bus = inst.bus_node_xyz[:, :2]
    streets = bus[np.column_stack((inst.arc_tail, inst.arc_head))]
    ax.add_collection(LineCollection(streets, colors="#ccd7dc", linewidths=.75))
    paths = _walks(inst, solution["assignment"])
    ax.add_collection(LineCollection(paths, colors=WALK, linewidths=1.55, zorder=2))
    homes, counts = np.unique(inst.pax_xyz[:, :2], axis=0, return_counts=True)
    ax.scatter(*homes.T, s=27 + 10 * counts, color=WALK, edgecolor="white", linewidth=1, zorder=3)
    line = bus[[inst.start_node, *inst.arc_head[route]]]
    for color, lw in (("white", 5.8), (DRIVE, 3.2)):
        ax.plot(*line.T, lw=lw, color=color, zorder=4, solid_capstyle="round")
    closed_xy = np.unique(streets[closed].mean(axis=1), axis=0)
    if closed.size:
        ax.add_collection(LineCollection(streets[closed], colors=CLOSED, linewidths=4, zorder=5))
        ax.scatter(*closed_xy.T, s=92, color=CLOSED, marker="x", linewidth=2.6, zorder=6)
    ax.margins(.05)
    ax.set_axis_off()
    ax.autoscale_view()
    ax.set_autoscale_on(False)
    ax.apply_aspect()
    # Place arrowheads along the polyline, using map scale instead of arc indices.
    dist = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    spacing = np.ptp(ax.get_xlim()) / 10
    where = np.arange(.5 * spacing, dist[-1], spacing)
    if len(where):
        points = np.column_stack([np.interp(where, dist, col) for col in line.T])
        vectors = np.diff(line, axis=0)[np.searchsorted(dist, where, side="right") - 1]
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        ax.quiver(*points.T, *vectors.T, angles="xy", scale=58, width=.005, headwidth=3.6,
                  headlength=3.5, headaxislength=3.5, pivot="mid", color="#9a2810", zorder=5)
    xy = np.vstack((line[[0, -1]], inst.site_xyz[sites, :2]))
    _labels(ax, xy, np.vstack((closed_xy, homes)), line)
    keys = [Line2D([], [], label="Bus route", color=DRIVE, lw=3),
            Line2D([], [], label="Homes & walks", color=WALK, marker="o", lw=1.5),
            Line2D([], [], label="Stop order", marker="o", color=INK, mfc="#ffda72", ms=9, ls="")]
    if closed.size:
        keys.append(Line2D([], [], label="Bus closure", marker="x", color=CLOSED, lw=2))
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(.29, .046), ncols=len(keys),
               frameon=False, labelcolor=INK, fontsize=11, columnspacing=1.4, handlelength=1.55)

    left, right = .592, .964
    def text(y, value, size=13, color=INK, *, end=False, bold=False):
        fig.text(right if end else left, y, value, size=size, color=color, va="center",
                 ha="right" if end else "left", weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(Line2D([left, right], [y, y], lw=1, color=RULE, transform=fig.transFigure))

    length = inst.arc_length_m[route].sum() / 1000
    text(.925, "BUS NETWORK    /    A TO B", 11, WALK, bold=True)
    text(.84, f"{length:.2f} km route", 29, bold=True)
    text(.775, f"{len(sites)} of {inst.K} new stops   ·   {inst.n_passengers} passengers", 15, MUTED)
    rule(.717)
    cost = solution["cost"]
    text(.643, "Daily cost", 16, bold=True)
    text(.643, f'{cost["total"]:,.2f}', 25, end=True, bold=True)
    n = inst.options.trips_per_period
    weights = (1, n * inst.beta_bus, n * inst.gamma_walk)
    for i, ((key, label, color), scale) in enumerate(zip(PARTS, weights)):
        y = .553 - .06 * i
        fig.add_artist(Line2D([left, left+.01], [y, y], lw=6, color=color, transform=fig.transFigure))
        fig.text(left+.023, y, label, size=14, color=INK, va="center")
        text(y, f"{cost[key] * scale:,.2f}", 14, end=True)
    rule(.373)
    text(.315, "Passengers boarding", 15, bold=True)
    board = Counter(solution["assignment"])
    columns = min(9, len(sites) + 1)
    rows = (len(sites) + columns) // columns
    for i, site in enumerate([-1, *sites]):
        x = left + (right - left) * (i % columns + .5) / columns
        y = .218 - .16 * (i // columns) / rows
        fig.text(x, y, str(i) if i else "A", size=11, color=MUTED, ha="center", va="center")
        fig.text(x, y - .065 / rows, str(board[site]), size=16, weight="bold", color=INK, ha="center", va="center")
    text(.046, "A is an existing stop. All passengers alight at B.", 11, MUTED)
    _save(fig, path)


def plot_sweep(rows, path):
    """Show weighted daily costs and actual stop counts at the tested caps."""
    rows = sorted(rows, key=lambda row: row["k"])
    k = np.array([row["k"] for row in rows])
    fig = Figure(figsize=(12, 7.5))
    FigureCanvasAgg(fig)
    fig.text(.10, .905, "Daily cost by stop limit", size=23, weight="bold", color=INK)
    fig.text(.10, .85, "A remains open at every limit. The bars show weighted costs.", size=12, color=MUTED)
    upper, lower = fig.subplots(2, sharex=True, height_ratios=(3, 1))
    fig.subplots_adjust(left=.10, right=.965, bottom=.115, top=.74, hspace=.22)
    bottom = np.zeros(len(rows))
    for key, label, color in PARTS:
        values = np.array([row[key] for row in rows])
        upper.bar(k, values, bottom=bottom, width=.68, color=color, label=label)
        bottom += values
    upper.plot(k, [row["total"] for row in rows], "-o", color=INK, lw=1.8, label="Total cost")
    upper.set_ylabel("Cost per day", color=INK, labelpad=10)
    upper.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    upper.legend(ncols=4, frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1.01), labelcolor=INK)
    lower.plot(k, k, "--", color=MUTED, lw=1.2, label="Limit")
    lower.plot(k, [row["stops"] for row in rows], "-o", color=WALK, lw=2, label="New stops used")
    lower.set_ylabel("Stops", color=INK, labelpad=10)
    lower.yaxis.get_major_locator().set_params(integer=True, nbins=4)
    lower.set(xticks=k, ylim=(-.5, max(k) + .5))
    lower.set_xlabel("Maximum number of new stops", color=INK, labelpad=10)
    lower.legend(frameon=False, loc="upper left", ncols=2, labelcolor=INK)
    for ax in (upper, lower):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.tick_params(length=0, pad=7, labelcolor=MUTED)
        ax.margins(x=.02)
    _save(fig, path)
