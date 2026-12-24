"""Maps of a world and of the network problem abstracted from it."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LightSource, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .world import (ALLEY, ARTERIAL, COLLECTOR, FLAG_BRIDGE, FLAG_RAIL, FLAG_STAIRS, FLAG_TUNNEL, FOOTPATH, LOCAL,
                    NARROW, World)

INK = "#1f2933"
ROAD = {ARTERIAL: ("#3d4852", 2.6), COLLECTOR: ("#4f5b66", 1.8), LOCAL: ("#6b7785", 1.0),
        NARROW: ("#8793a0", 0.7), ALLEY: ("#a3adb8", 0.5), FOOTPATH: ("#b8862b", 0.6)}
WATER, PARK, RAIL, BLD = "#8fbfe0", "#b9d8a8", "#5b3a8c", "#c9b9a6"
PAX, STOP_OK, END = "#1b6ca8", "#0b7a53", "#e08a00"


def _base(world: World, ax, extent, detail: bool):
    size = world.params.size_m
    x0, x1, y0, y1 = extent or (0.0, size, 0.0, size)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(world.dem, vert_exag=3.0, dx=world.params.res_m,
                                                        dy=world.params.res_m)
    full = (0.0, size, 0.0, size)
    ax.imshow(shade, cmap="Greys_r", vmin=-0.6, vmax=1.25, origin="lower", extent=full, interpolation="bilinear")
    for mask, colour, alpha in ((world.park, PARK, 0.8), (world.water, WATER, 1.0)):
        ax.imshow(np.where(mask, 1.0, np.nan), cmap=ListedColormap([colour]), alpha=alpha, origin="lower",
                  extent=full, interpolation="nearest")
    if len(world.rail_xy):
        ax.plot(world.rail_xy[:, 0], world.rail_xy[:, 1], color=RAIL, lw=1.6, ls=(0, (6, 2)), zorder=3)
    scale = (size / (x1 - x0)) ** 0.5
    for c in (FOOTPATH, ALLEY, NARROW, LOCAL, COLLECTOR, ARTERIAL):
        sel = np.flatnonzero(world.edge_class == c)
        if len(sel) == 0:
            continue
        colour, width = ROAD[c]
        ax.add_collection(LineCollection([world.polyline(e)[:, :2] for e in sel], colors=colour,
                                         linewidths=width * scale, zorder=4 + (5 - c) * 0.1, capstyle="round",
                                         linestyles=":" if c == FOOTPATH else "-"))
    for flag, colour in ((FLAG_BRIDGE, "#ffffff"), (FLAG_TUNNEL, "#f2c14e"), (FLAG_RAIL, "#f2c14e")):
        sel = np.flatnonzero((world.edge_flags & flag) > 0)
        if len(sel):
            ax.add_collection(LineCollection([world.polyline(e)[:, :2] for e in sel], colors=colour,
                                             linewidths=0.9 * scale, zorder=5))
    if detail and len(world.bld_xy):
        c, s = np.cos(world.bld_angle), np.sin(world.bld_angle)
        hw, hd = world.bld_size[:, 0] / 2, world.bld_size[:, 1] / 2
        corners = []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(np.column_stack([world.bld_xy[:, 0] + a * hw * c - b * hd * s,
                                            world.bld_xy[:, 1] + a * hw * s + b * hd * c]))
        polys = np.stack(corners, axis=1)
        shade_b = np.clip(world.bld_floors / 12.0, 0.0, 1.0)
        colours = [(0.79 - 0.35 * t, 0.73 - 0.35 * t, 0.65 - 0.3 * t) for t in shade_b]
        ax.add_collection(PolyCollection(polys, facecolors=colours, edgecolors="none", zorder=3.5))
    if detail:
        one = np.flatnonzero(world.edge_oneway != 0)
        if len(one):
            mid, d = [], []
            for e in one:
                q = world.polyline(e)
                k = len(q) // 2
                mid.append(q[k, :2])
                d.append((q[k + 1, :2] - q[k - 1, :2]) * world.edge_oneway[e])
            mid, d = np.array(mid), np.array(d)
            d /= np.maximum(np.hypot(d[:, 0], d[:, 1])[:, None], 1e-9)
            ax.quiver(mid[:, 0], mid[:, 1], d[:, 0], d[:, 1], color="#c2410c", scale_units="inches", scale=9.0,
                      width=0.0016, headwidth=5, headlength=5, zorder=6)
        sig = world.node_signal > 0
        ax.scatter(world.node_xyz[sig, 0], world.node_xyz[sig, 1], s=7 * scale, color="#d62828", zorder=6.5,
                   linewidths=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x east (m)", color=INK, fontsize=9)
    ax.set_ylabel("y north (m)", color=INK, fontsize=9)
    ax.tick_params(colors=INK, labelsize=8)
    for side in ax.spines.values():
        side.set_color("#9aa5b1")


def _legend(ax, extra=()):
    handles = [Line2D([], [], color=ROAD[c][0], lw=max(1.0, ROAD[c][1]), ls=":" if c == FOOTPATH else "-",
                      label=name) for c, name in ((ARTERIAL, "arterial"), (COLLECTOR, "collector"),
                                                  (LOCAL, "local street"), (NARROW, "narrow street"),
                                                  (ALLEY, "alley (no bus)"), (FOOTPATH, "footpath / stairs"))]
    handles += [Line2D([], [], color=RAIL, lw=1.6, ls=(0, (6, 2)), label="railway"),
                Patch(color=WATER, label="river"), Patch(color=PARK, label="park"),
                Patch(color=BLD, label="building (darker = taller)"),
                Line2D([], [], color="#d62828", marker="o", ls="", ms=4, label="traffic signal"),
                Line2D([], [], color="#c2410c", marker=">", ls="", ms=5, label="one-way street")]
    handles += list(extra)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def plot_world(world: World, path: str, extent=None, title: str | None = None, dpi: int = 140) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 10.0))
    _base(world, ax, extent, detail=True)
    s = world.summary()
    ax.set_title(title or f"world seed {world.params.seed}: {s['size_m'] / 1000:g} km square, "
                          f"{s['street_segments']} street segments, {s['buildings']} buildings, "
                          f"{s['residents']} residents", color=INK, fontsize=11)
    _legend(ax)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_world_3d(world: World, path: str, extent, tilt_deg: float = 38.0, dpi: int = 140) -> None:
    """Oblique view from the south of a part of the world: draped terrain and streets, buildings as boxes.

    Drawn with a painter's algorithm (far to near), true to scale: screen x = east,
    screen y = north * sin(tilt) + height * cos(tilt).
    """
    from scipy import ndimage
    x0, x1, y0, y1 = extent
    res, n = world.params.res_m, world.n
    sin_t, cos_t = np.sin(np.radians(tilt_deg)), np.cos(np.radians(tilt_deg))
    ix0, ix1, iy0, iy1 = int(x0 / res), int(x1 / res) + 1, int(y0 / res), int(y1 / res) + 1
    Z = world.dem[iy0:iy1, ix0:ix1]
    rgb = np.empty(Z.shape + (3,))
    rgb[:] = (0.80, 0.83, 0.74)
    rgb[world.park[iy0:iy1, ix0:ix1]] = (0.66, 0.82, 0.60)
    rgb[world.water[iy0:iy1, ix0:ix1]] = (0.52, 0.72, 0.87)
    for c in (FOOTPATH, ALLEY, NARROW, LOCAL, COLLECTOR, ARTERIAL):        # streets are painted onto the ground
        sel = np.flatnonzero(world.edge_class == c)
        if len(sel) == 0:
            continue
        pts = np.vstack([world.polyline(e)[:, :2] for e in sel])
        mask = np.zeros((n, n), dtype=bool)
        mask[np.clip(np.round(pts[:, 1] / res).astype(int), 0, n - 1),
             np.clip(np.round(pts[:, 0] / res).astype(int), 0, n - 1)] = True
        grow = int(round(world.edge_width[sel[0]] / 2 / res))
        if grow:
            mask = ndimage.binary_dilation(mask, iterations=grow)
        tone = 0.30 + 0.07 * c
        rgb[mask[iy0:iy1, ix0:ix1]] = (tone, tone + 0.02, tone + 0.05) if c != FOOTPATH else (0.72, 0.53, 0.17)
    shade = LightSource(azdeg=315, altdeg=45).shade_rgb(rgb, Z, vert_exag=2.5, dx=res, dy=res)
    xs, ys = (np.arange(ix0, ix1 + 1) - 0.5) * res, (np.arange(iy0, iy1 + 1) - 0.5) * res
    XE, YE = np.meshgrid(xs, ys)
    ZE = world.z_at(np.clip(XE, 0, world.params.size_m), np.clip(YE, 0, world.params.size_m))
    fig, ax = plt.subplots(figsize=(13.5, 9.0))
    ax.pcolormesh(XE[::-1], (YE * sin_t + ZE * cos_t)[::-1], shade[::-1], shading="flat", rasterized=True)

    inside = np.flatnonzero((world.bld_xy[:, 0] > x0 + 25) & (world.bld_xy[:, 0] < x1 - 25) &
                            (world.bld_xy[:, 1] > y0 + 25) & (world.bld_xy[:, 1] < y1 - 25))
    polys, colours = [], []
    for b in inside[np.argsort(-world.bld_xy[inside, 1], kind="stable")]:      # far buildings first
        cx, cy = world.bld_xy[b]
        c, s_ = np.cos(world.bld_angle[b]), np.sin(world.bld_angle[b])
        hw, hd = world.bld_size[b] / 2
        base = np.array([(cx + a * hw * c - d * hd * s_, cy + a * hw * s_ + d * hd * c)
                         for a, d in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        z0 = world.z_at(cx, cy)
        z1 = z0 + 3.2 * world.bld_floors[b]
        t = min(1.0, world.bld_floors[b] / 12.0)
        tone = np.array((0.86 - 0.22 * t, 0.80 - 0.22 * t, 0.72 - 0.2 * t))
        for k in range(4):
            p, q = base[k], base[(k + 1) % 4]
            normal = np.array([q[1] - p[1], -(q[0] - p[0])])
            if normal[1] < 0:                                                 # this wall faces the viewer
                polys.append([(p[0], p[1] * sin_t + z0 * cos_t), (q[0], q[1] * sin_t + z0 * cos_t),
                              (q[0], q[1] * sin_t + z1 * cos_t), (p[0], p[1] * sin_t + z1 * cos_t)])
                colours.append(tone * (0.62 if normal[0] > 0 else 0.78))
        polys.append([(x, y * sin_t + z1 * cos_t) for x, y in base])
        colours.append(tone)
    ax.add_collection(PolyCollection(polys, facecolors=colours, edgecolors="#3a3a3a", linewidths=0.15))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0 * sin_t + float(Z.min()) * cos_t - 5, y1 * sin_t + float(Z.max()) * cos_t + 60)
    ax.set_aspect("equal")
    ax.set_xlabel("x east (m)", color=INK, fontsize=9)
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"oblique view from the south, true to scale: {x1 - x0:g} m x {y1 - y0:g} m of world seed "
                 f"{world.params.seed} (ground rises {float(Z.max() - Z.min()):.0f} m in this view)",
                 color=INK, fontsize=11)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_network(inst, world: World, path: str, zoom_half: float = 300.0, dpi: int = 140) -> None:
    """The abstracted problem on top of its world: the whole map, and a close-up of the busiest neighbourhood."""
    from .network import legal_sites, useful_arcs
    useful = useful_arcs(inst)
    legal = legal_sites(inst, useful)
    seg = np.stack([inst.bus_node_xyz[inst.arc_tail, :2], inst.bus_node_xyz[inst.arc_head, :2]], axis=1)
    pos, inverse = (np.unique(inst.pax_xyz[:, :2], axis=0, return_inverse=True) if inst.n_passengers
                    else (np.zeros((0, 2)), np.zeros(0, dtype=int)))
    weight = np.bincount(np.ravel(inverse), weights=inst.pax_weight, minlength=len(pos))
    if len(pos):
        near = (np.hypot(pos[:, None, 0] - pos[None, :, 0], pos[:, None, 1] - pos[None, :, 1]) <= zoom_half)
        centre = pos[int(np.argmax(near @ weight))]
    else:
        centre = inst.bus_node_xyz[inst.end_node, :2]
    size = world.params.size_m
    cx = float(np.clip(centre[0], zoom_half, size - zoom_half))
    cy = float(np.clip(centre[1], zoom_half, size - zoom_half))
    extent = (cx - zoom_half, cx + zoom_half, cy - zoom_half, cy + zoom_half)

    fig, axes = plt.subplots(1, 2, figsize=(21.0, 9.6))
    for ax, ext, detail in ((axes[0], None, False), (axes[1], extent, True)):
        _base(world, ax, ext, detail)
        lw = 1.3 if ext is None else 2.4
        ax.add_collection(LineCollection(seg[~useful], colors="#e07a3f", linewidths=lw * 0.7, zorder=7))
        ax.add_collection(LineCollection(seg[useful], colors=STOP_OK, linewidths=lw, zorder=7.2))
        if len(pos):
            ax.scatter(pos[:, 0], pos[:, 1], s=(14 + 9 * weight) * (1.0 if ext is None else 2.2), color=PAX,
                       alpha=0.85, edgecolors="white", linewidths=0.6, zorder=9)
        for node, marker, name in ((inst.start_node, "s", "A"), (inst.end_node, "*", "B")):
            x, y = inst.bus_node_xyz[node, :2]
            ax.scatter([x], [y], s=260 if marker == "*" else 120, marker=marker, color=END, edgecolors=INK,
                       linewidths=1.1, zorder=10)
            if ext is None or (ext[0] < x < ext[1] and ext[2] < y < ext[3]):
                ax.annotate(name, (x, y), xytext=(7, 7), textcoords="offset points", color=INK, fontsize=12,
                            fontweight="bold", zorder=11)
    axes[0].plot([extent[0], extent[1], extent[1], extent[0], extent[0]],
                 [extent[2], extent[2], extent[3], extent[3], extent[2]], color=INK, lw=1.2, zorder=12)
    ax = axes[1]
    wseg = np.stack([inst.walk_node_xyz[inst.walk_tail, :2], inst.walk_node_xyz[inst.walk_head, :2]], axis=1)
    mid = wseg.mean(axis=1)
    inside = (mid[:, 0] > extent[0]) & (mid[:, 0] < extent[1]) & (mid[:, 1] > extent[2]) & (mid[:, 1] < extent[3])
    ax.add_collection(LineCollection(wseg[inside], colors="#7b2cbf", linewidths=0.7, alpha=0.8, zorder=7.5))
    ax.scatter(inst.site_xyz[~legal, 0], inst.site_xyz[~legal, 1], s=9, color="#e07a3f", zorder=8, linewidths=0)
    ax.scatter(inst.site_xyz[legal, 0], inst.site_xyz[legal, 1], s=9, color="#ffd60a", edgecolors=INK,
               linewidths=0.25, zorder=8.2)
    k = inst.source.get("abstraction", {})
    axes[0].set_title(f"algorithm input: {inst.n_arcs} bus arcs, {int(legal.sum())} usable stop sites, "
                      f"{inst.n_passengers} passengers at {len(pos)} doors, K = {inst.K}", color=INK, fontsize=11)
    ax.set_title(f"close-up ({2 * zoom_half:g} m): stop sites sit on the kerb of one travel direction; "
                 f"sample spacing x{k.get('stride', 1)}", color=INK, fontsize=11)
    extra = [Line2D([], [], color=STOP_OK, lw=2.2, label="street a bus route can use"),
             Line2D([], [], color="#e07a3f", lw=1.6, label="wide enough, but no way back out (no U-turn)"),
             Line2D([], [], color="#7b2cbf", lw=1.0, label="walking network (pavements, crossings, paths)"),
             Line2D([], [], color="#ffd60a", marker="o", ls="", ms=5, mec=INK, mew=0.4, label="stop site (usable)"),
             Line2D([], [], color="#e07a3f", marker="o", ls="", ms=4, label="stop site on an unusable arc"),
             Line2D([], [], color=PAX, marker="o", ls="", ms=7, label="passengers (area = total weight)"),
             Line2D([], [], color=END, marker="s", ls="", ms=8, mec=INK, label="A start / B end (star)")]
    _legend(ax, extra)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_solution(inst, world: World, sol: dict, path: str, dpi: int = 140) -> None:
    """A solution on its world: the route, the stops in visiting order, and who walks where."""
    route = np.array(sol["route_arcs"], dtype=int)
    line = np.vstack([inst.bus_node_xyz[inst.arc_tail[route[0]], :2], inst.bus_node_xyz[inst.arc_head[route], :2]])
    stops = inst.site_xyz[sol["sites"], :2] if sol["sites"] else np.zeros((0, 2))
    pts = np.vstack([line, inst.pax_xyz[:, :2]])
    size, pad = world.params.size_m, 200.0
    x0, x1 = max(0.0, pts[:, 0].min() - pad), min(size, pts[:, 0].max() + pad)
    y0, y1 = max(0.0, pts[:, 1].min() - pad), min(size, pts[:, 1].max() + pad)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx, cy = float(np.clip(cx, side / 2, size - side / 2)), float(np.clip(cy, side / 2, size - side / 2))
    extent = (cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2)
    fig, ax = plt.subplots(figsize=(13.5, 10.5))
    _base(world, ax, extent, detail=side < 2500)
    end_xy = inst.walk_node_xyz[inst.walk_end_node, :2]
    walks, colours = [], []
    for i, target in enumerate(sol["assignment"]):
        to = end_xy if target == -1 else inst.site_xyz[target, :2]
        walks.append([inst.pax_xyz[i, :2], to])
        colours.append("#7b2cbf" if target == -1 else PAX)
    ax.add_collection(LineCollection(walks, colors=colours, linewidths=1.0, alpha=0.8, zorder=8))
    ax.plot(line[:, 0], line[:, 1], color="white", lw=5.0, zorder=8.4, solid_capstyle="round")
    ax.plot(line[:, 0], line[:, 1], color="#d62828", lw=2.6, zorder=8.5, solid_capstyle="round")
    step = max(1, len(line) // 40)
    d = line[step::step] - line[:-step:step]
    ax.quiver(line[:-step:step, 0], line[:-step:step, 1], d[:, 0], d[:, 1], angles="xy", scale_units="xy", scale=2.2,
              width=0.003, color="#7a0c0c", zorder=8.7)
    pos, inverse = np.unique(inst.pax_xyz[:, :2], axis=0, return_inverse=True)
    weight = np.bincount(np.ravel(inverse), weights=inst.pax_weight, minlength=len(pos))
    ax.scatter(pos[:, 0], pos[:, 1], s=16 + 10 * weight, color=PAX, alpha=0.9, edgecolors="white", linewidths=0.6,
               zorder=9)
    ax.scatter(stops[:, 0], stops[:, 1], s=210, color="#ffd60a", edgecolors=INK, linewidths=1.2, zorder=10)
    for k, (x, y) in enumerate(stops):
        ax.annotate(str(k + 1), (x, y), ha="center", va="center", fontsize=9, fontweight="bold", color=INK, zorder=11)
    for node, marker, name in ((inst.start_node, "s", "A"), (inst.end_node, "*", "B")):
        x, y = inst.bus_node_xyz[node, :2]
        ax.scatter([x], [y], s=300 if marker == "*" else 130, marker=marker, color=END, edgecolors=INK,
                   linewidths=1.1, zorder=10)
        below = y > extent[3] - 0.04 * side                  # at the top edge the label goes under the marker
        ax.annotate(name, (x, y), xytext=(8, -18 if below else 8), textcoords="offset points", color=INK,
                    fontsize=12, fontweight="bold", zorder=11)
    cost = sol["cost"]
    terminal = "A" if inst.options.board_at_A else "B"
    n_b = sum(1 for t in sol["assignment"] if t == -1)
    gap = f", lower bound {sol['lower_bound']:.0f} (gap {sol['gap_percent']:.1f}%)" if "lower_bound" in sol else ""
    ax.set_title(f"{sol.get('status', '')}: total {cost['total']:.0f} = setup {cost['setup']:.0f} + "
                 f"{inst.beta_bus:g} x drive {cost['drive']:.0f} + {inst.gamma_walk:g} x walk {cost['walk']:.0f}{gap}\n"
                 f"{len(stops)} stops in visiting order; {n_b} of {inst.n_passengers} passengers walk to {terminal}",
                 color=INK, fontsize=10.5)
    extra = [Line2D([], [], color="#d62828", lw=2.6, label="bus route"),
             Line2D([], [], color="#ffd60a", marker="o", ls="", ms=11, mec=INK, label="stop (number = visiting order)"),
             Line2D([], [], color=PAX, marker="o", ls="", ms=7, label="passengers (area = total weight)"),
             Line2D([], [], color=PAX, lw=1.0, label="walks to a stop (drawn straight)"),
             Line2D([], [], color="#7b2cbf", lw=1.0, label=f"walks to {terminal} (drawn straight)"),
             Line2D([], [], color=END, marker="s", ls="", ms=8, mec=INK, label="A start / B end (star)")]
    _legend(ax, extra)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
