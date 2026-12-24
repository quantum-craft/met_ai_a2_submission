"""Drawing an instance (and later a solution) to an image file."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from .grid import legal_stop_cells  # noqa: E402
from .instance import DIRS, Instance  # noqa: E402

INK = "#1f2933"
ZONE = "#b3202a"
PAX = "#1b6ca8"
END = "#e08a00"


def plot_instance(inst: Instance, path: str, title: str | None = None, dpi: int = 130) -> None:
    rows, cols = inst.shape
    scale = min(11.0 / cols, 8.0 / rows)
    fig, ax = plt.subplots(figsize=(max(4.5, cols * scale) + 2.6, max(3.5, rows * scale) + 0.9))

    # terrain: one hue, light = cheap to drive
    drive = np.where(inst.drivable(), inst.drive_cost, np.nan)
    im = ax.imshow(drive, cmap="Greys", vmin=0.0, vmax=max(4.0, float(np.nanmax(drive))) * 1.15,
                   origin="upper", interpolation="nearest")
    blocked = np.where(inst.drivable(), np.nan, 1.0)
    ax.imshow(blocked, cmap=ListedColormap([ZONE]), alpha=0.55, origin="upper", interpolation="nearest")
    no_stop = np.where(~legal_stop_cells(inst) & inst.drivable(), 1.0, np.nan)
    if np.isfinite(no_stop).any():
        ax.imshow(no_stop, cmap=ListedColormap(["#7a5cc0"]), alpha=0.25, origin="upper", interpolation="nearest")

    # one-way cells: an arrow in the mean allowed direction
    if inst.drive_exit_mask is not None:
        one_way = (inst.drive_exit_mask != 255) & inst.drivable()
        rs, cs = np.nonzero(one_way)
        if len(rs):
            u = np.zeros(len(rs))
            v = np.zeros(len(rs))
            for k, (dr, dc) in enumerate(DIRS):
                bit = ((inst.drive_exit_mask[rs, cs] >> k) & 1).astype(np.float64)
                u += bit * dc
                v += bit * dr
            norm = np.maximum(np.hypot(u, v), 1e-9)
            step = max(1, len(rs) // 400)
            ax.quiver(cs[::step], rs[::step], (u / norm)[::step], (v / norm)[::step], angles="xy",
                      scale_units="xy", scale=1.6, width=0.0025, color="#0b7a53", zorder=3)

    # passengers: one marker per distinct position, area proportional to the total weight there
    p = inst.passengers
    if len(p):
        pos, inverse = np.unique(p[:, :2], axis=0, return_inverse=True)
        weight = np.bincount(inverse.ravel(), weights=p[:, 2], minlength=len(pos))
        ax.scatter(pos[:, 1], pos[:, 0], s=10 + 9 * weight, color=PAX, alpha=0.75, edgecolors="white",
                   linewidths=0.5, zorder=4, label=f"passengers ({len(p)} at {len(pos)} positions)")
    for name, cell, marker in (("A (start)", inst.A, "s"), ("B (end)", inst.B, "*")):
        ax.scatter([cell[1]], [cell[0]], s=190 if marker == "*" else 90, marker=marker, color=END,
                   edgecolors=INK, linewidths=1.0, zorder=5, label=name)
        ax.annotate(name[0], (cell[1], cell[0]), xytext=(6, 6), textcoords="offset points", color=INK,
                    fontsize=10, fontweight="bold", zorder=6)

    ax.scatter([], [], s=70, marker="s", color=ZONE, alpha=0.55, label="bus cannot enter")
    if np.isfinite(no_stop).any():
        ax.scatter([], [], s=70, marker="s", color="#7a5cc0", alpha=0.25, label="no stop possible")
    if inst.drive_exit_mask is not None:
        ax.plot([], [], color="#0b7a53", label="one-way")
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_xlabel(f"col   (cell size {inst.cell_size:g})", color=INK)
    ax.set_ylabel("row", color=INK)
    ax.tick_params(colors=INK, labelsize=8)
    for side in ax.spines.values():
        side.set_color("#9aa5b1")
    ax.set_title(title or f"{rows} x {cols} grid, K = {inst.K} ({inst.k_mode}), "
                          f"beta = {inst.beta_bus:g}, gamma = {inst.gamma_walk:g}", color=INK, fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("driving cost multiplier", color=INK, fontsize=9)
    cbar.ax.tick_params(labelsize=8, colors=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=8, frameon=False)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
