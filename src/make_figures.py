"""Draw the summary figure from results/results.json.

    navrl-figure                 # reads results/results.json in the working directory
    navrl-figure path/to/results.json out.png

Two panels: the outcome split per scene (success / collision / timeout), and the
closest approach per scene. Nothing here touches the policy, so the figure can be
redrawn from the shipped numbers without torch.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SUCCESS = "#00C8E6"
COLLISION = "#E4572E"
TIMEOUT = "#B0B0B0"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    src = argv[0] if argv else os.path.join("results", "results.json")
    dst = argv[1] if len(argv) > 1 else os.path.join("results", "fig_nav_scenarios.png")

    with open(src, encoding="utf-8") as fh:
        scenes = json.load(fh)

    names = [s["scenario"] for s in scenes]
    x = np.arange(len(names))
    width = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    succ = [s["success_rate"] for s in scenes]
    coll = [s["collision_rate"] for s in scenes]
    tout = [s["timeout_rate"] for s in scenes]
    ax1.bar(x - width, succ, width, label="success", color=SUCCESS)
    ax1.bar(x, coll, width, label="collision", color=COLLISION)
    ax1.bar(x + width, tout, width, label="timeout", color=TIMEOUT)
    for xs, vals in ((x - width, succ), (x, coll), (x + width, tout)):
        for xi, v in zip(xs, vals):
            ax1.text(xi, v + 2, "%.0f" % v, ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("robot runs (%)")
    ax1.set_title("Outcome per scene (%d robots x %d episodes)"
                  % (scenes[0]["robots"], scenes[0]["episodes"]), fontsize=10)
    ax1.legend(fontsize=8, framealpha=0.9)
    ax1.grid(axis="y", color="#e8e8e8", linewidth=0.6)
    ax1.set_axisbelow(True)

    mean_c = [s["mean_min_clearance"] for s in scenes]
    worst_c = [s["worst_min_clearance"] for s in scenes]
    ax2.bar(x - width / 1.6, mean_c, width * 1.3, label="mean closest approach", color="#7B6CF6")
    ax2.bar(x + width / 1.6, worst_c, width * 1.3, label="worst closest approach", color="#F2A93B")
    ax2.axhline(0.0, color="#444444", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=9)
    ax2.set_ylabel("clearance to obstacle surface (m)")
    ax2.set_title("Closest approach (0 = hull touch, <0 = overlap)", fontsize=10)
    ax2.legend(fontsize=8, framealpha=0.9)
    ax2.grid(axis="y", color="#e8e8e8", linewidth=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    fig.savefig(dst, dpi=200)
    print("wrote", dst)
    return dst


if __name__ == "__main__":
    main()
