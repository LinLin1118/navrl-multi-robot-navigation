import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from matplotlib import cm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "navrl_pretrained"))
import torch
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state
from agent import Agent

import scenarios as sc
from scenarios import (make_robots, make_static, make_dynamic, radii,
                       safety_filter, step_dynamic)

DEVICE = torch.device("cpu")
SEED = 0
np.random.seed(SEED)

MAP = 18.0
# Geometry constants come from scenarios.py so the tested module and the runner
# cannot drift apart; only the rendering / sensor settings live here.
DT = sc.DT
STEPS = sc.STEPS
GOAL_R = sc.GOAL_RADIUS
N_ROBOTS = sc.N_ROBOTS
LIDAR_RANGE = 4.0
HRES = 10.0
VFOV = [-10.0, 0.0, 10.0, 20.0]

# Frames and results go next to the working directory, not next to the module, so the
# same code works when it is run from a source checkout and when it is pip-installed.
OUTROOT = os.path.join(os.getcwd(), "runs", "frames")

COLORS = [cm.tab10(i) for i in range(10)]
DYN_PALETTE = ["#f2c14e", "#f4a07a", "#c9a7e0", "#8fd3c7", "#eda3c0",
               "#b9d48b", "#9bb7e0", "#f0b7a4", "#a9d6e5", "#d9c27a"]


def run(scenario, n_dyn, n_static, outdir, seed):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    for f in os.listdir(outdir):
        os.remove(os.path.join(outdir, f))

    starts, goals, vels, dirs = make_robots(rng)
    positions = [p.copy() for p in starts]
    static = make_static(n_static, starts, goals, rng) if n_static else []
    dyn_pos, dyn_vel = make_dynamic(n_dyn, rng) if n_dyn else ([], [])
    dyn_r = radii(n_dyn, rng) if n_dyn else []

    trajs = [[p.copy()] for p in positions]
    reached = [False] * N_ROBOTS
    arrived_t = [None] * N_ROBOTS
    min_clear = [np.inf] * N_ROBOTS
    collisions = [0] * N_ROBOTS
    agent = Agent(device=DEVICE)

    figs = []
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(9, 7.2), dpi=100)
    ax.set_xlim(-MAP, MAP)
    ax.set_ylim(-MAP, MAP)
    ax.set_aspect("equal")
    ax.grid(True, color="#e8e8e8", linewidth=0.6)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    for spine in ax.spines.values():
        spine.set_color("#333333")

    header = fig.text(0.09, 0.955, "", fontsize=9, fontweight="bold")

    # legend proxies
    from matplotlib.lines import Line2D
    handles = []
    for i in range(N_ROBOTS):
        handles.append(Line2D([0], [0], marker="o", linestyle="None", color=COLORS[i],
                              label="Robot %d" % (i + 1), markersize=6))
    if n_dyn:
        handles.append(Line2D([0], [0], marker="o", linestyle="None", color="#f2c14e",
                              label="Dynamic obstacle", markersize=6))
    if n_static:
        handles.append(Line2D([0], [0], marker="o", linestyle="None", color="#b0b0b0",
                              label="Static obstacle", markersize=6,
                              markeredgecolor="#8c8c8c"))
    ax.legend(handles=handles, loc="upper left", fontsize=7.5, framealpha=0.95,
              borderpad=0.5, labelspacing=0.35)

    for (ox, oy, orr) in static:
        ax.add_patch(Circle((ox, oy), orr, color="#b0b0b0", alpha=0.85, zorder=2))

    for i in range(N_ROBOTS):
        ax.plot(goals[i][0], goals[i][1], marker="*", markersize=12,
                color=COLORS[i], markeredgecolor="#666666", linestyle="None", zorder=3)

    dyn_scatter = None
    dyn_patches = []
    if n_dyn:
        dyn_colors = [DYN_PALETTE[i % len(DYN_PALETTE)] for i in range(n_dyn)]
        for i in range(n_dyn):
            c = Circle((dyn_pos[i][0], dyn_pos[i][1]), dyn_r[i],
                       color=dyn_colors[i], alpha=0.92, zorder=2)
            ax.add_patch(c)
            dyn_patches.append(c)

    robot_dots = []
    traj_lines = []
    for i in range(N_ROBOTS):
        dot, = ax.plot([], [], "o", markersize=9.5, color=COLORS[i],
                       markeredgecolor="#222222", markeredgewidth=0.8, zorder=7)
        line, = ax.plot([], [], "-", linewidth=1.6, color=COLORS[i], alpha=0.9, zorder=4)
        robot_dots.append(dot)
        traj_lines.append(line)

    name = scenario
    for step in range(STEPS):
        t = step * DT
        if n_dyn:
            step_dynamic(dyn_pos, dyn_vel, rng, step)
            for i, c in enumerate(dyn_patches):
                c.set_center((dyn_pos[i][0], dyn_pos[i][1]))

        for i in range(N_ROBOTS):
            pos = positions[i]
            if reached[i]:
                continue
            goal = goals[i]
            dist = np.linalg.norm(goal - pos)
            if dist < GOAL_R:
                reached[i] = True
                arrived_t[i] = t
                continue

            all_pos = [positions[j] for j in range(N_ROBOTS)] + [d for d in dyn_pos]
            all_vel = [vels[j] for j in range(N_ROBOTS)] + [d for d in dyn_vel]

            state = get_robot_state(pos, goal, vels[i], dirs[i], device=DEVICE)
            lidar, _, _ = get_ray_cast(pos, static, max_range=LIDAR_RANGE, hres_deg=HRES,
                                       vfov_angles_deg=VFOV,
                                       start_angle_deg=np.degrees(np.arctan2(dirs[i][1], dirs[i][0])),
                                       device=DEVICE)
            td = torch.tensor(np.append(dirs[i][:2], 0.0), dtype=torch.float,
                              device=DEVICE).unsqueeze(0).unsqueeze(0)
            dyn_state = get_dyn_obs_state(pos, vels[i], all_pos, all_vel, td, device=DEVICE)

            vel = agent.plan(state, lidar, dyn_state, td)
            if vel.shape[0] < 2:
                continue
            vel = safety_filter(pos, vel, static, dyn_pos, dyn_r)
            positions[i] = pos + vel * DT
            vels[i] = vel
            trajs[i].append(positions[i].copy())

        for i in range(N_ROBOTS):
            robot_dots[i].set_data([positions[i][0]], [positions[i][1]])
            tr = np.array(trajs[i])
            traj_lines[i].set_data(tr[:, 0], tr[:, 1])

        # clearance and collision bookkeeping (distance to obstacle surface)
        for i in range(N_ROBOTS):
            cand = [np.hypot(positions[i][0] - o[0], positions[i][1] - o[1]) - o[2] for o in static]
            cand += [np.hypot(positions[i][0] - p[0], positions[i][1] - p[1]) - r
                     for p, r in zip(dyn_pos, dyn_r)]
            d = min(cand) if cand else np.inf
            min_clear[i] = min(min_clear[i], d)
            if d < 0.25:
                collisions[i] = 1

        header.set_text("FT 600 - Multi-Robot Navigation (6 robots) + %s - step %d - Time: %.2fs - reached %d/%d"
                        % (name, step, t, sum(reached), N_ROBOTS))
        if not os.environ.get("NO_FRAMES"):
            fig.savefig(os.path.join(outdir, "f_%04d.png" % step), dpi=100)
        if step % 25 == 0:
            print(step, sum(reached), flush=True)

    plt.close(fig)
    at = [a for a in arrived_t if a is not None]
    mc = [round(float(x), 3) for x in min_clear]
    return {"scenario": scenario, "robots": N_ROBOTS,
            "static": n_static, "dynamic": n_dyn,
            "reached": int(sum(reached)),
            "success_rate": round(100.0 * sum(reached) / N_ROBOTS, 1),
            "near_miss": int(sum(1 for x in min_clear if 0.0 <= x < 0.25)),
            "penetration": int(sum(1 for x in min_clear if x < 0.0)),
            "mean_arrival": round(float(np.mean(at)), 2) if at else None,
            "arrivals": [round(float(a), 2) if a is not None else None for a in arrived_t],
            "mean_min_clearance": round(float(np.mean(min_clear)), 3),
            "worst_min_clearance": round(float(np.min(min_clear)), 3),
            "per_robot_clearance": mc,
            "steps": STEPS, "sim_time": round(STEPS * DT, 1)}


SCENES = [
    ("Static (15)", "Static (15)", 0, 15, 202),
    ("Dynamic (15)", "Dynamic (15)", 15, 0, 101),
    ("Mixed (15)", "Mixed (15)", 8, 7, 303),
]


def main(argv=None):
    """Run the scenes; `navrl-scenes` and `python -m run_scenes` both land here."""
    argv = sys.argv[1:] if argv is None else argv
    which = argv[0] if argv else "all"
    results = []
    for key, label, nd, ns, seed in SCENES:
        if which != "all" and which != key:
            continue
        outdir = os.path.join(OUTROOT, key.split(" ")[0])
        print("=== running", key, flush=True)
        results.append(run(label, nd, ns, outdir, seed))
        print(results[-1], flush=True)

    results_dir = os.path.join(os.getcwd(), "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print("wrote", results_path, flush=True)


if __name__ == "__main__":
    main()

