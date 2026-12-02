"""Live demo: watch the robots fly, instead of reading a table.

Same policy and the same scenario code as ``run_scenes.py``; the only difference is
the output device — an interactive matplotlib window drawn step by step rather than
PNG frames written to disk.

    navrl-live                # mixed field, the default
    navrl-live static
    navrl-live dynamic

One process, 6 robots, 560 steps of 0.1 s. Close the window to stop.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import navrl_pretrained  # noqa: F401  puts the vendored inference modules on sys.path
from agent import Agent
from utils import get_dyn_obs_state, get_ray_cast, get_robot_state

import metrics as mt
import scenarios as sc

SCENES = {
    "static": (15, 0, 202),
    "dynamic": (0, 15, 101),
    "mixed": (7, 8, 303),
}

COLORS = plt.cm.tab10(np.arange(10))
DYN_COLORS = ["#f2c14e", "#f4a07a", "#c9a7e0", "#8fd3c7", "#eda3c0",
              "#b9d48b", "#9bb7e0", "#f0b7a4", "#a9d6e5", "#d9c27a"]

LIDAR_RANGE = 4.0
HRES = 10.0
VFOV = [-10.0, 0.0, 10.0, 20.0]


def _direction_tensor(direction):
    import torch
    vec = np.append(np.asarray(direction)[:2], 0.0)
    return torch.tensor(vec, dtype=torch.float, device="cpu").unsqueeze(0).unsqueeze(0)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    which = argv[0] if argv else "mixed"
    if which not in SCENES:
        raise SystemExit("scene must be one of: " + ", ".join(SCENES))
    n_static, n_dyn, seed = SCENES[which]

    rng = np.random.default_rng(seed)
    starts, goals, vels, dirs = sc.make_robots(rng)
    static = sc.make_static(n_static, starts, goals, rng) if n_static else []
    dyn_pos, dyn_vel = sc.make_dynamic(n_dyn, rng) if n_dyn else ([], [])
    dyn_r = sc.radii(n_dyn, rng) if n_dyn else []

    positions = [p.copy() for p in starts]
    status = [None] * sc.N_ROBOTS
    agent = Agent(device="cpu")

    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 7.2))
    fig.canvas.manager.set_window_title("NavRL — %s obstacles" % which)
    ax.set_xlim(-18, 18)
    ax.set_ylim(-18, 18)
    ax.set_aspect("equal")
    ax.grid(True, color="#e8e8e8", linewidth=0.6)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")

    for (ox, oy, orr) in static:
        ax.add_patch(Circle((ox, oy), orr, color="#b0b0b0", alpha=0.85, zorder=2))

    moving = []
    for i in range(n_dyn):
        disc = Circle(tuple(dyn_pos[i]), dyn_r[i], color=DYN_COLORS[i % len(DYN_COLORS)],
                      alpha=0.92, zorder=2)
        ax.add_patch(disc)
        moving.append(disc)

    for i in range(sc.N_ROBOTS):
        ax.plot(goals[i][0], goals[i][1], marker="*", markersize=14, color=COLORS[i],
                markeredgecolor="#555555", linestyle="None", zorder=3)

    dots = [ax.plot([], [], "o", markersize=10, color=COLORS[i],
                    markeredgecolor="#222222", zorder=7)[0] for i in range(sc.N_ROBOTS)]
    trails = [ax.plot([], [], "-", linewidth=1.6, color=COLORS[i], alpha=0.9, zorder=4)[0]
              for i in range(sc.N_ROBOTS)]
    trajs = [[p.copy()] for p in positions]
    title = ax.set_title("", fontsize=11, fontweight="bold")
    fig.canvas.draw()
    fig.canvas.flush_events()

    for step in range(sc.STEPS):
        t = step * sc.DT
        if n_dyn:
            sc.step_dynamic(dyn_pos, dyn_vel, rng, step)
            for i, disc in enumerate(moving):
                disc.set_center(tuple(dyn_pos[i]))

        for i in range(sc.N_ROBOTS):
            if status[i] is not None:
                continue
            pos = positions[i]
            if np.linalg.norm(goals[i] - pos) < sc.GOAL_RADIUS:
                status[i] = "success"
                continue

            state = get_robot_state(pos, goals[i], vels[i], dirs[i], device="cpu")
            lidar, _, _ = get_ray_cast(
                pos, static, max_range=LIDAR_RANGE, hres_deg=HRES, vfov_angles_deg=VFOV,
                start_angle_deg=np.degrees(np.arctan2(dirs[i][1], dirs[i][0])),
                device="cpu")
            target = _direction_tensor(dirs[i])
            near_pos = [positions[j] for j in range(sc.N_ROBOTS)] + list(dyn_pos)
            near_vel = [vels[j] for j in range(sc.N_ROBOTS)] + list(dyn_vel)
            dyn_state = get_dyn_obs_state(pos, vels[i], near_pos, near_vel, target,
                                          device="cpu")

            vel = agent.plan(state, lidar, dyn_state, target)
            if vel.shape[0] < 2:
                continue
            vel = sc.safety_filter(pos, vel, static, dyn_pos, dyn_r)
            positions[i] = pos + vel * sc.DT
            vels[i] = vel
            trajs[i].append(positions[i].copy())

        # body contact ends a robot's run, exactly as in run_scenes.py
        for i in range(sc.N_ROBOTS):
            if status[i] is not None:
                continue
            if sc.clearance_to_obstacles(positions[i], static, dyn_pos, dyn_r) < mt.ROBOT_RADIUS:
                status[i] = "collision"
                dots[i].set_marker("X")
                dots[i].set_markersize(14)

        for i in range(sc.N_ROBOTS):
            dots[i].set_data([positions[i][0]], [positions[i][1]])
            path = np.array(trajs[i])
            trails[i].set_data(path[:, 0], path[:, 1])
        title.set_text("%s obstacles    t = %.1f s    success %d    collision %d    timeout %d"
                       % (which, t, status.count("success"), status.count("collision"),
                          status.count("timeout")))
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.02)

        if not plt.fignum_exists(fig.number):
            break
        if all(s is not None for s in status):
            break

    title.set_text("%s obstacles    finished — success %d, collision %d, timeout %d"
                   % (which, status.count("success"), status.count("collision"),
                      status.count("timeout")))
    fig.canvas.draw_idle()
    plt.pause(0.1)
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
