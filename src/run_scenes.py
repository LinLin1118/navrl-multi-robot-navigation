"""Run the three navigation scenes and write results/.

Every robot run ends in exactly one of three ways, and the three ways are
mutually exclusive: it reaches the goal ('success'), it touches an obstacle with
its 0.25 m body ('collision'), or the step budget runs out ('timeout'). A robot
that has finished is frozen for the rest of that episode, which is what the
upstream training environment does too.

Alongside the outcome, the reward equation from ``reward.py`` is evaluated once
per step per robot on the state the policy actually saw, so the contribution of
each term can be reported instead of only asserted.

    python src/run_scenes.py                 # 3 scenes x 10 episodes, with frames
    NO_FRAMES=1 python src/run_scenes.py     # no frames, ~1 min
    python src/run_scenes.py dynamic         # one scene

Output: results/results.json (aggregates), results/episodes.csv (per robot run).
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib import cm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "navrl_pretrained"))
import torch  # noqa: E402
from utils import get_robot_state, get_ray_cast, get_dyn_obs_state  # noqa: E402
from agent import Agent  # noqa: E402

import scenarios as sc  # noqa: E402
import metrics as mt  # noqa: E402
import reward as rw  # noqa: E402

DEVICE = torch.device("cpu")

MAP = 18.0
DT = sc.DT
STEPS = sc.STEPS
GOAL_R = sc.GOAL_RADIUS
N_ROBOTS = sc.N_ROBOTS
ROBOT_R = mt.ROBOT_RADIUS
LIDAR_RANGE = 4.0
HRES = 10.0
VFOV = [-10.0, 0.0, 10.0, 20.0]

EPISODES = 10          # per scene
SUBFRAMES = 3          # drawn frames per policy step; 3 x 10 Hz = 30 fps in the video
SEEDS = {              # first episode seed of each scene; episode k uses seed + k
    "Static (15)": 202,
    "Dynamic (15)": 101,
    "Mixed (15)": 303,
}

COLORS = [cm.tab10(i) for i in range(10)]
DYN_PALETTE = ["#f2c14e", "#f4a07a", "#c9a7e0", "#8fd3c7", "#eda3c0",
               "#b9d48b", "#9bb7e0", "#f0b7a4", "#a9d6e5", "#d9c27a"]

OUTROOT = os.path.join(os.getcwd(), "runs", "frames")
RESULTS_DIR = os.path.join(os.getcwd(), "results")


def _nearest_dyn_distances(pos, dyn_pos, dyn_r, k=5, max_range=LIDAR_RANGE):
    """Centre-to-surface distances of the k nearest moving obstacles in range."""
    d = [float(np.hypot(pos[0] - p[0], pos[1] - p[1]) - r)
         for p, r in zip(dyn_pos, dyn_r)]
    d = [x for x in d if x < max_range]
    d.sort()
    return d[:k]


def run_episode(scene, n_dyn, n_static, seed, outdir=None, record_frames=False):
    """One episode: six robots flying the same field, until all have finished."""
    rng = np.random.default_rng(seed)
    if outdir and record_frames:
        os.makedirs(outdir, exist_ok=True)
        for f in os.listdir(outdir):
            os.remove(os.path.join(outdir, f))

    starts, goals, vels, dirs = sc.make_robots(rng)
    positions = [p.copy() for p in starts]
    static = sc.make_static(n_static, starts, goals, rng) if n_static else []
    dyn_pos, dyn_vel = sc.make_dynamic(n_dyn, rng) if n_dyn else ([], [])
    dyn_r = sc.radii(n_dyn, rng) if n_dyn else []

    agent = Agent(device=DEVICE)
    status = [None] * N_ROBOTS
    arrival = [None] * N_ROBOTS
    min_clear = [np.inf] * N_ROBOTS
    min_peer = [np.inf] * N_ROBOTS
    path_len = [0.0] * N_ROBOTS
    terms = {k: [0.0] * N_ROBOTS for k in
             ("goal_progress", "alive_bonus", "static_safety", "dynamic_safety",
              "smoothness", "height")}
    frames = []

    fig = ax = None
    artists = None
    if record_frames and outdir:
        plt.rcParams.update({"font.size": 8})
        fig, ax = plt.subplots(figsize=(9, 7.2), dpi=100)
        ax.set_xlim(-MAP, MAP)
        ax.set_ylim(-MAP, MAP)
        ax.set_aspect("equal")
        ax.grid(True, color="#e8e8e8", linewidth=0.6)
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        for (ox, oy, orr) in static:
            ax.add_patch(Circle((ox, oy), orr, color="#b0b0b0", alpha=0.85, zorder=2))
        handles = [Line2D([0], [0], marker="o", linestyle="None", color=COLORS[i],
                          label="Robot %d" % (i + 1), markersize=6) for i in range(N_ROBOTS)]
        if n_dyn:
            handles.append(Line2D([0], [0], marker="o", linestyle="None",
                                  color="#f2c14e", label="Dynamic obstacle", markersize=6))
        if n_static:
            handles.append(Line2D([0], [0], marker="o", linestyle="None",
                                  color="#b0b0b0", label="Static obstacle",
                                  markersize=6, markeredgecolor="#8c8c8c"))
        ax.legend(handles=handles, loc="upper left", fontsize=7.5,
                  framealpha=0.95, borderpad=0.5, labelspacing=0.35)
        for i in range(N_ROBOTS):
            ax.plot(goals[i][0], goals[i][1], marker="*", markersize=12,
                    color=COLORS[i], markeredgecolor="#666666", linestyle="None", zorder=3)
        dyn_patches = []
        for i in range(n_dyn):
            disc = Circle((dyn_pos[i][0], dyn_pos[i][1]), dyn_r[i],
                          color=DYN_PALETTE[i % len(DYN_PALETTE)], alpha=0.92, zorder=2)
            ax.add_patch(disc)
            dyn_patches.append(disc)
        dots = [ax.plot([], [], "o", markersize=9.5, color=COLORS[i],
                        markeredgecolor="#222222", markeredgewidth=0.8, zorder=7)[0]
                for i in range(N_ROBOTS)]
        lines = [ax.plot([], [], "-", linewidth=1.6, color=COLORS[i], alpha=0.9, zorder=4)[0]
                 for i in range(N_ROBOTS)]
        header = fig.text(0.09, 0.955, "", fontsize=9, fontweight="bold")
        artists = dict(dots=dots, lines=lines, header=header, dyn=dyn_patches)
        frames = [[p.copy()] for p in positions]
    else:
        trajs = [[p.copy()] for p in positions]

    frame_idx = 0
    for step in range(STEPS):
        t = step * DT
        prev_positions = [p.copy() for p in positions]
        prev_dyn = [np.array(d, dtype=float) for d in dyn_pos]
        if n_dyn:
            sc.step_dynamic(dyn_pos, dyn_vel, rng, step)
            if artists:
                for i, disc in enumerate(artists["dyn"]):
                    disc.set_center((dyn_pos[i][0], dyn_pos[i][1]))

        for i in range(N_ROBOTS):
            if status[i] is not None:
                continue
            pos = positions[i]
            if np.linalg.norm(goals[i] - pos) < GOAL_R:
                status[i], arrival[i] = "success", t
                continue

            state = get_robot_state(pos, goals[i], vels[i], dirs[i], device=DEVICE)
            lidar, _, _ = get_ray_cast(
                pos, static, max_range=LIDAR_RANGE, hres_deg=HRES, vfov_angles_deg=VFOV,
                start_angle_deg=np.degrees(np.arctan2(dirs[i][1], dirs[i][0])),
                device=DEVICE)
            target = torch.tensor(np.append(dirs[i][:2], 0.0), dtype=torch.float,
                                  device=DEVICE).unsqueeze(0).unsqueeze(0)
            all_pos = [positions[j] for j in range(N_ROBOTS)] + list(dyn_pos)
            all_vel = [vels[j] for j in range(N_ROBOTS)] + list(dyn_vel)
            dyn_state = get_dyn_obs_state(pos, vels[i], all_pos, all_vel, target,
                                          device=DEVICE)

            vel = agent.plan(state, lidar, dyn_state, target)
            if vel.shape[0] < 2:
                continue
            vel = sc.safety_filter(pos, vel, static, dyn_pos, dyn_r)

            # --- reward terms, on the state the policy just saw ---
            scan = lidar.detach().cpu().numpy().ravel()
            gap = np.clip(LIDAR_RANGE - scan, rw.EPS, LIDAR_RANGE)
            terms["goal_progress"][i] += float(
                rw.goal_progress_term(vel, goals[i] - pos))
            terms["alive_bonus"][i] += rw.STEP_BONUS
            terms["static_safety"][i] += float(np.log(gap).mean())
            near = _nearest_dyn_distances(pos, dyn_pos, dyn_r)
            terms["dynamic_safety"][i] += rw.dynamic_safety_term(near, LIDAR_RANGE)
            # contributions are signed exactly as they enter the reward sum
            terms["smoothness"][i] -= rw.SMOOTH_WEIGHT * float(
                np.linalg.norm(vel - vels[i]))
            terms["height"][i] -= 0.0

            step_vec = vel * DT
            positions[i] = pos + step_vec
            path_len[i] += float(np.linalg.norm(step_vec))
            vels[i] = vel
            (frames if artists else trajs)[i].append(positions[i].copy())

        # pairwise distances, taken before this step's outcomes are decided, and only
        # while a robot is still running: once it has finished, another robot passing
        # close by afterwards is not its own contact
        for i in range(N_ROBOTS):
            for j in range(i + 1, N_ROBOTS):
                d = float(np.linalg.norm(positions[i] - positions[j]))
                if status[i] is None:
                    min_peer[i] = min(min_peer[i], d)
                if status[j] is None:
                    min_peer[j] = min(min_peer[j], d)

        # --- outcomes: body contact with a static or a moving obstacle ---
        for i in range(N_ROBOTS):
            if status[i] is not None:
                continue
            clear = sc.clearance_to_obstacles(positions[i], static, dyn_pos, dyn_r)
            min_clear[i] = min(min_clear[i], clear)
            if clear < ROBOT_R:
                status[i] = "collision"
                continue
            for j in range(N_ROBOTS):
                if j != i and status[j] is None and np.linalg.norm(
                        positions[i] - positions[j]) < 2 * ROBOT_R:
                    status[i] = status[j] = "collision"

        if artists:
            # One policy step is 0.1 s. Drawing only those 10 frames per second looks
            # like a slideshow, so each step is drawn SUBFRAMES times with the robot
            # and obstacle positions interpolated in between. The simulation itself is
            # untouched: this is a display aid, and every drawn state lies on the
            # straight segment between two real states.
            for k in range(1, SUBFRAMES + 1):
                alpha = k / SUBFRAMES
                for i in range(N_ROBOTS):
                    x = prev_positions[i] + alpha * (positions[i] - prev_positions[i])
                    artists["dots"][i].set_data([x[0]], [x[1]])
                if n_dyn:
                    for i, disc in enumerate(artists["dyn"]):
                        x = prev_dyn[i] + alpha * (dyn_pos[i] - prev_dyn[i])
                        disc.set_center((x[0], x[1]))
                for i in range(N_ROBOTS):
                    tr = np.array(frames[i])
                    artists["lines"][i].set_data(tr[:, 0], tr[:, 1])
                artists["header"].set_text(
                    "%s - step %d - %.1f s - success %d - collision %d - timeout %d"
                    % (scene, step, t, status.count("success"),
                       status.count("collision"), status.count("timeout")))
                if not os.environ.get("NO_FRAMES"):
                    fig.savefig(os.path.join(outdir, "f_%04d.png" % frame_idx), dpi=100)
                frame_idx += 1

        if all(status[i] is not None for i in range(N_ROBOTS)):
            break

    if fig is not None:
        plt.close(fig)

    for i in range(N_ROBOTS):
        if status[i] is None:
            status[i] = "timeout"
    for i in range(N_ROBOTS):
        if not np.isfinite(min_clear[i]):
            min_clear[i] = sc.clearance_to_obstacles(positions[i], static, dyn_pos, dyn_r)

    total = [sum(terms[k][i] for k in terms) for i in range(N_ROBOTS)]
    rows = [dict(seed=seed, robot=i + 1, status=status[i],
                 arrival=arrival[i], path_length=round(path_len[i], 3),
                 min_clearance=round(float(min_clear[i]), 3),
                 min_peer_distance=(round(float(min_peer[i]), 3)
                                    if np.isfinite(min_peer[i]) else None),
                 reward_total=round(total[i], 2),
                 **{k: round(terms[k][i], 2) for k in terms})
            for i in range(N_ROBOTS)]
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    which = argv[0] if argv else "all"
    episodes = int(os.environ.get("EPISODES", EPISODES))
    first = int(os.environ.get("EPISODE_START", 0))

    scenes = [
        ("Static (15)", 0, 15),
        ("Dynamic (15)", 15, 0),
        ("Mixed (15)", 8, 7),
    ]

    all_rows = []
    scene_summaries = []
    for name, n_dyn, n_static in scenes:
        if which != "all" and which.lower() not in name.lower():
            continue
        rows = []
        for ep in range(first, first + episodes):
            seed = SEEDS[name] + ep
            outdir = os.path.join(OUTROOT, name.split(" ")[0])
            print("=== %s  episode %d/%d  seed %d" % (name, ep + 1, episodes, seed),
                  flush=True)
            rows += run_episode(name, n_dyn, n_static, seed, outdir=outdir,
                                record_frames=(ep == first))
        all_rows += [dict(scenario=name, episode=k // N_ROBOTS, **r)
                     for k, r in enumerate(rows)]
        summ = mt.summarise([r["status"] for r in rows],
                            [r["arrival"] for r in rows],
                            [r["min_clearance"] for r in rows])
        reward_totals = [r["reward_total"] for r in rows]
        summ["mean_reward_per_robot"] = round(float(np.mean(reward_totals)), 1)
        summ["reward_terms"] = {
            k: round(float(np.mean([r[k] for r in rows])), 1)
            for k in ("goal_progress", "alive_bonus", "static_safety",
                      "dynamic_safety", "smoothness", "height")
        }
        summ["mean_path_length"] = round(float(np.mean([r["path_length"] for r in rows])), 2)
        summ.update(scenario=name, robots=N_ROBOTS, static=n_static, dynamic=n_dyn,
                    episodes=episodes, steps=STEPS, sim_time=round(STEPS * DT, 1))
        scene_summaries.append(summ)
        print(json.dumps({k: v for k, v in summ.items()
                          if k not in ("reward_terms",)}, indent=None), flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(scene_summaries, fh, indent=2)
        fh.write("\n")

    if all_rows:
        keys = ["scenario", "episode", "seed", "robot", "status", "arrival",
                "path_length", "min_clearance", "min_peer_distance", "reward_total",
                "goal_progress", "alive_bonus", "static_safety", "dynamic_safety",
                "smoothness", "height"]
        with open(os.path.join(RESULTS_DIR, "episodes.csv"), "w", newline="",
                  encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for r in all_rows:
                writer.writerow({k: r.get(k) for k in keys})

    print("wrote", os.path.join(RESULTS_DIR, "results.json"), flush=True)


if __name__ == "__main__":
    main()

