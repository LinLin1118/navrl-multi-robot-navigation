# Multi-robot navigation with a pretrained NavRL policy

Course assignment for Machine Learning 6. Six quadrotors navigate a 36 x 36 m field
with fifteen obstacles in three configurations, using a policy that was **not**
trained here: the released NavRL checkpoint is used for inference only, on CPU.

## What this repository changes

The policy, the network and the inference helpers come from NavRL and are copied
unchanged. Everything else — the scenarios, the safety filter, the metrics, the
runner, the tests — is written here, and `MODIFICATIONS.md` says exactly where:
which file, which line, and what it replaces in the upstream demo, including the
definitions of the static obstacles (`src/scenarios.py:62`) and the dynamic ones
(`src/scenarios.py:79` and `:131`). Read that file first if you are reviewing this
repository rather than running it.

## Demos

Three scenarios, the same policy, 6 robots and 15 obstacles each. Each clip is
episode 1 of its scene: the simulation runs until every robot has finished (goal,
body contact, or step limit), which takes 11–18 s of simulated time here, and the
frames are played back at 6 fps.

<p align="center">
  <a href="media/nav_Static.mp4"><img src="media/nav_Static.gif" width="100%" alt="Static obstacles" /></a>
</p>
<p align="center"><b>Static (15)</b> — click the clip for the full-quality MP4</p>

<p align="center">
  <a href="media/nav_Dynamic.mp4"><img src="media/nav_Dynamic.gif" width="100%" alt="Dynamic obstacles" /></a>
</p>
<p align="center"><b>Dynamic (15)</b> — click the clip for the full-quality MP4</p>

<p align="center">
  <a href="media/nav_Mixed.mp4"><img src="media/nav_Mixed.gif" width="100%" alt="Mixed obstacles" /></a>
</p>
<p align="center"><b>Mixed (7 static + 8 moving)</b> — click the clip for the full-quality MP4</p>

| Scenario | Static | Dynamic | Recording |
|---|---|---|---|
| Static (15) | 15 | 0 | [nav_Static.mp4](media/nav_Static.mp4) |
| Dynamic (15) | 0 | 15 | [nav_Dynamic.mp4](media/nav_Dynamic.mp4) |
| Mixed (7+8) | 7 | 8 | [nav_Mixed.mp4](media/nav_Mixed.mp4) |

GitHub renders a GIF inline but cannot play an MP4 inside a README, so the clips are
embedded as GIFs at full width — wide enough to read the step counter and the outcome
counters in each title — and each one links to the MP4 for frame-accurate playback.

## The same scene with faster moving obstacles

The moving obstacles default to 0.5–1.5 m/s. The three clips below are the *same*
dynamic scene (same seeds, same starts, same goals, same policy) with that range
multiplied by 1.5, 2 and 3, recorded with `DYN_SPEED_SCALE`, so the only variable is
how fast the obstacles travel:

| Clip | Obstacle speed | Success | Collision | Mean arrival (s) |
|---|---|---|---|---|
| [x1.5](media/nav_Dynamic_x1.5.mp4) | 0.75–2.25 m/s | 83.3 % | 16.7 % | 9.42 |
| [x2](media/nav_Dynamic_x2.mp4) | 1.0–3.0 m/s | 66.7 % | 33.3 % | 9.48 |
| [x3](media/nav_Dynamic_x3.mp4) | 1.5–4.5 m/s | 50.0 % | 50.0 % | 8.57 |

<p align="center">
  <a href="media/nav_Dynamic_x1.5.mp4"><img src="media/nav_Dynamic_x1.5.gif" width="100%" alt="Dynamic obstacles at 1.5x speed" /></a>
</p>
<p align="center"><b>x1.5</b> — 0.75–2.25 m/s</p>

<p align="center">
  <a href="media/nav_Dynamic_x2.mp4"><img src="media/nav_Dynamic_x2.gif" width="100%" alt="Dynamic obstacles at 2x speed" /></a>
</p>
<p align="center"><b>x2</b> — 1.0–3.0 m/s</p>

<p align="center">
  <a href="media/nav_Dynamic_x3.mp4"><img src="media/nav_Dynamic_x3.gif" width="100%" alt="Dynamic obstacles at 3x speed" /></a>
</p>
<p align="center"><b>x3</b> — 1.5–4.5 m/s</p>

Each row is one episode of six robots, so a single collision moves the rate by
16.7 points; the point of the three clips is the direction, not the third digit. The
policy is unchanged throughout, and it degrades in a straight line with obstacle
speed: at 3x the robots are still faster than the obstacles, but the safety layer
looks one step ahead and that step is now worth three times as much ground.

The coloured dots are the six robots, the pale dots are obstacles (moving in the
dynamic and mixed scenes), the stars are the goals and the lines are the paths
already taken. A robot that touches an obstacle stops and is marked, exactly as in
the statistics below. The plot is a top-down view rendered with matplotlib, so it
needs no GPU and no Isaac Sim; every position in it is the simulated state at that
step.

## Results

Ten episodes per scene, six robots each, so every rate below is over 60 robot runs.
Each run ends in exactly one of three ways — goal reached, body contact, or the step
budget — and the three are mutually exclusive.

| Scenario | Static | Dynamic | Runs | Success | Collision | Timeout | Mean arrival (s) | Mean clearance (m) |
|---|---|---|---|---|---|---|---|---|
| Static (15) | 15 | 0 | 60 | **100.0 %** | 0.0 % | 0.0 % | 10.64 | 0.87 |
| Dynamic (15) | 0 | 15 | 60 | **90.0 %** | 10.0 % | 0.0 % | 12.04 | 1.14 |
| Mixed (15) | 7 | 8 | 60 | **96.7 %** | 3.3 % | 0.0 % | 11.49 | 0.98 |

<p align="center">
  <img src="results/fig_nav_scenarios.png" width="92%" alt="Scenario results" />
</p>

A run counts as a collision as soon as the **body** touches an obstacle: the robot
has a 0.25 m radius, so the threshold is a centre-to-surface clearance of 0.25 m, not
"the centre is inside the circle". The strict reading is deliberate — the loose one
hides contacts the body actually makes. Success means arriving within 0.6 m of the
goal. Timeouts never occur because the 56 s budget is far longer than the 15–20 s a
run takes. Per-run rows, including the reward terms, are in
`results/episodes.csv`; the aggregates are in `results/results.json`.

## Reward, measured rather than quoted

`src/reward.py` holds the equation; the runner evaluates it once per step on exactly
the state the policy saw and sums the terms per robot. Mean per-episode contribution
per robot:

| Term | Static | Dynamic | Mixed |
|---|---|---|---|
| Goal progress `v · ĝ` | 193.0 | 165.6 | 192.8 |
| Alive bonus `+1` | 106.4 | 110.4 | 114.3 |
| Static safety `mean log d_lidar` | 138.3 | 153.0 | 154.4 |
| Dynamic safety `mean log d_dyn` (0 when no moving obstacle) | 0.0 | 67.1 | 51.6 |
| Smoothness `−0.1 ‖Δv‖` | −1.2 | −2.3 | −1.7 |
| Height penalty (inactive in 2-D) | 0.0 | 0.0 | 0.0 |
| **Total per robot** | **436.5** | **493.9** | **511.3** |

Two things this table says out loud: the safety terms are the largest single block
after goal progress, and an episode that ends in a collision still collects most of
its positive shaping reward, because the terminal collision penalty is commented out
upstream. That is why a crashed run looks expensive in return even though it failed.

## Installation

Nothing here needs a GPU, CUDA or Isaac Sim. It was developed and measured on a
CPU-only Ubuntu 22.04 virtual machine.

```bash
# Python 3.10 (3.9-3.11 work); a fresh environment avoids torch version clashes
conda create -n navrl python=3.10 -y
conda activate navrl

pip install -r requirements.txt
```

That one command is enough. `requirements.txt` pins the exact stack, including the
CPU wheel of PyTorch, so pip does not drag in a 2 GB CUDA build:

```
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.3.1
numpy==1.26.4
matplotlib==3.10.9
tensordict==0.4.0
torchrl==0.4.0
einops==0.8.2
```

If the machine already has Python 3.12, `torchrl==0.4.0` has no wheel for it and pip
will refuse before downloading anything. One command fixes it — no system change, no
sudo, nothing installed outside the environment:

```bash
conda create -n navrl python=3.11 -y && conda activate navrl
# or, without conda:
# uv venv --python 3.11 .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu .
```

The versions are pinned rather than ranged on purpose: `torchrl` 0.5 and later
rename `CompositeSpec`, which `agent.py` uses, so an unpinned install breaks on the
next `torchrl` release — and `torchrl==0.4.0` itself requires `torch>=2.3`.

The vendored inference code and the 707 KB checkpoint in `src/navrl_pretrained/` are
part of this repository, so no other download is needed. `ATTRIBUTION.md` records
where they come from.

Verified 2026-12-02 in a fresh virtualenv on the CPU-only Ubuntu 22.04 machine, by
following the two commands above and nothing else: Python 3.10, torch 2.3.1+cpu,
numpy 1.26.4, matplotlib 3.10.9, tensordict 0.4.0, torchrl 0.4.0, einops 0.8.2. The
three scenes then reproduce `results/results.json` exactly. Without frames a full
run takes about 10 s; with frame rendering it takes 5-6 minutes.

The repository is also an installable package, which puts a `navrl-scenes` command
on the PATH:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    git+https://github.com/LinLin1118/navrl-multi-robot-navigation.git

mkdir ~/navrl-run && cd ~/navrl-run
navrl-scenes                 # writes results/results.json and runs/frames/ here
```

Two requirements worth stating plainly: **Python 3.10 or 3.11** — `torchrl==0.4.0`
has no wheel for 3.12, and `pyproject.toml` refuses to install there rather than
failing later — and, for `navrl-live` only, a display. The batch command
`navrl-scenes` runs headless on a server.

`navrl-scenes` writes its output into the current working directory rather than into
the installed package, so run it somewhere writable. `navrl-scenes static` runs one
scene.

## Repository layout

```
src/
  scenarios.py         scenario sampling, safety filter, clearance  (NumPy only)
  metrics.py           outcome classification, rates, clearance  (NumPy only)
  reward.py            the training reward equation, transcribed and testable
  run_scenes.py        runs the scenes with the policy, writes results/
  demo_live.py         the same run, drawn in a window instead of written to PNGs
  make_figures.py      redraws results/fig_nav_scenarios.png from results.json
  navrl_pretrained/    vendored inference code + checkpoint (see ATTRIBUTION.md)
tests/                 unittest suite, 54 tests
results/               results.json, episodes.csv, figure
docs/                  report and one frame per scene
media/                 three mp4 recordings and their GIF previews
MODIFICATIONS.md       what was changed relative to upstream NavRL, with line numbers
```

The split matters: `scenarios.py` and `metrics.py` have no torch dependency, so the
geometry and the metric definitions are testable on any machine. Only
`run_scenes.py` and `demo_live.py` need the deep learning stack.

## Running the scenes

```bash
python src/run_scenes.py                          # 3 scenes x 10 episodes, with frames
NO_FRAMES=1 python src/run_scenes.py              # same numbers, ~2.5 minutes
EPISODES=30 NO_FRAMES=1 python src/run_scenes.py  # more episodes per scene
python src/run_scenes.py dynamic                  # one scene only
```

`results/results.json` and `results/episodes.csv` are written to the working
directory; redraw the summary figure with `navrl-figure` (or `python
src/make_figures.py`) from wherever those two files are.

To watch it instead of reading a table, `demo_live.py` runs the same episode in an
interactive window — six robots, trails, obstacles moving, outcome counters in the
title. It needs a display; there is nothing to render on a headless machine.

```bash
navrl-live                 # mixed field (default)
navrl-live static
navrl-live dynamic
```

If you rendered frames, encode them:

```bash
ffmpeg -y -framerate 10 -i runs/Static/f_%04d.png -c:v libx264 -pix_fmt yuv420p \
       -r 24 -crf 20 media/nav_Static.mp4
```

## Running the tests

```bash
python -m unittest discover -s tests -t .
```

54 tests, no third-party runner needed. They cover the sampling rules (start and
goal separation, obstacle placement, arena bounds), the safety filter (a step into
an obstacle is changed, a step outside the arena is stopped), the metric definitions,
the reward equation below, and a consistency check on the shipped
`results/results.json` so the report cannot drift away from the data.

## Reward function

The policy is not trained in this repository, so the reward is never evaluated at
run time. It is documented here because the behaviour of the checkpoint is a direct
consequence of how it was shaped, and because the equation should be readable as
code rather than only as prose: `src/reward.py` implements it and
`tests/test_reward.py` checks every term.

Transcribed from the upstream training environment,
`isaac-training/training/scripts/env.py` lines 546-577 at commit `3725bcc`:

$$
r_t \;=\; \underbrace{v_t \cdot \hat{g}_t}_{\text{goal progress}}
\;+\; \underbrace{1}_{\text{step bonus}}
\;+\; \underbrace{\frac{1}{WH}\sum_{w,h}
      \log \operatorname{clamp}\!\left(r_{\max} - \lambda_{t,w,h},\ \epsilon,\ r_{\max}\right)}_{\text{static safety}}
\;+\; \underbrace{\frac{1}{K}\sum_{k=1}^{K}
      \log \operatorname{clamp}\!\left(\delta_{t,k},\ \epsilon,\ r_{\max}\right)}_{\text{dynamic safety (only if } K>0\text{)}}
\;-\; \underbrace{0.1\,\lVert v_t - v_{t-1}\rVert}_{\text{smoothness}}
\;-\; \underbrace{8\left[(z_t - z_{hi})_+^2 + (z_{lo} - z_t)_+^2\right]}_{\text{height penalty}}
$$

| Term | Symbol | Weight | Why it has this shape |
|---|---|---|---|
| Goal progress | $v_t \cdot \hat{g}_t$ | +1 | The only term that rewards getting closer; a hovering robot earns nothing from it. |
| Step bonus | $1$ | +1 | Keeps the return positive while alive; it is a constant, so it cannot be farmed by loitering. |
| Static safety | $\frac{1}{WH}\sum \log(r_{\max}-\lambda)$ | +1 | Logarithmic, so the reward saturates at the 4 m sensor range and one close beam dominates. |
| Dynamic safety | $\frac{1}{K}\sum \log \delta_{t,k}$ | +1 | Same shape for the $K=5$ nearest moving obstacles; omitted when a scene has none. |
| Smoothness | $\lVert v_t - v_{t-1}\rVert$ | −0.1 | Penalises acceleration, not speed, so fast but steady flight stays cheap. |
| Height | $(z-z_{hi})_+^2 + (z_{lo}-z)_+^2$ | −8 | Zero inside a tight band (±0.2 m around the flight altitude); eight times heavier than smoothness, so a climb costs more than a wiggle. |
| Terminal step | — | 0 | Nothing is added on the last step: the upstream collision penalty is commented out, so a bad episode cannot be bought back. Reaching the goal does not terminate the episode by itself — only a collision, leaving the altitude band, or the step limit does. |

Here $v_t$ is the world-frame velocity command, $\hat{g}_t$ the unit vector to the
goal, $\lambda_{t,w,h}$ the $36 \times 4$ LiDAR **gap** image with $r_{\max}=4$ m (the
upstream code stores $r_{\max}$ minus the distance, so $r_{\max}-\lambda$ recovers the
distance to the surface), and $\delta_{t,k}$ the distance to the surface of the $k$-th
nearest moving obstacle, clamped to the sensor range. Every term is evaluated once per
training step; $z_{lo}$ and $z_{hi}$ are the per-episode bounds
$\min(z_{\text{start}}, z_{\text{goal}}) \mp 0.2$, not the fixed terminal bounds.

## The policy

An actor-critic with three input branches:

* LiDAR branch — three convolutions (4 channels 5x3, then 16 at stride 2x1, then 16
  at stride 2x2, ELU), a 128-unit linear layer and layer normalisation, turning the
  36 x 4 range image into 128 features.
* Dynamic obstacle branch — MLP 50 -> 128 -> 64.
* Ego state — 8 values.

The three are concatenated (200 features) and passed through two 256-unit layers.
The actor predicts the alpha and beta of a Beta distribution over the three velocity
commands, the critic predicts a value. 177,388 parameters in total. At rollout time
the distribution mean is used.

## What is honest about these numbers

* The checkpoint is the released one. Nothing was trained or fine-tuned; the reward
  table above is what the policy was shaped by, evaluated on the states it produced.
* The scenarios are sampled once per episode from a fixed seed list, so these are ten
  particular fields per scene, not an average over all layouts. Ten episodes is a
  sample, not a survey.
* The collision threshold is the body radius, 0.25 m, and it is applied symmetrically:
  a robot that comes within 0.25 m of an obstacle surface ends its run, and two robots
  within 0.5 m of each other both end theirs. Success, collision and timeout are
  mutually exclusive, so the three rates always sum to 100 %.
* The 10 % collision rate in the dynamic scene is real behaviour, not a metric
  artefact: the safety filter only vetoes the robot's own next step and assumes the
  obstacles stay where they are, so a fast lateral approach can still close the gap
  between two decisions.
* No video is edited: `media/` is the frame sequence the runner wrote for episode 1 of
  each scene, encoded with the ffmpeg line above.

## References

1. Z. Xu, X. Han, H. Shen, H. Jin, K. Shimada, "NavRL: Learning Safe Flight in Dynamic
   Environments," *IEEE Robotics and Automation Letters*, vol. 10, no. 4,
   pp. 3668-3675, 2025. doi:[10.1109/LRA.2025.3546069](https://doi.org/10.1109/LRA.2025.3546069),
   preprint [arXiv:2409.15634](https://arxiv.org/abs/2409.15634).
2. Z. Xu, "NavRL — Autonomous UAV Navigation with Reinforcement Learning," source code
   at commit `3725bcc2e7c1be4ecf1455d922299ae85042603a`,
   [github.com/Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL), MIT licence.
   The files vendored into `src/navrl_pretrained/` are listed in `ATTRIBUTION.md`.
3. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy
   Optimization Algorithms," [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), 2017.
   The actor-critic algorithm the checkpoint was trained with.
4. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, "High-Dimensional
   Continuous Control Using Generalized Advantage Estimation,"
   [arXiv:1506.02438](https://arxiv.org/abs/1506.02438), 2015. The GAE estimator used
   in the upstream PPO configuration (`gamma = 0.99`, `lambda = 0.95`).

## Acknowledgement

The inference code and the checkpoint in `src/navrl_pretrained/` come from the NavRL
project (Zhefan Xu, MIT licence). See `ATTRIBUTION.md` for the exact files.

