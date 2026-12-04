# What was changed, and where

This repository is built on NavRL (Zhefan Xu, MIT licence — see `ATTRIBUTION.md`).
This file answers the question "where exactly did you change something", file by
file and line by line, so the repository can be installed and inspected without
guessing.

Two rules apply throughout:

* No upstream file was edited. The vendored files are byte-identical copies; every
  change is an added file or a new script.
* Line numbers refer to this commit. Use `git grep -n <name>` if a file has moved.

---

## 1. Provenance

| Path | Origin | State |
|---|---|---|
| `src/navrl_pretrained/agent.py` | upstream `quick-demos/agent.py` | byte-identical |
| `src/navrl_pretrained/ppo.py` | upstream `quick-demos/ppo.py` | byte-identical |
| `src/navrl_pretrained/utils.py` | upstream `quick-demos/utils.py` | byte-identical |
| `src/navrl_pretrained/env.py` | upstream `quick-demos/env.py` | byte-identical |
| `src/navrl_pretrained/ckpts/navrl_checkpoint.pt` | upstream released checkpoint | byte-identical |
| `src/scenarios.py` | **new** | mine |
| `src/metrics.py` | **new** | mine |
| `src/reward.py` | **new** (transcription of an upstream formula) | mine |
| `src/run_scenes.py` | **new** (replaces the upstream demo script) | mine |
| `src/demo_live.py` | **new** (interactive version of the same run) | mine |
| `src/make_figures.py` | **new** (redraws the summary figure from results.json) | mine |
| `pyproject.toml` | **new** (packaging metadata) | mine |
| `src/navrl_pretrained/__init__.py` | **new** (import shim, see section 7) | mine |
| `tests/`, `results/`, `docs/`, `media/` | **new** | mine |

Upstream commit: `3725bcc2e7c1be4ecf1455d922299ae85042603a`
(`github.com/Zhefan-Xu/NavRL`).

SHA-256 of the vendored files, first 16 hex digits, so a reader can confirm the
copy is unmodified:

```
agent.py  35B2F0F1FFA3347F      ppo.py    71DBD99B54660AEF
utils.py  4A393BBE67DDD831      env.py    D28CD6D35C35525B
ckpts/navrl_checkpoint.pt               51FA3DBDC6BA8962
```

177,388 parameters in 37 tensors (counted from the checkpoint).

Note on `env.py`: it is the upstream **obstacle sampler** from `quick-demos/`
(`generate_obstacles_grid` at line 5, `sample_free_start` at 35, `sample_free_goal`
at 55) — not the training environment. It is vendored for provenance and is not
imported by anything in this repository. The training environment, which holds the
reward, lives in a different upstream file that is *not* vendored; see section 5.

Note on `docs/`: `NavRL_MultiRobot_Analysis.docx` is a written report, not a
generated artefact. Every number in it is copied from `results/results.json`, and
the figures come from `results/fig_nav_scenarios.png` and `docs/frames/`, which
`run_scenes.py` regenerates. There is no script in this repository that rebuilds
the .docx itself — change the numbers and the report has to be edited by hand.

---

## 2. Where the static obstacles are

| What | Where |
|---|---|
| Radius range 0.6–1.1 m | `src/scenarios.py:27` (`STATIC_RADIUS`) |
| Placement rule | `src/scenarios.py:62` (`make_static`) |
| Count per scene (15 / 0 / 7) | `src/run_scenes.py:199-203` |
| Drawn as grey discs | `src/run_scenes.py:93` |
| Sensed by the policy (ray casting) | `src/run_scenes.py:142-145` → `utils.get_ray_cast` |
| Used by the safety layer | `src/scenarios.py:111-113` |
| Used by the metrics | `src/scenarios.py:154` |

`make_static` is rejection sampling, not the upstream grid: a candidate centre is
drawn uniformly from `x ∈ [-14, 14]`, `y ∈ [-12.5, 12.5]`, rejected if its surface
comes within 2.0 m of another obstacle or within 2.0 m of any start or goal. The
sampler gives up after 20 000 tries and returns fewer obstacles than asked; with
15 obstacles over that area this never happened in the recorded runs.

The upstream alternative is `src/navrl_pretrained/env.py:5`
(`generate_obstacles_grid`, a 10 x 10 grid with radius 0.3–0.5 m). It is kept for
reference only and is not called.

## 2b. Where the starts and the goals are set

`src/scenarios.py:33` (`make_robots`) is the only place that places them.

| What | Where |
|---|---|
| Start position | `scenarios.py:46` — `rng.uniform([-15, -13], [-6, 13])`, i.e. the left half |
| Goal position | `scenarios.py:54` — `rng.uniform([6, -13], [15, 13])`, i.e. the right half |
| Steering direction | `scenarios.py:66` — `dirs = goals[i] - starts[i]` |
| Start separation rule | `scenarios.py:23` (`START_MIN_SEP = 4.5`) |
| Goal separation rule | `scenarios.py:24` (`GOAL_MIN_SEP = 4.0`) |
| Trip length rule | `scenarios.py:25` (`GOAL_MIN_DIST = 12.0`) |
| Who calls it | `src/run_scenes.py:91` and `src/demo_live.py` |

Left-to-right traffic is deliberate: starts in the left half and goals in the right
half make the 12 m minimum trip hold by construction and make a still frame readable
without a caption. Nothing else in the repository places a start or a goal.

## 3. Where the dynamic obstacles are

| What | Where |
|---|---|
| Speed range 1.0–3.0 m/s | `src/scenarios.py:28` (`DYN_SPEED`) |
| Radius range 0.34–0.5 m | `src/scenarios.py:29` (`DYN_RADIUS`) |
| Heading change interval, 40 steps = 4 s | `src/scenarios.py:30` (`DYN_TURN_EVERY`) |
| Initial position / heading / speed | `src/scenarios.py:79` (`make_dynamic`) |
| Radius per obstacle | `src/scenarios.py:95` (`radii`) |
| Motion update, border bounce at ±15 m | `src/scenarios.py:131` (`step_dynamic`) |
| Called once per step | `src/run_scenes.py:123` |
| Drawn as coloured discs | `src/run_scenes.py:102-108` |
| Count per scene (0 / 15 / 8) | `src/run_scenes.py:199-203` |

Initial centres are uniform in `x ∈ [-15, 15]`, `y ∈ [-13, 13]`, at least 1.6 m
apart. Every 40 steps each obstacle gets a new random heading and a new speed, so
the speed is re-drawn, not just the direction.

There is a detail worth stating plainly, because it limits how well the scenes are
solved: `get_dyn_obs_state` (`src/navrl_pretrained/utils.py:280`) encodes the five
nearest moving obstacles within 4 m as relative position and velocity, and its
`width`/`height` slots are filled with zeros (lines 335-336). The policy therefore
sees moving obstacles as **points at their centre**; the 0.34–0.5 m radius is used
only by the safety filter and by the metrics. This is why the dynamic scenes show
penetrations (section 6).

## 4. What replaces what, against the upstream demo

The upstream `quick-demos/multi-robot-navigation.py` is an interactive matplotlib
animation. It was not patched; `src/run_scenes.py` is a re-implementation of the
same idea with measurable output. The behavioural differences:

| Item | upstream demo | this repository |
|---|---|---|
| Robots | 8 | 6 |
| Static obstacles | 10 x 10 grid, r = 0.3–0.5 m | 15 sampled, r = 0.6–1.1 m |
| Starts | fixed line at y = -18 m | sampled, ≥ 4.5 m apart |
| Goals | fixed line at y = +18 m | sampled, ≥ 4.0 m apart and ≥ 12 m from own start |
| Arena | ±20 m view | ±18 m view, obstacles inside ±14 / ±12.5 m |
| Goal threshold | 0.3 m | 0.6 m |
| Dynamic obstacles | none of its own (other robots only) | moving cylinders *plus* other robots |
| Safety layer | none | `src/scenarios.py:99` |
| Metrics | none | `src/metrics.py` |
| Random seeds | 0 | 202 / 101 / 303, then one per episode (10 episodes per scene) |
| Rendering | interactive animation | headless Agg frames, optional (`NO_FRAMES=1`) |
| Output | screen only | `results/results.json` + `results/episodes.csv` |

The safety layer is the only piece that changes a command after the policy has
spoken. It looks one step ahead: if the next position would be inside an obstacle
plus a 0.35 m margin (or outside ±17.5 m), it brakes and slides along the tangent of
the nearest blocker instead. It does not predict where the moving obstacles will be
next step, which is why a fast lateral approach can still close the gap between two
decisions.

The metric definitions changed in this revision, and the change is load-bearing.
`src/metrics.py:21` (`classify_contact`) now treats a centre-to-surface clearance
below the **body radius**, 0.25 m, as a collision — the earlier version only counted
"centre inside the circle", which let a robot sink half a body into a rock and still
count as clean. `src/metrics.py:35` (`summarise`) makes success, collision and
timeout mutually exclusive, so the three rates always add up to 100 % over the same
60 robot runs. `src/run_scenes.py` stops a robot the moment it collides (the upstream
termination rule) instead of letting it fly on.

## 5. The reward function is measured, not only quoted

Nothing here trains a policy. `src/reward.py` transcribes the equation and
`src/run_scenes.py` evaluates it once per step per robot on exactly the state the
policy saw, then sums each term per robot. That is what makes the reward table in the
README a measurement rather than a quotation: the numbers in it are accumulated from
`reward.py` at run time, not restated from the paper.

Two details matter for anyone re-deriving those numbers:

* the smoothness term enters the sum **negative** (`−0.1 · ‖Δv‖`), so the column in
  `results/episodes.csv` is already signed and the six columns add up to
  `reward_total`;
* the dynamic safety term is 0 in the static scene by construction, because a scene
  with no moving obstacles omits that term instead of scoring it.

Source: upstream `isaac-training/training/scripts/env.py`, lines 546–580, at commit
`3725bcc`. That file is **not** vendored here — only the four `quick-demos/` files
are. Read it upstream at
`https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/isaac-training/training/scripts/env.py`.

This is deliberate: vendoring the whole training environment would drag in Isaac
Sim, which cannot run without a GPU, and the point of the split is that the parts
that are checked here have no such dependency.

## 6. The numbers a reader will ask for

Everything a reviewer usually asks in one table. Left column: the setting.
Middle: the value. Right: the line that sets it.

| Setting | Value | Where |
|---|---|---|
| Policy step | dt = 0.1 s | `scenarios.py:17` |
| Episode length | 560 steps = 56 s | `scenarios.py:18` |
| Robots | 6 | `scenarios.py:21` |
| Goal reached radius | 0.6 m | `scenarios.py:19` |
| Robot radius (contact, safety) | 0.25 m | `scenarios.py:20` |
| Start separation | >= 4.5 m | `scenarios.py:23` |
| Goal separation | >= 4.0 m | `scenarios.py:24` |
| Goal distance from own start | >= 12 m | `scenarios.py:25` |
| Static obstacle radius | 0.6–1.1 m | `scenarios.py:27` |
| Dynamic obstacle speed | 1.0–3.0 m/s | `scenarios.py:28` |
| Dynamic obstacle radius | 0.34–0.5 m | `scenarios.py:29` |
| Heading / speed re-draw | every 40 steps (4 s) | `scenarios.py:30` |
| LiDAR | 36 x 4 beams, range 4 m, 10 deg, vfov -10/0/10/20 | `run_scenes.py:54-56` |
| Dynamic obstacle input | 5 nearest within 4 m, 10 numbers each | `utils.py:280` |
| Ego state | 8 values | `agent.py:16` |
| Action | 3 values, Beta distribution, limit 2.0 m/s | `agent.py:29`, upstream `cfg/ppo.yaml` |
| Collision threshold (body contact) | centre-to-surface < 0.25 m | `run_scenes.py:209` |
| Episodes per scene | 10, seeds 202+k / 101+k / 303+k | `run_scenes.py:58-59` |
| Checkpoint parameters | 177,388 | `ckpts/navrl_checkpoint.pt` |
| PPO used upstream to train it | gamma 0.99, lambda 0.95 | upstream `training/scripts/ppo.py:60` |
| PPO hyperparameters | lr 5e-4, clip 0.1, 4 epochs, 16 minibatches | upstream `cfg/ppo.yaml` |
| Episodes trained **in this repository** | **0** | — |

The last row is the one to say out loud before anyone asks: the policy is not
trained here. The checkpoint is the released one, used for inference on CPU. The
layer-by-layer description of the network (three convolution branches, 200
concatenated features, two 256-unit layers, Beta head) is in the README under
"The policy"; `agent.py:16-34` is the code that builds it.

## 7. Packaging, without editing upstream

`pyproject.toml` makes the repository installable (`pip install git+https://...`),
so a reader does not have to clone it and wire up `sys.path`. Installing it adds two
commands:

* `navrl-scenes` — the batch run, writes `results/results.json` and PNG frames.
* `navrl-live` — the same episode drawn in an interactive matplotlib window, for
  showing the policy instead of tabulating it. Needs a display; `navrl-live static`
  and `navrl-live dynamic` pick one scene.

`demo_live.py` is the only module that adds a graphical front-end, and it is
deliberately thin: it calls the same `scenarios.py` samplers, the same `agent.plan()`
and the same `safety_filter()`, and redraws the canvas once per step. If the numbers
in `results.json` are right, what the window shows is right, because it is the same
code path.

Two files exist only for that reason, and neither touches an upstream line:

* `pyproject.toml` — metadata, the pinned dependency list, the `navrl-scenes` entry
  point, and the mapping that keeps the modules where they are
  (`package-dir = {"" = "src"}`, `py-modules` for the four top-level modules,
  `packages = ["navrl_pretrained"]`).
* `src/navrl_pretrained/__init__.py` — the vendored modules import each other by
  top-level name (`from ppo import PPO` in `agent.py`), which only works when that
  directory is on `sys.path`. The shim puts it there on import instead of rewriting
  the upstream imports.

One behaviour follows from being installable: frames and results are written to the
**current working directory** (`runs/frames/`, `results/results.json`), not next to
the module. Running from a checkout behaves exactly as before, because the checkout
root is the working directory.

## 8. Reproducibility

One command produces `results/results.json` and `results/episodes.csv`:

```bash
NO_FRAMES=1 python src/run_scenes.py     # 3 scenes x 10 episodes, ~2.5 min on CPU
python src/run_scenes.py                 # same numbers, plus PNG frames for episode 1
EPISODES=30 NO_FRAMES=1 python src/run_scenes.py
python src/run_scenes.py dynamic         # one scene only
```

`run_scenes.py` is the only script that writes `results/`; `make_figures.py` redraws
the summary figure from `results.json`; `media/` is the frame sequence encoded
afterwards with ffmpeg (command in the README).

Verified 2026-12-02 by running from a fresh checkout in the CPU-only Ubuntu 22.04 VM
on the pinned stack (Python 3.10, torch 2.3.1+cpu, numpy 1.26.4, matplotlib 3.10.9,
tensordict 0.4.0, torchrl 0.4.0, einops 0.8.2): the three scenes come out at
95.0 % / 68.3 % / 80.0 % success with 5.0 % / 31.7 % / 18.3 % collisions and mean
clearances 0.65 / 0.74 / 0.69 m, and the 54 tests pass.

Two traps worth knowing, both fixed in `requirements.txt`:

* `torchrl` before 0.4.0 is required for `CompositeSpec`, but `torchrl==0.4.0`
  itself declares `torch>=2.3`, so a `torch>=2.0` range silently pulls a newer
  `torchrl` that renames that API. Hence the exact pins.
* `einops` is imported by `ppo.py` (upstream `Rearrange`) but is not listed in
  NavRL's own `quick-demos` requirements. Without it a fresh install fails at
  `import ppo`.

## 9. What is not claimed

* The checkpoint is the released one. No training, no fine-tuning, no extra data.
* Ten episodes per scene, sampled from fixed seeds, so the tables describe ten
  particular fields per scene — a sample, not a survey over layouts.
* The collisions in the dynamic scene are real behaviour. They follow from the policy
  seeing obstacle centres only (section 3) and from the safety filter not predicting
  the next obstacle position (section 4).
* The static obstacle sampler may return fewer obstacles than requested if the
  rejection loop exhausts its 20 000 tries. It has not happened with the seeds used
  here, but it is a silent failure mode rather than an error.






