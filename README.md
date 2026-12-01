# Event-assisted hierarchical world model (EWM)

A latent world model for dynamic manipulation, trained offline and used for receding-horizon planning. Event-camera streams keep the visual state current between RGB-D frames. The model is built on a frozen [LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM) encoder and evaluated on the [DOMINO](https://github.com/H-EmbodVis/DOMINO) task `move_can_pot`: pick up a moving can and place it beside a pot.

## Demo

Closed-loop test scenes with the full system: the planner with V called on demand. Each video replays the test run of that scene exactly.

![Test scene 1321](media/demo_scene_1321.gif)

![Test scene 1308](media/demo_scene_1308.gif)

| Row | Panels |
|---|---|
| Sensors | Head camera; events of the last 36 ms (red positive, blue negative); depth of the latest RGB-D frame |
| World model | Wrist camera of the active arm; event update: per-token change of the state since the last RGB-D frame; V's per-token correction of F's forecast for the chosen candidate at the last V call |
| Planner | The four conditions that call V, with their thresholds; timeline of the state value, can height, gripper opening and V calls |

Full-resolution MP4 files are attached to the release (`demo_scene_*.mp4`).

## Components

| Component | What it does |
|---|---|
| State | Frozen LeWM ViT patch tokens, pooled 2×2 to a 6×8 grid, with depth statistics, from the head and active-arm wrist cameras |
| Event update (G and U) | Moves the state forward from the last RGB-D frame using events |
| Change level (F) | Multi-step rollout of candidate actions |
| Visual level (V) | Corrects F's forecasts for a shortlist of candidates. It reads the unpooled 12×16 tokens of the latest head and wrist RGB-D frames, F's forecasts and predicted changes, the change history, the actions and the query times. |
| Task and value readouts (S and `value`) | Score predicted states |
| Proposal (P) | Nominal path around which the planner searches |
| Planner | Searches speed, arm-offset and gripper-timing perturbations of the proposal with CEM, scores them with the world model, and calls V at every decision, never, on demand, or at a fixed period |

## Repository layout

| File | Purpose |
|---|---|
| `ewm/__init__.py` | Paths to data, checkpoints and upstream code |
| `ewm/lewm.py`, `ewm/encoder.py` | LeWM building blocks and the frozen visual encoder |
| `ewm/model.py` | All learned modules |
| `ewm/data.py` | Training batches: history windows, event-driven updates, future query intervals |
| `ewm/cache.py` | Training cache from the recorded expert trajectories: head and wrist latents of every frame, V's context tokens at every RGB-D frame |
| `ewm/collect.py` | Controlled-perturbation data from the expert command streams (`--family single` and `--family segments`) |
| `ewm/wrist_replay.py` | Wrist latents and V's context tokens for `single`-family episodes, rendered by replaying their recorded commands |
| `ewm/train.py` | Joint training of all modules |
| `ewm/sim.py` | DOMINO `move_can_pot` episode: RGB-D and events, 4 ms joint control, DOMINO's success check |
| `ewm/agent.py` | Online system: state estimation, planner, V calls, RGB-D requests |
| `ewm/calibrate.py` | Thresholds for on-demand V calls, measured on validation scenes |
| `ewm/run.py` | Closed-loop evaluation on validation or test scenes |
| `recording/` | Recorder of the expert demonstrations and their labels |
| `RESULTS.md` | Results of the checkpoint |
| `media/` | Demo videos |

## Setup

Tested with Python 3.10, PyTorch 2.7.1 (CUDA 12.8), transformers 4.57, SAPIEN 3.0.0b1 (from DOMINO's environment) and NumPy 1.26.

Expected layout. All paths are relative to the repository root; see `ewm/__init__.py`.

```
research/external/DOMINO          H-EmbodVis/DOMINO @ 9c94f2d, with its assets
research/external/le-wm           lucas-maes/le-wm @ 8edfeb3
research/data/lewm_native_cube/model/{weights.pt,config.json}    from huggingface.co/quentinll/lewm-cube
research/data/hierarchical_multiview_v9/                         expert recordings of scenes 1000+, and the test scene plans
research/data/hierarchical_multiview_v10/                        expert recordings of scenes 20000+ and 50000+
research/data/hierarchical_multiview_v11_full/                   train / val manifest and labels over both
research/data/ewm/{expert,perturbed,segments}/                   training caches built by the commands below
research/results/ewm/model/final.pt                              checkpoint
```

Run every module from the repository root:

```bash
export PYTHONPATH=research/external/DOMINO:research/external/DOMINO/script
python -m ewm.<module> ...
```

## Expert demonstrations

The expert data are DOMINO `move_can_pot` demonstrations, recorded with:
- head, left-wrist and right-wrist RGB-D at 128×96;
- simulated head-camera events;
- 4 ms joint commands and measurements.

`recording/` holds the recorder and the label preparation. `recording/external` links to `research/external`.

Recording one scene takes three steps:
1. If `plans/seed_S.pkl` does not exist, DOMINO's expert plans the scene with cuRobo and the plan is stored. For test scenes only the plan is kept.
2. The expert path is executed and recorded (`seed_S_v0.h5`).
3. The same commands are replayed through the bounded-drive controller at time scales 1.0 and 1.2 (`v1`, `v2`).

```bash
cd recording
export CUDA_HOME=/path/to/cuda-12.8 TORCH_CUDA_ARCH_LIST=12.0      # cuRobo kernels
python scripts/collect.py --seed S --split train|val|test --output OUT   # one scene
python scripts/expand_dataset.py --train 360 --val 40 --output OUT      # scenes 20000+ / 50000+ under a 100 GiB budget
python scripts/prepare_dataset.py --sources V9/manifest.json V10/manifest.v11.complete.json --output V11_FULL   # labels, train/val manifest
```

`recording/configs/` contains:
- `domino_freeze.txt`: the package freeze of the DOMINO environment;
- `curobo_local.patch`: a Warp compatibility fix for cuRobo v0.7.8;
- `oidn_runtime.json`: the OIDN 2.3.3 runtime used for rendering;
- `runtime_constraints.txt`.

Only the `sensor` and `evaluation` sections of `model.json` are read.

Reproducibility:
- From the stored expert plans, recording is bit-exact: every image, depth map, event, command and measurement matches.
- `prepare_dataset.py` reproduces all 1,290 label files and the train/val manifest bit-exactly.
- Planning a scene from scratch with cuRobo is not deterministic, so the stored plans are part of the data.

The plans, collection records, manifests and label files, including the 20 test-scene plans, are the release asset `expert_plans_manifests_labels.tar.gz`.

## Checkpoint

`final.pt` (87 MB, MD5 `19e58f0572a641f5679797edd5c3b913`) is attached to the [GitHub release `ewm-2026-12-02`](../../releases/tag/ewm-2026-12-02):

```bash
gh release download ewm-2026-12-02 -p final.pt -D research/results/ewm/model
```

- **Training:** all modules jointly, from scratch, 20,000 steps.
- **Data:**
  - 1,152 expert trajectories (138 more held out for validation);
  - 531 `single`-family controlled-perturbation episodes;
  - 200 `segments`-family controlled-perturbation episodes.
- The model configuration is stored in the checkpoint (`ckpt['cfg']`).

The release also holds `round.tar.gz`, which contains:
- the training and evaluation script;
- the protocol;
- the thresholds;
- the training log;
- the per-scene evaluation logs, including the single-process timing run.

The code is `ewm/` at the release tag.

## Commands

```bash
# 1) expert cache: head and wrist latents of every 12 ms frame, V's context tokens at every 8th frame (96 ms, the RGB-D period)
python -m ewm.cache --out research/data/ewm/expert

# 2) single family: one perturbation per episode (speed, arm offsets or gripper timing), two per train scene.
#    The checkpoint uses the 530 episodes below and episode 20474_0.
python -m ewm.collect --family single --per-seed 2 --seeds 265 --workers 2 --out SINGLE
python -m ewm.collect --merge --out SINGLE && mv SINGLE/cache research/data/ewm/perturbed
python -m ewm.wrist_replay research/data/ewm/perturbed --workers 5             # wrist latents
python -m ewm.wrist_replay research/data/ewm/perturbed --workers 5 --check     # replay agreement, valid prefix per episode
python -m ewm.wrist_replay research/data/ewm/perturbed --workers 5 --context   # V's context tokens

# 3) segments family: speed, arm offsets and gripper switch re-drawn every 0.3-1.5 s, from the planner's
#    candidate family; 200 train scenes (fixed random subset); wrist and context recorded directly
python -m ewm.collect --family segments --episodes 200 --workers 5 --out research/data/ewm/segments
python -m ewm.collect --merge --out research/data/ewm/segments

# 4) training
python -m ewm.train --out OUT --extra-cache research/data/ewm/perturbed research/data/ewm/segments/cache

# 5) evaluation: one try per scene, 12 s, physics paused while planning
CK="--checkpoint OUT/final.pt --max-seconds 12 --action-cost 2"
python -m ewm.run $CK --split val --limit 100 --visual always --out VAL_V            # V at every decision
python -m ewm.calibrate VAL_V --out thresholds.json                                  # on-demand V thresholds
python -m ewm.run $CK --split test --limit 100 --mode proposal --out TEST_P          # P alone
python -m ewm.run $CK --split test --limit 100 --visual never --out TEST_F           # planner with F only
python -m ewm.run $CK --split test --limit 100 --visual always --out TEST_V          # V at every decision
python -m ewm.run $CK --split test --limit 100 --visual adaptive \
    --adv-threshold T --gap-threshold T --out TEST_ON_DEMAND                          # T from thresholds.json
```

`run.sh` in `round.tar.gz` runs steps 4 and 5 with the settings of the checkpoint.

Other `ewm.run` options:
- `--video` writes the head-camera view with events overlaid.
- `--protocol continuous --commit-lead 0.192` keeps physics running while the planner computes.
- `--visual periodic --visual-period S` calls V every S seconds.

## Results

See [RESULTS.md](RESULTS.md).
