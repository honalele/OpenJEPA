# OpenJEPA

Real-time JEPA latent world models for robot manipulation: plan in latent space fast enough to
close the control loop, in simulation today and on real arms next.

**Status: early.** A pure-PyTorch re-implementation of LeWM (Maes et al.,
[arXiv:2603.19312](https://arxiv.org/abs/2603.19312)) with CEM planning. It loads the official
LeWM checkpoints and reproduces LeWM's OGBench-Cube evaluation.

## Results so far

OGBench single-cube (UR5e arm, MuJoCo), official LeWM weights, LeWM's evaluation protocol:
goal = the same trajectory 25 steps later, 50-step budget, success = cube within 4 cm of the goal.
150 episodes (seeds 42, 0, 1 × 50). Hardware: RTX 5090 Laptop GPU.

| Planner | Success | Plan latency (p50) |
|---|---|---|
| Zero action (do nothing) | 42.7% (64/150) | – |
| CEM, 30 iterations, fp32 | 61.3% (92/150) | ~550 ms |
| CEM, 10 iterations, TF32 + CUDA Graph | **65.3% (98/150)** | **~69 ms** (p95 ≤ 91 ms) |

The real-time configuration loses nothing. The 4-point gap between the two CEM rows is within noise.

Planning latency for one plan (300 candidates × 5 steps, plus encoding the observation and the
goal), measured with `recipes/bench_plan.py`:

| Step | p50 |
|---|---|
| Baseline, fp32, 30 iterations | 837 ms |
| + direct attention at inference (sequence is 3 tokens; SDPA picked a 64×64-tiled kernel) | 586 ms |
| + whole plan captured as one CUDA Graph | 482 ms |
| + TF32 | 247 ms |
| + last-token output projection, action encoding hoisted out of the loop | 234 ms |
| 10 iterations | **78.5 ms** (p95 86.3 ms) |

Correctness checks:

- **fp32 vs official implementation.** The fp32 path matches the official le-wm code to ~1e-6
  on encoder, predictor and planning cost, with the same best CEM candidate and the same top-30
  elites. The parity script is not in this repo yet.
- **CUDA Graph vs eager.** Graph replay is bit-identical to eager execution
  (`tests/test_cuda_graph.py`).
- **TF32 vs fp32.** TF32 picks the same best plan as fp32 in 20 of 20 random tests.

### Read these numbers with care

- **A 42.7% floor.** Because goals are only 25 steps ahead, the cube often has not moved yet,
  so doing nothing already succeeds in 42.7% of episodes. The model's real contribution is about
  +19 to +23 points over that floor. LeWAM ([arXiv:2610.12818](https://arxiv.org/abs/2610.12818))
  reports the same floor.
- **The renderer has to match the data.** LeWM's dataset was rendered with OGBench's visual
  variant: `visual-cube-single-play-v0`, `front_pixels` camera, opaque arm. The state-based
  `cube-single-play-v0` uses a different camera and gripper, and 46% of its pixels differ from
  the dataset frame. The matched setup in `openjepa/envs/cube.py` differs in about 2% of pixels.
- **Still about 10 points below published numbers.** Our 61–65% is below the ~74% reported for
  LeWM on Cube ([arXiv:2608.18669](https://arxiv.org/abs/2608.18669)). Candidate causes are
  residual rendering differences, the evaluation library version, the CEM random stream and the
  MuJoCo version. None has been investigated yet.

## Install

```bash
uv venv && uv pip install -e ".[dev,hub,sim]"
pytest -q
```

Extras:

| Extra | Contents |
|---|---|
| core | `torch` and `numpy` only |
| `hub` | downloads official weights from Hugging Face |
| `sim` | OGBench / MuJoCo environment, HDF5 dataset reader, video writer |
| `dev` | `pytest` and `ruff` |

Rendering is headless (EGL) unless `MUJOCO_GL` is already set.

## Usage

Load the model:

```python
from openjepa.wm.hub import load_official

model = load_official("lewm-cube")  # downloads from huggingface.co/quentinll/lewm-cube
z = model.encode(pixels)  # (B, T, 3, 224, 224), ImageNet-normalized -> (B, T, 192)
```

Measure planning latency (no dataset needed):

```bash
python recipes/bench_plan.py --iters 30                  # fp32 baseline
python recipes/bench_plan.py --iters 10 --tf32 --graph   # real-time configuration
```

Run the closed-loop Cube evaluation. This needs LeWM's Cube dataset, because the action
normalization statistics come from the data and are not stored in the checkpoint. Get
`cube_single_expert.tar.zst` (46.2 GB compressed, MIT) from
[huggingface.co/datasets/quentinll/lewm-cube](https://huggingface.co/datasets/quentinll/lewm-cube)
and extract it to a single `cube_single_expert.h5` (~102 GB).

```bash
H5=path/to/cube_single_expert.h5
python recipes/eval_cube.py --data $H5 --seed 42                          # fp32, 30 iterations
python recipes/eval_cube.py --data $H5 --seed 42 --iters 10 --tf32 --graph
python recipes/eval_cube.py --data $H5 --seed 42 --noop                   # zero-action floor
python recipes/eval_cube.py --data $H5 --iters 10 --tf32 --graph --video out.mp4
```

Repeat with `--seed 0` and `--seed 1` to get the 150-episode numbers. `--video` records the first
8 non-trivial episodes in order, without picking.

## Layout

```
openjepa/
  wm/        lewm.py (encoder, predictor, rollout, loss), sigreg.py, hub.py (official weight loader)
  planners/  cem.py
  runtime/   cuda_graph.py (one CUDA graph per plan)
  envs/      cube.py (OGBench single-cube, rendered to match LeWM's data)
recipes/     bench_plan.py, eval_cube.py
tests/       CPU tests (the CUDA Graph test is skipped without a GPU)
```

## Next

1. Close the ~10-point gap to published Cube numbers.
2. Warm-start CEM so that fewer iterations are needed per plan.
3. Train LeWM from scratch with this code and match the official checkpoint within 5 points.
4. On-device: closed-loop control at ≥ 10 Hz on a Jetson Orin Nano Super, then a real low-cost arm.

## Acknowledgements and license

Built on [LeWM](https://github.com/lucas-maes/le-wm), [OGBench](https://github.com/seohongpark/ogbench)
and [MuJoCo](https://github.com/google-deepmind/mujoco).

OpenJEPA is licensed under Apache-2.0. The official LeWM weights and dataset are MIT-licensed by
their authors and are not redistributed here.
