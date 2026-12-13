"""Closed-loop LeWM + CEM on OGBench single-cube, following le-wm's eval protocol.

Protocol (le-wm config/eval/cube.yaml + stable_worldmodel World.evaluate): 50 start rows drawn
with seed 42 from the expert dataset, simulator state set from the row, goal = the dataset frame
and cube pose 25 steps later, 50-step budget, success = cube within 4 cm of the goal at any step.
Each plan is 5 blocks x 5 env steps, executed open loop (receding horizon 5).

python recipes/eval_cube.py --data ~/.cache/openjepa/data/lewm-cube/extracted/cube_single_expert.h5
"""

import argparse
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filter the dataset images use)
import numpy as np
import torch

from openjepa.envs.cube import CubeEnv
from openjepa.planners import cem
from openjepa.runtime.cuda_graph import GraphPlanner
from openjepa.wm import goal_cost
from openjepa.wm.hub import load_official


def card(agent, goal, lines, size=720):
    """1280x720 frame: the model's camera on the left, the goal state and captions on the right."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1280, size), (12, 14, 20))
    img.paste(Image.fromarray(agent), (0, 0))
    img.paste(Image.fromarray(goal).resize((360, 360)), (720 + 100, 40))
    d = ImageDraw.Draw(img)
    big, small = ImageFont.load_default(26), ImageFont.load_default(20)
    d.text((820, 8), "goal (25 steps ahead)", font=small, fill=(200, 200, 200))
    y = 420
    for i, line in enumerate(lines):
        d.text((740, y), line, font=big if i == 0 else small, fill=(235, 235, 235))
        y += 40 if i == 0 else 30
    return np.asarray(img)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
GOAL_OFFSET, BUDGET, BLOCK = 25, 50, 5


def to_input(img, device, dtype):
    """(224, 224, 3) uint8 -> (1, 1, 3, 224, 224) ImageNet-normalized."""
    x = (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255 - MEAN) / STD
    return x[None, None].to(device, dtype)


def start_rows(f, n, seed):
    """Same draw as le-wm eval.py: rows that leave GOAL_OFFSET steps before the episode ends."""
    ep_len, ep_off = f["ep_len"][:], f["ep_offset"][:]
    step = np.concatenate([np.arange(n_) for n_ in ep_len])
    max_start = np.repeat(ep_len - GOAL_OFFSET - 1, ep_len)
    valid = np.nonzero(step <= max_start)[0]
    rows = np.sort(valid[np.random.default_rng(seed).choice(len(valid) - 1, size=n, replace=False)])
    assert np.all(np.searchsorted(ep_off, rows, side="right") - 1 >= 0)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="lewm-cube")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--noop", action="store_true", help="baseline: zero action every step")
    ap.add_argument("--video", default="", help="mp4 of the first --video-eps non-trivial episodes")
    ap.add_argument("--video-eps", type=int, default=8)
    ap.add_argument("--caption", action="append", default=[], help="extra caption line (repeat)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    dev = "cuda"

    model = load_official(args.weights).to(dev).eval()
    A, H = model.cfg.action_dim, 5
    with h5py.File(Path(args.data).expanduser(), "r") as f:
        act = f["action"][:]
        act = act[~np.isnan(act).any(1)]
        a_mean, a_std = act.mean(0), act.std(0)  # sklearn StandardScaler, as in le-wm eval
        rows = start_rows(f, args.episodes, args.seed)
        get = lambda k, r: f[k][r]  # noqa: E731
        eps = [
            dict(
                qpos=get("qpos", r), qvel=get("qvel", r), obs0=get("pixels", r),
                goal=get("pixels", r + GOAL_OFFSET), goal_qpos=get("qpos", r + GOAL_OFFSET),
                goal_qvel=get("qvel", r + GOAL_OFFSET),
                goal_pos=get("privileged_block_0_pos", r + GOAL_OFFSET),
                goal_quat=get("privileged_block_0_quat", r + GOAL_OFFSET),
            )
            for r in rows
        ]  # fmt: skip

    if args.graph:
        planner = GraphPlanner(model, horizon=H, iters=args.iters)
        plan = lambda o, g: planner.plan(o, g)  # noqa: E731
    else:
        no_hist = torch.zeros(1, 0, A, device=dev)

        def plan(o, g):
            z0, zg = model.encode(o), model.encode(g)[0, 0]
            cost = lambda a: goal_cost(model.rollout(z0, no_hist, a), zg)  # noqa: E731
            return cem(cost, H, A, iters=args.iters, device=dev)

    torch.cuda.manual_seed(1234)
    env, wins, lat = CubeEnv(), [], []
    genv, frames, shown = (CubeEnv() if args.video else None), [], 0
    mode = (
        "do nothing"
        if args.noop
        else f"CEM {args.iters} iters" + (" | TF32 + CUDA Graph" if args.graph else "")
    )
    for i, ep in enumerate(eps):
        env.reset(ep["qpos"], ep["qvel"], seed=i)
        env.set_target(ep["goal_pos"], ep["goal_quat"])
        goal, obs, queue, ok = to_input(ep["goal"], dev, torch.float32), ep["obs0"], [], False
        # Non-trivial: cube starts >4 cm from the goal (else it counts as a success at step 1).
        rec = args.video and shown < args.video_eps
        rec = rec and np.linalg.norm(env.cube_pos() - ep["goal_pos"]) > 0.04
        if rec:
            genv.reset(ep["goal_qpos"], ep["goal_qvel"], seed=0)
            gimg, shown, n_plans = genv.frame(), shown + 1, 0
        for t in range(BUDGET):
            if args.noop:
                queue = [np.zeros(5)]
            elif not queue:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                a = plan(to_input(obs, dev, torch.float32), goal)
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t0)
                n_plans += 1 if rec else 0
                queue = list(a.view(H * BLOCK, -1).cpu().numpy() * a_std + a_mean)
            ok |= env.step(queue.pop(0))
            steps = t + 1
            obs = env.obs()
            if rec:
                head = f"episode {shown}/{args.video_eps}  step {t + 1}/{BUDGET}"
                plan_ms = f"plan #{n_plans}: {lat[-1] * 1e3:.0f} ms" if lat else ""
                txt = [head, f"LeWM (official weights) + {mode}", plan_ms, *args.caption]
                frames.append(card(env.frame(), gimg, txt))
            if ok:
                break
        wins.append(ok)
        if rec:
            verdict = "SUCCESS" if ok else "MISS (50-step budget used)"
            frames += [card(env.frame(), gimg, [verdict, *txt[1:]])] * 12
        tag = "OK  " if ok else "miss", "  [video]" if rec else ""
        print(f"ep {i:2d} row {rows[i]:7d} {tag[0]} steps {steps}{tag[1]}", flush=True)

    lat_ms = np.array(lat[1:] if len(lat) > 1 else lat or [0.0]) * 1e3
    print(
        f"success {sum(wins)}/{len(wins)} = {100 * np.mean(wins):.1f}% | iters {args.iters} "
        f"tf32 {args.tf32} graph {args.graph} | plan p50 {np.median(lat_ms):.1f} ms "
        f"p95 {np.percentile(lat_ms, 95):.1f} ms ({len(lat)} plans)"
    )
    if frames:
        import imageio.v3 as iio

        iio.imwrite(args.video, np.stack(frames), fps=15, codec="libx264", quality=8)
        print(f"video {args.video}: {len(frames)} frames, {len(frames) / 15:.1f} s")


if __name__ == "__main__":
    main()
