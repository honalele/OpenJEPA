"""Latency of one LeWM + CEM planning call (encode obs/goal, then CEM over latent rollouts).

python recipes/bench_plan.py --weights lewm-cube --iters 30 --dtype bf16
"""

import argparse
import time

import torch

from openjepa.planners import cem
from openjepa.runtime.cuda_graph import GraphPlanner
from openjepa.wm import goal_cost
from openjepa.wm.hub import load_official


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lewm-cube")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--graph", action="store_true", help="replay the whole plan as one CUDA graph")
    ap.add_argument("--tf32", action="store_true", help="TF32 tensor cores for fp32 matmuls")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32

    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model = load_official(args.weights).to(args.device, dt).eval()
    A = model.cfg.action_dim
    obs = torch.randn(1, 1, 3, 224, 224, device=args.device, dtype=dt)
    goal = torch.randn(1, 1, 3, 224, 224, device=args.device, dtype=dt)
    no_hist = torch.zeros(1, 0, A, device=args.device, dtype=dt)

    @torch.no_grad()
    def plan():
        z0, zg = model.encode(obs), model.encode(goal)[0, 0]
        cost = lambda a: goal_cost(model.rollout(z0, no_hist, a.to(dt)), zg).float()  # noqa: E731
        return cem(cost, args.horizon, A, samples=args.samples, iters=args.iters,
                   device=args.device)  # fmt: skip

    if args.graph:
        gp = GraphPlanner(model, args.horizon, args.samples, args.iters)
        plan = lambda: gp.plan(obs, goal)  # noqa: E731

    for _ in range(3):
        plan()
    times = []
    for _ in range(args.runs):
        torch.cuda.synchronize() if args.device == "cuda" else None
        t = time.perf_counter()
        plan()
        torch.cuda.synchronize() if args.device == "cuda" else None
        times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    p50, p95 = times[len(times) // 2], times[int(0.95 * (len(times) - 1))]
    name = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    tag = args.dtype + ("+tf32" if args.tf32 else "") + (" graph" if args.graph else " eager")
    print(f"{name} {tag} samples={args.samples} iters={args.iters} H={args.horizon}: "
          f"p50 {p50:.1f} ms  p95 {p95:.1f} ms  ({1e3 / p50:.1f} plans/s)")  # fmt: skip


if __name__ == "__main__":
    main()
