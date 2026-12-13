"""Capture one full planning call (encode obs + goal, CEM over latent rollouts) as a CUDA graph.

Thousands of small kernels per plan become one replay: no per-kernel CPU launch cost, no Python
in the loop. Shapes are fixed at capture time; inputs are copied into static buffers.
"""

import torch

from ..planners import cem
from ..wm import goal_cost


class GraphPlanner:
    def __init__(self, model, horizon=5, samples=300, iters=30, elites=30, init_std=1.0):
        p = next(model.parameters())
        assert p.is_cuda and not model.training, "needs an eval-mode model on CUDA"
        dev, dt, A, S = p.device, p.dtype, model.cfg.action_dim, model.cfg.img_size
        self.obs = torch.zeros(1, 1, 3, S, S, device=dev, dtype=dt)
        self.goal = torch.zeros_like(self.obs)
        self.mean = torch.zeros(horizon, A, device=dev)
        no_hist = torch.zeros(1, 0, A, device=dev, dtype=dt)

        @torch.no_grad()
        def run():
            z0, zg = model.encode(self.obs), model.encode(self.goal)[0, 0]
            cost = lambda a: goal_cost(model.rollout(z0, no_hist, a.to(dt)), zg).float()  # noqa: E731
            return cem(cost, horizon, A, samples=samples, iters=iters, elites=elites,
                       init_std=init_std, mean=self.mean)  # fmt: skip

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up allocator / cuBLAS handles before capture
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = run()

    def plan(self, obs, goal, mean=None):
        """obs, goal: (1, 1, 3, H, W) normalized images. mean: optional warm start (H, A).
        Returns the planned action sequence (H, A)."""
        self.obs.copy_(obs)
        self.goal.copy_(goal)
        self.mean.copy_(mean) if mean is not None else self.mean.zero_()
        self.graph.replay()
        return self.out.clone()
