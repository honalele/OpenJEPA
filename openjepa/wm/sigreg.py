"""SIGReg: push latents toward an isotropic Gaussian via random 1-D projections and the
Epps-Pulley characteristic-function test (LeJEPA, Balestriero & LeCun). Matches the LeWM code:
17 trapezoid knots on t in [0, 3], weight exp(-t^2/2), 1024 projections."""

import torch
from torch import nn


class SIGReg(nn.Module):
    def __init__(self, knots: int = 17, num_proj: int = 1024, t_max: float = 3.0):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)  # characteristic function of N(0, 1)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

    def forward(self, z):
        """z (T, B, D) -> scalar; each leading index (time step) is tested independently."""
        A = torch.randn(z.size(-1), self.num_proj, device=z.device, dtype=z.dtype)
        A = A / A.norm(dim=0)
        x = (z @ A).unsqueeze(-1) * self.t  # (T, B, P, K)
        err = (x.cos().mean(-3) - self.phi).square() + x.sin().mean(-3).square()
        return ((err @ self.weights) * z.size(-2)).mean()
