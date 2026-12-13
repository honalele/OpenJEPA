"""Cross-entropy method over action sequences in a world model's latent space."""

import torch


@torch.no_grad()
def cem(
    cost_fn,
    horizon: int,
    action_dim: int,
    *,
    samples: int = 300,
    iters: int = 30,
    elites: int = 30,
    init_std: float = 1.0,
    mean=None,
    generator=None,
    device=None,
):
    """Minimise cost_fn((N, H, A) -> (N,)) with a diagonal Gaussian. Returns the final mean (H, A).

    Defaults follow LeWM's PushT setting (300 samples, top-30, 30 iterations, std 1).
    `mean` warm-starts the search (e.g. the previous plan shifted by one step).
    """
    mu = torch.zeros(horizon, action_dim, device=device) if mean is None else mean.clone()
    std = torch.full_like(mu, init_std)
    for _ in range(iters):
        noise = torch.randn(samples, horizon, action_dim, device=mu.device, generator=generator)
        cand = mu + std * noise
        cand[0] = mu  # always score the current mean, as stable_worldmodel's CEMSolver does
        idx = cost_fn(cand).topk(elites, largest=False).indices
        top = cand[idx]
        mu, std = top.mean(0), top.std(0)
    return mu
