from pathlib import Path

import pytest
import torch

from openjepa.planners import cem
from openjepa.wm import LeWM, LeWMConfig, SIGReg, goal_cost, lewm_loss
from openjepa.wm.hub import load_official

TINY = LeWMConfig(
    img_size=28,
    patch_size=14,
    enc_dim=32,
    enc_depth=2,
    enc_heads=2,
    emb_dim=32,
    proj_hidden=64,
    action_dim=4,
    pred_depth=2,
    pred_heads=2,
    pred_dim_head=16,
    pred_mlp=64,
    pred_dropout=0.0,
)


def _model():
    torch.manual_seed(0)
    return LeWM(TINY)


def test_shapes():
    m = _model().eval()
    z = m.encode(torch.randn(2, 4, 3, 28, 28))
    assert z.shape == (2, 4, 32)
    assert m.predict(z[:, :3], torch.randn(2, 3, 4)).shape == (2, 3, 32)


def test_predictor_is_causal():
    m = _model().eval()
    for blk in m.predictor.layers:  # adaLN-zero init makes blocks identity; perturb them
        torch.nn.init.normal_(blk.adaLN_modulation[1].weight, std=0.1)
    z, a = torch.randn(1, 3, 32), torch.randn(1, 3, 4)
    z2, a2 = z.clone(), a.clone()
    z2[:, 2] += 1.0
    a2[:, 2] += 1.0
    torch.testing.assert_close(m.predict(z, a)[:, :2], m.predict(z2, a2)[:, :2])
    assert not torch.allclose(m.predict(z, a)[:, 2], m.predict(z2, a2)[:, 2])


def test_rollout_matches_stepwise_predict():
    m = _model().eval()
    z0 = torch.randn(1, 1, 32)
    plan = torch.randn(5, 4, 4)
    out = m.rollout(z0, torch.zeros(1, 0, 4), plan)
    z, a = z0.expand(5, -1, -1), plan
    for t in range(4):
        ctx = z[:, -3:]
        z = torch.cat([z, m.predict(ctx, a[:, t + 1 - ctx.size(1) : t + 1])[:, -1:]], dim=1)
    torch.testing.assert_close(out, z[:, 1:])


def test_training_reduces_loss():
    m = _model().train()
    sig = SIGReg(num_proj=64)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    px, act = torch.randn(8, 4, 3, 28, 28), torch.randn(8, 4, 4)
    losses = []
    for _ in range(30):
        loss, _ = lewm_loss(m, px, act, sig)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_sigreg_prefers_gaussian():
    torch.manual_seed(0)
    sig = SIGReg()
    gauss = sig(torch.randn(1, 512, 16))
    collapsed = sig(torch.zeros(1, 512, 16) + 0.01 * torch.randn(1, 512, 16))
    shifted = sig(torch.randn(1, 512, 16) + 2.0)
    assert gauss < 0.1 * collapsed and gauss < 0.1 * shifted


def test_cem_finds_quadratic_minimum():
    target = torch.tensor([[0.5, -1.0], [2.0, 0.0]])
    g = torch.Generator().manual_seed(0)
    mu = cem(lambda x: (x - target).pow(2).sum((1, 2)), 2, 2, iters=20, generator=g)
    torch.testing.assert_close(mu, target, atol=0.05, rtol=0)


def test_goal_cost_zero_at_goal():
    zp = torch.randn(3, 5, 8)
    assert goal_cost(zp, zp[0, -1])[0] == 0


OFFICIAL_DIR = Path("~/.cache/openjepa/lewm-cube").expanduser()


@pytest.mark.skipif(not (OFFICIAL_DIR / "weights.pt").exists(), reason="no cached weights")
def test_official_weights_load_strict():
    m = load_official(str(OFFICIAL_DIR))
    assert sum(p.numel() for p in m.parameters()) > 15e6
    z = m.encode(torch.randn(1, 1, 3, 224, 224))
    assert torch.isfinite(z).all()
