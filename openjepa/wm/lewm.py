"""LeWM: an end-to-end JEPA world model trained from pixels (Maes et al., arXiv:2603.19312).

Pure-PyTorch reimplementation. Layer layout and numerics follow the reference code
(github.com/lucas-maes/le-wm) so its released weights load with `openjepa.wm.hub`.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class LeWMConfig:
    img_size: int = 224
    patch_size: int = 14
    enc_dim: int = 192
    enc_depth: int = 12
    enc_heads: int = 3
    emb_dim: int = 192
    proj_hidden: int = 2048
    action_dim: int = 25  # env action dim x frameskip
    action_smooth_dim: int = 10
    history: int = 3
    pred_depth: int = 6
    pred_heads: int = 16
    pred_dim_head: int = 64
    pred_mlp: int = 2048
    pred_dropout: float = 0.1


# ---------------------------------------------------------------- encoder (HF-ViT numerics)


class ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float = 1e-12):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ViT(nn.Module):
    """Pre-LN ViT returning the final-layer-normed CLS token."""

    def __init__(self, img_size: int, patch_size: int, dim: int, depth: int, heads: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + (img_size // patch_size) ** 2, dim))
        self.blocks = nn.ModuleList(ViTBlock(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-12)
        for p in (self.cls_token, self.pos_embed):
            nn.init.trunc_normal_(p, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):  # (B, 3, H, W) -> (B, D)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x[:, 0])


# ---------------------------------------------------------------- predictor (AdaLN-zero)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if self.training:
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout, is_causal=True)
        else:
            # T <= history (3): SDPA's fused kernels tile 64x64 and waste ~8x on this; plain
            # matmuls are exact to 1e-6 and 375 -> 48 us for 300x16 heads (RTX 5090, fp32).
            s = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            a = s.masked_fill(mask, float("-inf")).softmax(-1) @ v
        return self.drop(self.to_out(a.transpose(1, 2).reshape(B, T, -1)))


class AdaLNBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float):
        super().__init__()
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim), nn.Dropout(dropout),
        )  # fmt: skip
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + sh1)
        return x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + sh2)


class Predictor(nn.Module):
    """Causal transformer: (emb_t, act_t) for t<=T -> predicted emb_{t+1}."""

    def __init__(self, cfg: LeWMConfig):
        super().__init__()
        d = cfg.emb_dim
        self.pos_embedding = nn.Parameter(torch.randn(1, cfg.history, d))
        self.layers = nn.ModuleList(
            AdaLNBlock(d, cfg.pred_heads, cfg.pred_dim_head, cfg.pred_mlp, cfg.pred_dropout)
            for _ in range(cfg.pred_depth)
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x, c):
        x = x + self.pos_embedding[:, : x.size(1)]
        for blk in self.layers:
            x = blk(x, c)
        return self.norm(x)


def _mlp_bn(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.BatchNorm1d(d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out)
    )


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, smooth_dim: int, emb_dim: int):
        super().__init__()
        self.patch_embed = nn.Linear(action_dim, smooth_dim)  # == Conv1d(k=1) in the reference
        self.embed = nn.Sequential(
            nn.Linear(smooth_dim, 4 * emb_dim), nn.SiLU(), nn.Linear(4 * emb_dim, emb_dim)
        )

    def forward(self, a):  # (..., T, A) -> (..., T, D)
        return self.embed(self.patch_embed(a.to(self.patch_embed.weight.dtype)))


# ---------------------------------------------------------------- world model


class LeWM(nn.Module):
    """World-model API used by planners:

    encode(pixels)            pixels (B, T, 3, H, W), ImageNet-normalized -> z (B, T, D)
    predict(z, a)             z (B, T, D), a (B, T, A) -> z_next (B, T, D), causal
    rollout(z_hist, a_hist, a_plan) -> predicted latents for each planned step
    """

    def __init__(self, cfg: LeWMConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or LeWMConfig()
        self.encoder = ViT(cfg.img_size, cfg.patch_size, cfg.enc_dim, cfg.enc_depth, cfg.enc_heads)
        self.projector = _mlp_bn(cfg.enc_dim, cfg.proj_hidden, cfg.emb_dim)
        self.action_encoder = ActionEncoder(cfg.action_dim, cfg.action_smooth_dim, cfg.emb_dim)
        self.predictor = Predictor(cfg)
        self.pred_proj = _mlp_bn(cfg.emb_dim, cfg.proj_hidden, cfg.emb_dim)

    def encode(self, pixels):
        B, T = pixels.shape[:2]
        z = self.projector(self.encoder(pixels.flatten(0, 1)))
        return z.view(B, T, -1)

    def predict(self, z, a):
        B, T, D = z.shape
        h = self.predictor(z, self.action_encoder(a))
        return self.pred_proj(h.reshape(B * T, D)).view(B, T, D)

    @torch.no_grad()
    def rollout(self, z_hist, a_hist, a_plan):
        """Autoregressive latent rollout for N candidate plans.

        z_hist (1, h, D) observed latents, a_hist (1, h-1, A) actions taken between them,
        a_plan (N, H, A) candidates; a_plan[:, 0] is applied at the last observed latent.
        Returns (N, H, D): the latent after each planned action.
        """
        N, H, _ = a_plan.shape
        k = self.cfg.history
        z = z_hist.expand(N, -1, -1)
        e = self.action_encoder(torch.cat([a_hist.expand(N, -1, -1), a_plan], dim=1))
        h0 = z.size(1)
        for t in range(H):
            ctx = z[:, -k:]
            h = self.predictor(ctx, e[:, h0 + t - ctx.size(1) : h0 + t])[:, -1]
            z = torch.cat([z, self.pred_proj(h)[:, None]], dim=1)  # only the last token is used
        return z[:, h0:]


def lewm_loss(model: LeWM, pixels, actions, sigreg, lambd: float = 0.09):
    """Teacher-forced next-latent MSE + SIGReg on encoder latents. No EMA, no stop-grad.

    pixels (B, k+1, 3, H, W), actions (B, k+1, A): a_t is taken at frame t.
    """
    k = model.cfg.history
    z = model.encode(pixels)
    pred = model.predict(z[:, :k], actions[:, :k])
    pred_loss = (pred - z[:, 1:]).pow(2).mean()
    reg = sigreg(z.transpose(0, 1))
    return pred_loss + lambd * reg, {"pred": pred_loss.detach(), "sigreg": reg.detach()}


def goal_cost(z_pred, z_goal):
    """Squared L2 between the final predicted latent and the goal latent. (N, H, D), (D,) -> (N,)"""
    return (z_pred[:, -1] - z_goal).pow(2).sum(-1)
