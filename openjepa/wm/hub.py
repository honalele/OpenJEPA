"""Load the official LeWM checkpoints (huggingface.co/quentinll/lewm-*) into `LeWM`."""

import json
import re
from pathlib import Path

import torch

from .lewm import LeWM, LeWMConfig

OFFICIAL = ("lewm-pusht", "lewm-cube", "lewm-tworooms", "lewm-reacher")


def remap_official(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            k = (
                k.replace("encoder.embeddings.cls_token", "encoder.cls_token")
                .replace("encoder.embeddings.position_embeddings", "encoder.pos_embed")
                .replace("encoder.embeddings.patch_embeddings.projection", "encoder.patch_embed")
                .replace("encoder.encoder.layer.", "encoder.blocks.")
                .replace("encoder.layernorm.", "encoder.norm.")
                .replace(".attention.output.dense.", ".proj.")
                .replace(".intermediate.dense.", ".fc1.")
                .replace(".output.dense.", ".fc2.")
                .replace(".layernorm_before.", ".norm1.")
                .replace(".layernorm_after.", ".norm2.")
            )
        k = (
            k.replace("predictor.transformer.", "predictor.")
            .replace("attn.to_out.0.", "attn.to_out.")
            .replace(".net.", ".")  # reference wraps MLPs in a `.net` Sequential
        )
        if k == "action_encoder.patch_embed.weight":
            v = v.squeeze(-1)  # Conv1d(k=1) -> Linear
        out[k] = v
    # HF ViT keeps q/k/v separate; fuse into one qkv projection.
    pat = re.compile(r"(encoder\.blocks\.\d+)\.attention\.attention\.query\.(\w+)")
    for k in [k for k in out if pat.match(k)]:
        base, kind = pat.match(k).groups()
        qkv = [out.pop(f"{base}.attention.attention.{n}.{kind}") for n in ("query", "key", "value")]
        out[f"{base}.qkv.{kind}"] = torch.cat(qkv, dim=0)
    return out


def config_from_official(cfg: dict) -> LeWMConfig:
    p, a = cfg["predictor"], cfg["action_encoder"]
    return LeWMConfig(
        img_size=cfg["encoder"]["image_size"],
        patch_size=cfg["encoder"]["patch_size"],
        emb_dim=p["output_dim"],
        action_dim=a["input_dim"],
        history=p["num_frames"],
        pred_depth=p["depth"],
        pred_heads=p["heads"],
        pred_dim_head=p["dim_head"],
        pred_mlp=p["mlp_dim"],
        pred_dropout=p["dropout"],
    )


def load_official(name_or_dir: str) -> LeWM:
    """`name_or_dir`: a local dir with weights.pt + config.json, or one of OFFICIAL
    (downloaded with huggingface_hub; needs the `hub` extra)."""
    d = Path(name_or_dir).expanduser()
    if not d.is_dir():
        from huggingface_hub import snapshot_download

        d = Path(snapshot_download(f"quentinll/{name_or_dir}", allow_patterns=["*.pt", "*.json"]))
    cfg = json.loads((d / "config.json").read_text())
    if cfg["encoder"].get("size") != "tiny":
        raise NotImplementedError(f"encoder size {cfg['encoder'].get('size')}")
    model = LeWM(config_from_official(cfg))
    sd = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(remap_official(sd), strict=True)
    return model.eval()
