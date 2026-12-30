"""Versioned tensor-only cache shared by preprocessing and inference."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA = "surfshot-cache-v1"
LATENT = (1, 16, 13, 60, 104)
TOKENS = 26 * 30 * 52
SHAPES = {
    "source_latent": LATENT,
    "target_noise": LATENT,
    "source_noise": LATENT,
    "render_latent": LATENT,
    "render_alpha": (1, 1, 13, 60, 104),
    "source_mask": (1, 2, 49, 480, 832),
    "viewmats": (1, TOKENS, 4, 4),
    "mask_emb": (1, TOKENS, 5),
}


def validate(tensors):
    if set(tensors) != set(SHAPES) | {"context"}:
        raise ValueError("unexpected cache tensor names")
    for key, shape in SHAPES.items():
        value = tensors[key]
        if tuple(value.shape) != shape:
            raise ValueError(f"{key} shape {tuple(value.shape)} differs from {shape}")
    context = tensors["context"]
    if context.ndim != 3 or context.shape[0] != 1 or context.shape[-1] != 4096:
        raise ValueError("context must have shape [1, tokens, 4096]")
    for key, value in tensors.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"nonfinite cache values in {key}")


def read(path: Path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        if (handle.metadata() or {}).get("schema") != SCHEMA:
            raise ValueError(f"expected {SCHEMA}")
        tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    validate(tensors)
    return tensors


def write(path: Path, tensors):
    validate(tensors)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}, temp, metadata={"schema": SCHEMA})
    temp.replace(path)
