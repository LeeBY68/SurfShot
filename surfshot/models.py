"""Inference-only model construction for the complete SurfShot state dictionary."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from diffsynth.models.wan_video_dit import WanModel, precompute_freqs_cis_3d
from diffsynth.models.wan_video_vae import WanVideoVAE
from surfshot.camera import patch_dit
from surfshot.source_mask import SourceMaskEmbedding

DTYPE = torch.bfloat16


def read_weights(path: Path):
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    # The checkpoint is a tensor-only state dict in a PyTorch ZIP file.
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used" not in str(error):
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def build_dit():
    # The complete checkpoint supplies every trainable tensor. Construct only
    # the skeleton on meta, then build the non-persistent position tables on CPU.
    with torch.device("meta"):
        dit = WanModel(
            dim=5120,
            in_dim=16,
            ffn_dim=13824,
            out_dim=16,
            text_dim=4096,
            freq_dim=256,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=40,
            num_layers=40,
            has_image_input=False,
        )
    dit.freqs = precompute_freqs_cis_3d(128)
    patch_dit(dit)
    dit.source_mask_embedding = SourceMaskEmbedding(dit.dim, dit.patch_size)
    return dit


def load_dit(path: Path, device):
    model = build_dit()
    state = read_weights(path)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval().requires_grad_(False)
    # Wan's main DiT is BF16. The camera attention code casts to the dtype
    # of its own projections and manages the rotary coefficient tables.
    return model.to(device=device, dtype=DTYPE)


def load_vae(path: Path, device="cpu"):
    vae = WanVideoVAE().eval().requires_grad_(False)
    state = read_weights(path)
    if "model_state" in state or not all(k.startswith("model.") for k in state):
        state = vae.state_dict_converter().from_civitai(state)
    vae.load_state_dict(state, strict=True)
    return vae.to(device=device, dtype=DTYPE)
