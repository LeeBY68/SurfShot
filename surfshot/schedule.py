"""Noise mixing and the coverage-weighted render endpoint."""

import torch

GAMMA = 0.75
RENDER_SIGMA = 0.1
SOURCE_SIGMA_RATIO = 0.1
SOURCE_SEED = 1


def blend_noise(warped: torch.Tensor, iid: torch.Tensor) -> torch.Tensor:
    g = torch.as_tensor(GAMMA, dtype=torch.float32, device=warped.device)
    w, n = warped.float(), iid.float()
    return (g * n + (1 - g) * w) / torch.sqrt(g * g + (1 - g) * (1 - g))


def render_endpoint(eps, render, alpha):
    # Scale the render before applying fractional coverage to preserve BF16 rounding.
    a = alpha.to(eps.dtype)
    r = (1 - RENDER_SIGMA) * render.to(eps.dtype)
    return (a * r + (1 - (1 - RENDER_SIGMA) * a) * eps).to(eps.dtype)


def noisy_source(x0_src: torch.Tensor, eps_src: torch.Tensor, sigma_s: float) -> torch.Tensor:
    if sigma_s == 0:
        return x0_src
    return ((1 - sigma_s) * x0_src.float() + sigma_s * eps_src.float()).to(x0_src.dtype)
