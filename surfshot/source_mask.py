# Mask folding adapted from Vista4D for SurfShot.
import torch
from einops import rearrange
from torch import nn

CHANNELS = ("valid", "dynamic")
T_DOWN, S_DOWN = 4, 8


def fold_mask(m: torch.Tensor) -> torch.Tensor:
    """Fold the first frame four times to align with the causal VAE."""
    _, _, f, h, w = m.shape
    if (f - 1) % T_DOWN or h % S_DOWN or w % S_DOWN:
        raise ValueError(f"Expected 1+4k frames and spatial multiples of 8, received {tuple(m.shape)}")
    m = torch.cat((torch.repeat_interleave(m[:, :, 0:1], repeats=T_DOWN, dim=2), m[:, :, 1:]), dim=2)
    return rearrange(m, "b c (f sf) (h sh) (w sw) -> b (c sf sh sw) f h w", sf=T_DOWN, sh=S_DOWN, sw=S_DOWN)


class SourceMaskEmbedding(nn.Module):
    def __init__(self, dim: int, patch_size=(1, 2, 2), n_channels: int = len(CHANNELS)):
        super().__init__()
        self.in_channels = n_channels * T_DOWN * S_DOWN * S_DOWN
        self.proj = nn.Conv3d(self.in_channels, dim, kernel_size=tuple(patch_size), stride=tuple(patch_size), bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        x = self.proj(fold_mask(mask.to(self.proj.weight.dtype)))
        return rearrange(x, "b c f h w -> b (f h w) c").contiguous()
