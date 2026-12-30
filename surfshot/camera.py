# Grid and unprojection adapted from equilib for SurfShot.
"""Per-patch camera geometry and the parallel attention branch."""

from functools import lru_cache

import torch
from einops import einsum, rearrange, repeat
from torch import nn
from torch.nn import functional

from diffsynth.models.wan_video_dit import flash_attention
from thirdparty.prope.torch import PropeDotProductAttention

WIDTH, HEIGHT = 832, 480
PATCH_SIZE = 16
MAX_RELATIVE_DEPTH = 5.0
XI_PINHOLE = 0.0


def create_grid(
    height: int,
    width: int,
    batch: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:

    xs = torch.linspace(0, width - 1, width, dtype=dtype, device=device)
    ys = torch.linspace(0, height - 1, height, dtype=dtype, device=device)
    ys, xs = torch.meshgrid([ys, xs], indexing="ij")
    grid = torch.stack((xs, ys, torch.ones_like(xs)), dim=2)
    if batch is not None:
        grid = repeat(grid, "... -> b ...", b=batch)
    return grid


def ucm_unproject_grid(
    height: int,
    width: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    xi: float = XI_PINHOLE,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:

    grid = create_grid(height, width, dtype=dtype, device=device)
    x = (grid[..., 0] - cx) / fx
    y = (grid[..., 1] - cy) / fy

    r2 = x * x + y * y
    alpha = xi + torch.sqrt(1 + (1 - xi * xi) * r2)
    gamma = alpha / (1 + r2)
    return torch.stack([gamma * x, gamma * y, gamma - xi], dim=-1)


def intrinsics_on_grid(intrinsics: torch.Tensor, height: int, width: int):
    return (
        intrinsics[..., 0] * width / WIDTH,
        intrinsics[..., 1] * height / HEIGHT,
        intrinsics[..., 2] * width / WIDTH,
        intrinsics[..., 3] * height / HEIGHT,
    )


def constant_intrinsics(intrinsics: torch.Tensor | None):
    if intrinsics is None or not bool((intrinsics == intrinsics.reshape(-1, 4)[:1]).all()):
        return None
    return tuple(float(x) for x in intrinsics.reshape(-1, 4)[0].double().cpu())


@lru_cache(maxsize=256)
def _cached_camera_rays(
    height: int, width: int, device_str: str, fx: float, fy: float, cx: float, cy: float
) -> torch.Tensor:
    return ucm_unproject_grid(height, width, fx, fy, cx, cy, device=torch.device(device_str))


def camera_rays(intrinsics: torch.Tensor, height: int, width: int) -> torch.Tensor:
    fx, fy, cx, cy = (x.detach().cpu() for x in intrinsics_on_grid(intrinsics.double(), height, width))
    dev = str(intrinsics.device)
    B, T = intrinsics.shape[:2]
    if constant_intrinsics(intrinsics) is not None:
        return _cached_camera_rays(
            height, width, dev, float(fx[0, 0]), float(fy[0, 0]), float(cx[0, 0]), float(cy[0, 0])
        )
    out = [
        [
            _cached_camera_rays(height, width, dev, float(fx[b, t]), float(fy[b, t]), float(cx[b, t]), float(cy[b, t]))
            for t in range(T)
        ]
        for b in range(B)
    ]
    return torch.stack([torch.stack(r) for r in out])


def world_to_ray_mats(d_cam, c2w, distance, valid, scale):
    """Build a world-to-local transform anchored at each visible surface point."""
    B, T = c2w.shape[0], c2w.shape[1]
    if d_cam.dim() == 5:
        H, W = d_cam.shape[2:4]
    else:
        H, W, _ = d_cam.shape
        d_cam = repeat(d_cam, "h w c -> b t h w c", b=B, t=T)
    R_cam = c2w[..., :3, :3]  # [B,T,3,3]
    t_cam = c2w[..., :3, 3]  # [B,T,3]

    d_world = einsum(R_cam, d_cam, "b t i j, b t h w j -> b t h w i")
    cam_y = repeat(R_cam[..., :, 1], "b t c -> b t h w c", h=H, w=W)

    z_ray = functional.normalize(d_world, dim=-1, eps=1e-6)
    x_ray = functional.normalize(torch.cross(cam_y, z_ray, dim=-1), dim=-1, eps=1e-6)
    y_ray = functional.normalize(torch.cross(z_ray, x_ray, dim=-1), dim=-1, eps=1e-6)

    R_l2w = torch.stack([x_ray, y_ray, z_ray], dim=-1)  # [B,T,H,W,3,3]
    R_w2l = rearrange(R_l2w, "b t h w i j -> b t h w j i")

    t_cam_hw = repeat(t_cam, "b t c -> b t h w c", h=H, w=W)

    origin = t_cam_hw / scale.unsqueeze(-1)
    point = origin + distance.clamp(max=MAX_RELATIVE_DEPTH).unsqueeze(-1) * z_ray
    t_world = torch.where(valid.unsqueeze(-1), point, origin)
    t_w2l = -einsum(R_w2l, t_world, "b t h w i j, b t h w j -> b t h w i")

    raymats = torch.zeros(B, T, H, W, 4, 4, device=c2w.device, dtype=c2w.dtype)
    raymats[..., :3, :3] = R_w2l

    raymats[..., :3, 3] = t_w2l
    raymats[..., 3, 3] = 1.0

    raymats[torch.isnan(d_world).any(-1)] = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    return raymats


def valid_mask_channels(distance, valid, dynamic, sky):
    clipped = distance > MAX_RELATIVE_DEPTH
    sky = sky.bool() & ~valid
    return torch.stack([valid & ~clipped, valid & clipped, sky, ~valid & ~sky, dynamic.bool()], dim=-1).float()


def build_camera_condition(camera, *, intrinsics, depth, depth_valid, depth_dynamic, depth_sky, scene_scale):
    """Convert camera-Z depth to ray length in scene units, then flatten in frame-major order."""
    height, width = HEIGHT // PATCH_SIZE, WIDTH // PATCH_SIZE
    expected = (*camera.shape[:2], height, width)
    if any(x.shape != expected for x in (depth, depth_valid, depth_dynamic, depth_sky)):
        raise ValueError(f"Expected depth and masks of shape {expected}")
    if intrinsics.shape != (*camera.shape[:2], 4):
        raise ValueError(f"Expected four intrinsics for each camera, received {intrinsics.shape}")
    scale = scene_scale.to(camera).reshape(camera.shape[0], 1, 1, 1)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected a finite positive scene scale")
    rays = camera_rays(intrinsics.double(), height, width).to(camera)
    distance = depth.to(camera) / rays[..., 2].clamp_min(1e-6) / scale
    valid = depth_valid.bool()
    views = world_to_ray_mats(rays, camera, distance, valid, scale)
    mask = valid_mask_channels(distance, valid, depth_dynamic, depth_sky)
    return {"viewmats": views.flatten(1, 3), "mask_emb": mask.flatten(1, 3)}


class SurfShotCameraAttention(nn.Module):
    """Apply per-token camera transforms in float32 around lower-precision attention."""

    def __init__(self, dim, attn_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.q_proj = nn.Linear(dim, attn_dim)
        self.k_proj = nn.Linear(dim, attn_dim)
        self.v_proj = nn.Linear(dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, dim)
        self.prope_attn = PropeDotProductAttention(
            head_dim=self.head_dim,
            patches_x=WIDTH // PATCH_SIZE,
            patches_y=HEIGHT // PATCH_SIZE,
            image_width=WIDTH,
            image_height=HEIGHT,
            freq_base=100.0,
            freq_scale=1.0,
            precompute_coeffs=True,
        )
        self.mask_encoder = nn.Linear(5, dim, bias=False)

    def forward(self, x: torch.Tensor, cond: dict) -> torch.Tensor:
        B, T, _ = x.shape
        if cond["viewmats"].shape != (B, T, 4, 4) or cond["mask_emb"].shape != (B, T, 5):
            raise ValueError(f"Expected one camera transform and five mask values per token for {(B, T)}")
        x = x + self.mask_encoder(cond["mask_emb"].to(x.dtype))
        dt = x.dtype
        nh = self.num_heads
        q = self.q_proj(x).view(B, T, nh, self.head_dim)
        k = self.k_proj(x).view(B, T, nh, self.head_dim)
        v = self.v_proj(x).view(B, T, nh, self.head_dim)

        q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))
        self.prope_attn._precompute_and_cache_apply_fns(viewmats=cond["viewmats"], Ks=None)
        q = self.prope_attn._apply_to_q(q)
        k = self.prope_attn._apply_to_kv(k)
        v = self.prope_attn._apply_to_kv(v)
        fo = self.prope_attn._apply_to_o
        out = flash_attention(
            rearrange(q, "b h t d -> b t (h d)").to(dt),
            rearrange(k, "b h t d -> b t (h d)").to(dt),
            rearrange(v, "b h t d -> b t (h d)").to(dt),
            num_heads=nh,
        )
        out = fo(rearrange(out.float(), "b t (h d) -> b h t d", h=nh)).transpose(1, 2)  # [B, T, nh, d]

        return self.out_proj(out.reshape(B, T, -1).to(dt))


def patch_dit(dit):
    for block in dit.blocks:
        block.cam_self_attn = SurfShotCameraAttention(dit.dim, attn_dim=640, num_heads=20)
