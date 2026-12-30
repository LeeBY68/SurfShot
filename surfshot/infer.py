"""One cached SurfShot sample, one CUDA device, 20 steps without CFG."""

import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from diffsynth.schedulers.flow_match import FlowMatchScheduler
from surfshot.assets import CONFIG, MODEL
from surfshot.cache import read
from surfshot.models import DTYPE, load_dit, load_vae
from surfshot.schedule import (
    GAMMA,
    SOURCE_SEED,
    SOURCE_SIGMA_RATIO,
    blend_noise,
    noisy_source,
    render_endpoint,
)


def denoise(model, cache, seed, device):
    def to(name, dtype=DTYPE):
        return cache[name].to(device=device, dtype=dtype)

    source = to("source_latent")
    iid_target = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to(
        device
    )
    iid_source = torch.randn(
        source.shape, generator=torch.Generator().manual_seed(SOURCE_SEED), dtype=torch.float32
    ).to(device)
    target = blend_noise(to("target_noise"), iid_target).to(DTYPE)
    target = render_endpoint(target, to("render_latent"), to("render_alpha"))
    source_noise = blend_noise(to("source_noise"), iid_source).to(DTYPE)
    condition = {"viewmats": to("viewmats", torch.float32), "mask_emb": to("mask_emb", torch.float32)}
    context, source_mask = to("context"), to("source_mask")
    schedule = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
    schedule.set_timesteps(20, shift=5.0)
    for index, timestep in enumerate(schedule.timesteps):
        sigma = SOURCE_SIGMA_RATIO * float(schedule.sigmas[index])
        source_input = noisy_source(source, source_noise, sigma)
        packed = torch.cat((target, source_input), dim=2)
        prediction = model(
            packed,
            timestep=timestep[None].to(device=device, dtype=DTYPE),
            cam_emb=condition,
            context=context,
            timestep_src=torch.tensor(sigma * 1000, device=device, dtype=DTYPE),
            source_mask=source_mask,
        )
        target = schedule.step(prediction[:, :, :13], timestep, target)
        print(f"denoise {index + 1}/20", flush=True)
    return target


@torch.inference_mode()
def run(cache_path: Path, dit_path: Path, vae_path: Path, output: Path, sample: str, seed: int):
    cfg = json.loads((CONFIG / "demo.json").read_text())
    frozen = {"model": MODEL, "width": 832, "height": 480, "frames": 49, "steps": 20, "gamma": GAMMA, "fps": 15}
    if cfg != frozen:
        raise ValueError("configuration differs from the SurfShot Quick Demo recipe")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The Quick Demo requires a BF16-capable CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    cache = read(cache_path)
    model = load_dit(dit_path, device)
    print(f"Loaded {MODEL} with strict key matching", flush=True)
    target = denoise(model, cache, seed, device)
    del model
    torch.cuda.empty_cache()
    vae = load_vae(vae_path, device)
    decoded = vae.decode(target.to(DTYPE), device=device, tiled=True, tile_size=(30, 52), tile_stride=(15, 26))[0]
    if not torch.isfinite(decoded).all():
        raise ValueError("Nonfinite decoded video")
    frames = ((decoded.permute(1, 2, 3, 0).float() + 1) * 127.5).clamp(0, 255)
    frames = frames.cpu().numpy().astype(np.uint8)
    if frames.shape != (49, 480, 832, 3):
        raise RuntimeError(f"unexpected decoded video shape {frames.shape}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".part.mp4")
    try:
        imageio.mimwrite(temp, frames, fps=15, quality=5)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    stats = dict(
        frozen,
        sample=sample,
        seed=seed,
        device=torch.cuda.get_device_name(device),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        elapsed_seconds=round(time.monotonic() - started, 3),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
