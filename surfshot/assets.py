"""List or run one local, checksum-verified SurfShot example."""

import argparse
import hashlib
import json
import re
from pathlib import Path

MODEL = "SurfShot-14B"
VERSION = "quick-demo-v1-rc1"
CONFIG = Path(__file__).resolve().parents[1] / "configs"
DEFAULT = "zoom47-4"
DIT = "surfshot-14b.ckpt"
VAE = "Wan2.1_VAE.pth"
SAMPLE_FILES = {"sample.safetensors", "trajectory.json"}
PREVIEW_FILES = {"source.mp4", "reference.mp4", "projection.mp4"}


def load_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def verify(directory, spec, required, optional=()):
    if (spec.get("schema"), spec.get("version"), spec.get("model")) != ("surfshot-assets-v1", VERSION, MODEL):
        raise ValueError(f"Expected {VERSION} assets for {MODEL}")
    records = spec.get("files")
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError("Expected a list of file records")
    filenames = {r.get("filename") for r in records}
    if len(records) != len(filenames) or not required <= filenames <= required.union(optional):
        raise ValueError(f"Expected one record for each required file: {sorted(required)}")
    for record in records:
        path = directory / record["filename"]
        size, digest = record.get("bytes"), record.get("sha256")
        if (
            type(size) is not int
            or size <= 0
            or not isinstance(digest, str)
            or not re.fullmatch("[a-f0-9]{64}", digest)
        ):
            raise ValueError(f"Invalid size or SHA-256 for {path.name}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing local asset {path}")
        if path.stat().st_size != size:
            raise ValueError(f"Size mismatch for {path.name}, expected {size} bytes")
        actual = hashlib.sha256()
        with path.open("rb") as reader:
            for block in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                actual.update(block)
        if actual.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        print(f"Verified {path.name}", flush=True)


def verify_sample(directory, sample, info):
    manifest = load_json(directory / "manifest.json")
    if any(manifest.get(k) != v for k, v in {"sample": sample, **info}.items()):
        raise ValueError(f"Manifest does not match {sample}")
    verify(directory, manifest, SAMPLE_FILES, optional=PREVIEW_FILES)
    trajectory = load_json(directory / "trajectory.json")
    if trajectory.get("seed") != info["seed"] or any(
        len(trajectory.get(k, [])) != 49 for k in ("target_c2w", "target_K")
    ):
        raise ValueError(f"Expected the 49-frame trajectory for {sample}")


def main():
    samples = load_json(CONFIG / "samples.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list sample IDs, scenes and seeds")
    parser.add_argument(
        "--assets", type=Path, default=Path("assets"), help="local directory with weights/ and samples/"
    )
    parser.add_argument("--sample", choices=samples, default=DEFAULT, help=f"default: {DEFAULT}")
    parser.add_argument("--verify-only", action="store_true", help="verify files without running inference")
    parser.add_argument("--output", type=Path, help="destination MP4 (default: out/<sample>.mp4)")
    args = parser.parse_args()
    if args.list:
        for name, info in samples.items():
            print(f"{name:15} {info['seed']:5}  {info['scene']}")
        return
    target = args.output or Path("out") / f"{args.sample}.mp4"
    if target.suffix != ".mp4" or target.resolve().is_relative_to(args.assets.resolve()):
        parser.error("Use an .mp4 output outside the assets directory")
    weights = args.assets / "weights"
    directory = args.assets / "samples" / args.sample
    info = samples[args.sample]
    try:
        verify_sample(directory, args.sample, info)
        verify(weights, load_json(CONFIG / "assets.json"), {DIT, VAE})
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.verify_only:
        return
    from surfshot.infer import run

    run(directory / "sample.safetensors", weights / DIT, weights / VAE, target, args.sample, info["seed"])
    print(f"Saved {target} and {target.with_suffix('.json')}")


if __name__ == "__main__":
    main()
