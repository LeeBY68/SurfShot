#!/usr/bin/env python3
"""Download the upstream Vista4D source videos for the Quick Demo examples."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

ARCHIVE_URL = (
    "https://huggingface.co/datasets/Eyeline-Labs/Vista4D-Eval-Data/resolve/"
    "f084674c1acfc6b9316b1391b50472e76de32997/eval_data.tar"
)
ARCHIVE_SHA256 = "9cfdde322cad9d022d27648daae1b5052eae2dcbc676f39854cd2eb3acfe6e0d"
SAMPLES = Path(__file__).resolve().parents[1] / "configs" / "samples.json"


def extract_sources(archive_path, output):
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    with tarfile.open(archive_path, mode="r:") as archive:
        members = {member.name.removeprefix("./"): member for member in archive.getmembers()}
        for sample, info in samples.items():
            scene = info["scene"].split("_", 1)[0]
            member = members[f"recon_and_seg/{scene}/video.mp4"]
            if not member.isfile():
                raise ValueError(f"Expected a regular video file at {member.name}")
            target = output / sample / "source.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as stage:
                part = Path(stage) / target.name
                with archive.extractfile(member) as source, part.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                part.replace(target)
            print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("../assets"))
    parser.add_argument("--archive", type=Path, help="reuse a local copy of the official eval_data.tar")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.assets) as directory:
            archive_path = args.archive
            if archive_path is None:
                archive_path = Path(directory) / "eval_data.tar"
                print("Downloading the Vista4D evaluation archive (1.45 GB)", flush=True)
                with urlopen(ARCHIVE_URL, timeout=60) as response, archive_path.open("wb") as destination:
                    shutil.copyfileobj(response, destination, length=1024 * 1024)
            print("Verifying the Vista4D archive", flush=True)
            digest = hashlib.sha256()
            with archive_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != ARCHIVE_SHA256:
                raise ValueError("Vista4D archive checksum mismatch")
            extract_sources(archive_path, args.assets / "source-videos")
    except (OSError, ValueError, tarfile.TarError, KeyError) as error:
        parser.exit(1, f"Could not prepare source videos: {error}\n")


if __name__ == "__main__":
    main()
