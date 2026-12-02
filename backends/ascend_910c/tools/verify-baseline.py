#!/usr/bin/env python3
"""Verify the pinned Qwen3-30B source pack and, optionally, a 910C deployment."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path


BASELINE = (Path(__file__).resolve().parents[1]
            / "baselines/qwen3-30b-20261202/baseline.json")


def sha256(stream):
    value = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(chunk)
    return value.hexdigest()


def verify_file(path, info, *, hash_content=True):
    if not path.is_file() or path.stat().st_size != info["bytes"]:
        raise ValueError(f"Missing file or size mismatch: {path}")
    if hash_content:
        with path.open("rb") as stream:
            if sha256(stream) != info["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path}")


def verify_archive(path, spec):
    verify_file(path, spec)
    expected = {row["path"]: row for row in spec["files"]}
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            info = expected.get(member.name)
            if not info or member.name in seen or not member.isfile() or member.size != info["bytes"]:
                raise ValueError(f"Unexpected archive member: {member.name}")
            with archive.extractfile(member) as stream:
                if sha256(stream) != info["sha256"]:
                    raise ValueError(f"Archive member mismatch: {member.name}")
            seen.add(member.name)
    if seen != expected.keys():
        raise ValueError("Runtime archive is missing listed files")
    print(f"Runtime archive verified: {len(seen)} files")


def verify_deployment(root, manifest):
    spec = manifest["runtime"]
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", spec["image"]], text=True
    ).strip()
    if image_id != spec["image_id"]:
        raise ValueError(f"Docker image ID mismatch for {spec['image']}: {image_id}")
    for info in manifest["runtime_archive"]["files"] + manifest["report_paths"]:
        verify_file(root / info["path"], info)
    for variant, checkpoint in manifest["checkpoints"].items():
        for info in checkpoint["files"]:
            path = root / "models" / variant / info["name"]
            verify_file(path, info, hash_content=path.suffix != ".safetensors")
    print("910C deployment verified: image, runtime files, reports and checkpoint metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="also check the deployed project directory")
    args = parser.parse_args()
    try:
        manifest = json.loads(BASELINE.read_text(encoding="utf-8"))
        archive = manifest["runtime_archive"]
        verify_archive(BASELINE.with_name(archive["name"]), archive)
        if args.project is not None:
            verify_deployment(args.project, manifest)
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{manifest['tag']} kernel source {manifest['kernel_source_commit']}")


if __name__ == "__main__":
    main()
