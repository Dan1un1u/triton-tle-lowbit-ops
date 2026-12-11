"""Verify the measured P800 image, toolchain, and inputs used by this replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[2] / "baselines/kunlun_p800/qwen3-30b-20261211"


def verify_file(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify_environment(baseline, image_id, flagtree, *, tail_fixtures=None, model_config=None, precision=None):
    environment = json.loads((baseline / "baseline.json").read_text(encoding="utf-8"))["environment"]
    if image_id != environment["container_image"]:
        raise ValueError(f"Image {image_id} differs from the P800 replay image {environment['container_image']}")
    roots = {"flagtree": flagtree, "tail-fixtures": tail_fixtures}
    for line in (baseline / environment["shared_assets_manifest"]).read_text(encoding="utf-8").splitlines():
        digest, filename = line.split(maxsplit=1)
        group, _, relative = filename.partition("/")
        root = roots[group]
        if root is not None:
            verify_file(root / relative, digest)
    if model_config is not None:
        verify_file(model_config, environment["model_config_sha256"][precision])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--flagtree-dir", type=Path, required=True)
    parser.add_argument("--tail-fixtures", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--precision", choices=("bf16", "w8a8"))
    args = parser.parse_args()
    if (args.model_config is None) != (args.precision is None):
        parser.error("--model-config and --precision must be specified together")
    try:
        verify_environment(BASELINE, args.image_id, args.flagtree_dir, tail_fixtures=args.tail_fixtures,
                           model_config=args.model_config, precision=args.precision)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print("P800 image and required shared assets verified")


if __name__ == "__main__":
    main()
