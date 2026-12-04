"""Check the staged TianGai container and model identities before GPU use."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


def check_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"{path}: SHA-256 {actual}, expected {expected}")


def main():
    baseline, runtime, project = map(Path, sys.argv[1:])
    pins = json.loads((baseline / "runtime-lock.json").read_bytes())
    for name, digest in pins["assets"].items():
        check_hash(baseline / name, digest)
    for name in ("base_image", "device_probe_image"):
        digest = pins["runtime"][name]
        subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", digest], check=True)
    check_hash(runtime / "overlay.sha256", pins["runtime"]["overlay_manifest_sha256"])
    if not (runtime / "overlay/site/vllm").is_dir():
        raise SystemExit(f"vLLM overlay missing: {runtime}")
    for name, expected in pins["models"].items():
        model = project / "models" / name
        if len(list(model.glob("*.safetensors"))) != expected["shards"]:
            raise SystemExit(f"Unexpected checkpoint shard count: {model}")
        for file, digest in expected.items():
            if file != "shards":
                check_hash(model / file, digest)
    print("TianGai image, overlay manifest, model metadata and replay assets verified.")


if __name__ == "__main__":
    main()
