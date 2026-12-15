"""Bind the staged K640 source, build, tail tests and model load."""
import hashlib
import json
from pathlib import Path
import sys

STEM = "p800_history_640_depth3"
FROZEN = "9c173181dcf7bf0170a0f73b77e68204ceeb4c900d0cb25433ddefbd245aec55"
SOURCE = Path(__file__).resolve().parents[2] / "src/lowbit_ops/backends/kunlun_p800/native"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(action):
    build = Path("k640-build.json")
    binary = digest(Path("long_variant") / (STEM + ".xpubin"))
    files = [SOURCE / (STEM + ".xpu"), *sorted(SOURCE.glob("*.hpp"))]
    hashes = {path.name: digest(path) for path in files}
    for name, expected in hashes.items():
        if digest(Path(name)) != expected:
            raise SystemExit(f"{name} differs from checkout. Prepare a fresh run after editing.")
    data = {"sources": hashes, "binary": binary}
    if action == "built":
        build.write_text(json.dumps(data, indent=2) + "\n")
        return
    frozen_sources = "5f01e0e107ce78e7c8071ad4062546d5d44f0cf6022ce3e8d05e7ef99e6976c0"
    source_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if not build.exists() and binary == FROZEN and source_id == frozen_sources:
        return
    if not build.exists() or json.loads(build.read_text()) != data:
        raise SystemExit("K640 build missing or stale. Run build_native.sh before timing.")
    if action == "before-tail":
        return
    results = json.loads(Path(STEM + ".json").read_text())
    for layer in ("144", "191"):
        row = results[layer]
        ref = row.get("pytorch", {})
        if not (row.get("passed") and row.get("verified_full_writes") and ref.get("checked_values") == 8192 * 32 * 128
                and 0 <= ref.get("l2", 1) < 0.01 and row.get("timing")
                and row["binary_sha256"] == {"control": FROZEN, STEM: binary}):
            raise SystemExit("Replay both tail inputs with the same build and PyTorch (omit --exact).")


if __name__ == "__main__":
    check(sys.argv[1])
