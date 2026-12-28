"""Bind the current worker, three XPU binaries, tail inputs and model launches."""
import hashlib
import json
import os
from pathlib import Path
import sys

STEM = "p800_history_640_depth3"
SHORT = "p800_critical_early_kv"
SAMPLE = "px_sample_pipe"
FROZEN = "9c173181dcf7bf0170a0f73b77e68204ceeb4c900d0cb25433ddefbd245aec55"
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src/lowbit_ops"
BACKEND = SRC / "backends/kunlun_p800"
LONG = {"24576": 96, "32768": 96}
ENTRY = "split-decode-query-scales-fused"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stage_hashes():
    native = BACKEND / "native"
    worker = SRC / "integrations/vllm/kunlun_p800"
    pairs = [(src, Path(src.name)) for folder in (native, BACKEND / "prefill", worker, HERE / "harness")
             for src in sorted(folder.iterdir()) if src.suffix in (".xpu", ".py", ".hpp")]
    pairs += [(p, Path("shared/backends/kunlun_p800") / p.name)
              for p in sorted(BACKEND.iterdir()) if p.suffix in (".py", ".xpu")]
    for source, directory in ((HERE / "harness/official", "official"), (HERE / "evaluation", "evaluation")):
        pairs += [(p, Path(directory) / p.name) for p in sorted(source.iterdir())
                  if p.suffix in (".py", ".sha256")]
    abi = BACKEND / "replay_abi"
    pairs += [(p, Path("shared") / p.relative_to(abi))
              for p in sorted(abi.rglob("*")) if p.suffix in (".py", ".xpu")]
    records = {}
    for src, target in pairs:
        sig = digest(src)
        require(target.is_file() and digest(target) == sig, f"Stale {target}. Prepare a fresh run.")
        records[target.as_posix()] = sig
    return records


def verify_tail(results, binary, uuid):
    require(bool(uuid), "P800_UUID is required")
    for index in ("144", "191"):
        row = results[index]
        ref = row.get("pytorch", {})
        require(row.get("device_uuid") == uuid, f"Different device for tail {index}")
        require(row.get("passed") and row.get("finite") and row.get("verified_full_writes")
                and row.get("independently_checked_guard") and row.get("context") == 32768
                and ref.get("checked_values") == row.get("output_elements") == 8192 * 32 * 128
                and 0 <= ref.get("l2", 1) < 0.01 and row.get("timing")
                and row.get("binary_sha256") == {"control": FROZEN, STEM: binary},
                f"Invalid tail {index}. Rebuild and run tail.sh timing on this board.")


def verify_sample(row, binary):
    audit = row["audit"]
    require(audit["graph_replays"] == 127 and audit["portable_prefill_dispatch"]["prefill_native_int8_qk"] == 192,
            "Wrong Decode graph count or INT8 QK coverage")
    require(row["long_mixed_launches"] == LONG
            and row["long_history_binaries"] == dict.fromkeys(LONG, STEM)
            and row["long_history_sha256"] == dict.fromkeys(LONG, binary),
            "Long Attention executable or launch count mismatch")
    require(row["early_kv_launches"] == row["direct_query_native_launches"] == {"8192": 48, "16384": 48},
            "Early Attention or sampling route not active")


def check(action):
    proof = Path("k640-build.json")
    binary = digest(Path("long_variant") / (STEM + ".xpubin"))
    require(not Path(STEM + ".xpubin").exists(), "Unexpected control binary in model directory")
    require(binary != FROZEN, "The legacy K640 is a diagnostic control only")
    data = dict(sources=stage_hashes(), binary=binary, early=digest(Path(SHORT + ".xpubin")),
                sampler=digest(Path(SAMPLE + ".xpubin")))
    if action == "built":
        with proof.open("x") as f:
            json.dump(data, f, indent=2)
        return
    require(proof.is_file() and json.loads(proof.read_bytes()) == data, "Stale build. Prepare a new directory.")
    if action == "before-tail":
        return
    uuid = os.environ.get("P800_UUID")
    verify_tail(json.loads(Path(STEM + ".json").read_bytes()), binary, uuid)
    if action == "after-model":
        report = json.loads((Path("results") / (ENTRY + ".json")).read_bytes())
        require(report["device_uuid"] == uuid and report["samples"], "Model and tail must use the same physical card")
        for row in report["samples"]:
            verify_sample(row, binary)


if __name__ == "__main__":
    try:
        check(sys.argv[1])
    except (ValueError, KeyError, OSError) as err:
        raise SystemExit(str(err)) from err
