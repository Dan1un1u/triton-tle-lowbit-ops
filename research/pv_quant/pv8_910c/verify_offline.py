"""Validate archived measurements in a clean checkout without an accelerator.

Use Python 3.10+ and NumPy. This checks the published data and consistency
constraints, not the physical wall times or the unreleased model tensors.
No device execution, network, prompt, repository state or server is needed.
The supplementary suffix probe was cancelled before it acquired a device.
Its protocol tests run locally but no hardware results exist for that probe.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent

CHECKS = {
    "core": [
        "audit.py",
        "audit.py evidence_3",
        "diagnostics.py",
        "compare_depth.py",
        "mixed_audit.py --controls",
        "policy_audit.py",
        "policy_audit.py --file diagnostics/four/first_complete.json",
        "gate_audit.py",
        "boundary_audit.py",
    ],
    "diagnostics": [
        "response_audit.py length",
        "response_audit.py choice",
        "rounding_audit.py",
        "threshold_audit.py",
        "reduction_audit.py",
        "score_path_audit.py",
        "prefix_audit.py",
        "value_audit.py",
        "repair_stats.py",
        "repair_stats.py --graph diagnostics/repair/order.json",
        "repair_model_audit.py",
        "repair_model_audit.py --path diagnostics/repair/panel.json --paired",
        "native_audit.py long",
    ],
    "task": [
        "short_audit.py",
        "short_audit.py --out diagnostics/layerqa",
        "short_pairs.py",
        "record_audit.py",
        "record_repeat.py",
        "propagate_audit.py",
        "native_audit.py short",
        "native_audit.py lookup",
    ],
    "variants": [
        "score_audit.py",
        "value_model_audit.py",
        "page_audit.py",
        "repair_grid.py",
        "isolation_audit.py",
        "key_audit.py",
        "key_probe_audit.py",
        "joint_probe_audit.py",
        "both_audit.py",
        "calibrated_audit.py",
        "static_audit.py",
        "lookup_audit.py",
        "w8_compare.py",
        "fresh_audit.py",
        "answer_positions.py",
    ],
    "unit": [
        "-m unittest test_policy test_response test_short_qa test_records test_repair test_native test_controls test_isolation test_key_table test_calibrated_panel test_w8_compare test_fresh test_suffix",
    ],
}


def run(name, cmd, logs):
    start = monotonic()
    env = dict(os.environ)
    env.update(PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", *cmd.split()],
        cwd=HERE,
        env=env,
        capture_output=True,
    )
    if logs:
        (logs / (name + ".txt")).write_bytes(result.stdout + result.stderr)
    passed = result.returncode == 0
    print("PASS" if passed else "FAIL", name, f"{monotonic() - start:5.1f}s", cmd, flush=True)
    if not passed:
        print(result.stderr.decode("utf8", errors="replace")[-1600:])
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", action="append", choices=CHECKS)
    p.add_argument("--logs", type=Path, help="Optional new directory for full text outputs")
    args = p.parse_args()
    if args.logs:
        args.logs = args.logs.resolve()
        args.logs.mkdir(parents=True, exist_ok=False)
    calls = {
        f"{key}_{i:02}": cmd for key in (args.suite or CHECKS) for i, cmd in enumerate(CHECKS[key])
    }
    status = [run(name, cmd, args.logs) for name, cmd in calls.items()]
    print(f"{sum(status)}/{len(calls)} commands passed")
    if not all(status):
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks in all interpreters")
    main()
