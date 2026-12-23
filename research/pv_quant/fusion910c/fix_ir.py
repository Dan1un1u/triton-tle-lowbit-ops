"""Read compiler bitcode for our six C8 builds. No model, trace, or NPU is mounted."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from panel import REPLAY, digest
from shared_fix import CASES, NAMES, NEW_KERNEL

IMAGE = "local/flagos-qwen3-int8:ascend-flagtree-2507"
ID = "sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a"
POWER = {0x3C800000: 64, 0x3B000000: 512}
DIS = """set -eo pipefail
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bisheng -cc1 -triple hiipu64-hisilicon-cce -x ir -emit-llvm -o - /probe.bc
"""


def settings(ir):
    """Count static calls in a single compiled function, not device cycles."""
    (block,) = re.findall(
        r"^define [^\n]*?@_mlir_ciface_flagos_paged_pv_mix\([^\n]*\) [^\n]*\{(.*?)^\}",
        ir,
        re.M | re.S,
    )
    return [
        POWER[int(i)]
        for i in re.findall(
            r"call void @llvm\.hivm\.SET\.QUANT\.PRE\(i64 (\d+)\)", block
        )
    ]


def audit(rows):
    assert set(rows) == set(CASES)
    assert rows["limit68"]["object"] == NEW_KERNEL
    for stock, setup, reuse in (CASES[:3], CASES[3:]):
        a, b, c = [rows[x] for x in (stock, setup, reuse)]
        assert a["calls"] == [64, 512, 64] and b["calls"] == [512] * 3
        assert c["calls"] == [512]
        assert b["aiv"] == c["aiv"] != a["aiv"]
        assert a["schedule"] == b["schedule"] == c["schedule"]
        assert len({q["aic"] for q in (a, b, c)}) == 3
    for i, j in zip(CASES[:3], CASES[3:]):
        a, b = rows[i], rows[j]
        assert a["aic"] == b["aic"] and a["cube_bc"] == b["cube_bc"]
        assert a["aiv"] != b["aiv"] and a["schedule"] != b["schedule"]


def inspect(root):
    cfg = json.loads((root / REPLAY / "input/sweep.json").read_bytes())
    assert (
        subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], text=True
        ).strip()
        == ID
    )
    checks, cached = {}, {}
    for i, k in enumerate(CASES):
        v = cfg["variants"][f"var{i}"]
        assert v["name"] == NAMES[i]
        assert re.fullmatch(r"quant-attention-resume-pv-[A-Za-z0-9_-]+", v["root"])
        p = root.parent / v["root"] / "c8-paged-int8-pv-build-v12"
        assert digest(p / "paged-int8-pv.o") == v["sha"]
        bc = p / "paged-cube.bc"
        assert not bc.is_symlink() and bc.resolve() == bc
        key = digest(bc)
        if key not in cached:
            ir = subprocess.check_output(
                [
                    "docker",
                    "run",
                    "--runtime=runc",
                    "--rm",
                    "--pull=never",
                    "--cpus",
                    "1",
                    "--network",
                    "none",
                    "-v",
                    str(bc) + ":/probe.bc:ro",
                    "--entrypoint",
                    "/bin/bash",
                    IMAGE,
                    "-c",
                    DIS,
                ],
                text=True,
                timeout=60,
            )
            cached[key] = settings(ir)
        checks[k] = dict(
            object=v["sha"],
            cube_bc=key,
            calls=cached[key],
            aic=digest(p / "paged-int8-pv.mix_aic.o"),
            aiv=digest(p / "paged-int8-pv.mix_aiv.o"),
            schedule=digest(p / "paged-int8-pv.mlir"),
        )
    audit(checks)
    return checks


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args()
    result = inspect(args.path.resolve(strict=True))
    args.save.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print({k: r["calls"] for k, r in result.items()})
