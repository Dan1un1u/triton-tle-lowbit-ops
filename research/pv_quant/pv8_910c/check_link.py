"""Check both live BF16 outputs, including guard paths, against both offline panels."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from run import HERE, REPLAY, REPORTS
from summarize import dispatch_id, model, panel
from verify import PIN, mount


def run_worker():
    import torch

    def tensor(path):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    def digest(t):
        assert tuple(t.shape) == (8192, 16, 128) and t.dtype == torch.bfloat16
        return hashlib.sha256(
            t.contiguous().view(torch.int16).numpy().tobytes()
        ).hexdigest()

    root = Path("/live")
    desc = json.loads((root / "c8-result.json").read_text())
    meta = model(desc)
    assert desc["shadow_only"] and meta["contexts"] == [16384, 24576, 32768]
    audit = {}
    for w in desc["pv_shadow"]:
        for case in w["checks"]:
            key = (w["rank"], case["layer"], case["context"])
            assert key not in audit
            audit[key] = case
    assert len(audit) == 288
    errors = []
    totals = {}
    pv = desc["pv"]
    mixed = "depth_policy" in pv
    branches = {"mid": meta["mid_binary"], "tail": meta["long_binary"]}
    if mixed:
        branches["three"] = pv["three_sha"]
    counts = {}
    for sub, code in branches.items():
        folder = Path("/" + sub)
        doc = json.loads((folder / "report.json").read_text())
        metadata = panel(doc)
        assert (
            metadata["full_queries"]
            and doc["config"]["center_sha256"]
            == pv["three_center" if sub == "three" else "center_sha256"]
            and doc["config"].get("prefix_sha256") == meta.get("prefix_sha256")
        )
        assert metadata["binaries"]["pv8"] == code
        for item in doc["records"]:
            r, l, c = item["rank"], item["layer"], item["context"]
            if dispatch_id(pv, l, c) != code:
                continue
            counts[sub] = counts.get(sub, 0) + 1
            expected = audit.pop((r, l, c))
            observed = tensor(folder / f"rows-{r}-{l}-{c}.pt")
            assert torch.equal(observed["indices"], torch.arange(8192))
            frozen = tensor(Path("/frozen-" + sub) / f"pv-r{r}" / f"rows-{l}-{c}.pt")[
                "bf"
            ]
            for kind, t in [
                ("frozen", frozen),
                ("candidate", observed["outputs"]["pv8"]),
            ]:
                if digest(t) != expected[kind + "_output_sha256"]:
                    errors.append([r, l, c, kind])
            totals[c] = totals.get(c, 0) + 1
    assert not audit and totals == {16384: 96, 24576: 96, 32768: 96}
    print(
        json.dumps(
            {
                "cases": totals,
                "selections": counts,
                "binary_map": branches,
                "elements_per_arm": 288 * 8192 * 16 * 128,
                "input_sha256": meta["input_sha256"],
                "prefix_sha256": meta.get("prefix_sha256"),
                "long_binary": meta["long_binary"],
                "mid_binary": meta["mid_binary"],
                "mismatches": errors,
            }
        ),
        flush=True,
    )
    assert not errors


def host():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paired", type=Path, help="PAIRED directory of the untimed natural check"
    )
    parser.add_argument("mid", type=Path, help="WORK from the 16K --panel replay")
    parser.add_argument("tail", type=Path, help="WORK from the 24/32K --panel replay")
    parser.add_argument(
        "--three",
        type=Path,
        help="Three-page replay from this same capture for mixed-depth checks",
    )
    args = parser.parse_args()

    def checked(path):
        resolved = path.resolve(strict=True)
        if REPORTS not in resolved.parents or not resolved.is_dir():
            parser.error("Expected a private C8 capture or replay directory")
        return resolved

    cmd = [
        "docker",
        "run",
        "--rm",
        "--runtime=runc",
        "--network",
        "none",
        "--pull=never",
        "--ipc=private",
        "-e",
        "OMP_NUM_THREADS=2",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        *mount(HERE, "/src"),
        *mount(checked(args.paired), "/live"),
    ]
    for key in ("mid", "tail", "three") if args.three else ("mid", "tail"):
        directory = checked(getattr(args, key) / REPLAY)
        original = checked(
            Path(json.loads((directory / "report.json").read_text())["config"]["panel"])
        )
        cmd += mount(directory, "/" + key) + mount(original, "/frozen-" + key)
    subprocess.run(
        [
            *cmd,
            "-w",
            "/src",
            "--entrypoint",
            "python3",
            PIN,
            "check_link.py",
            "--worker",
        ],
        check=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_worker()
    else:
        host()
