"""Run CPU references inside the pinned, network-disabled image on the 910C host."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from run import HERE, REPLAY, REPORTS

IMAGE = "local/flagos-qwen3-int8:ascend-flagtree-2507"
PIN = "sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a"


def mount(path, target, mode="ro"):
    source = path.resolve(strict=True)
    if ":" in str(source) or not source.is_dir():
        raise ValueError(source)
    return ["-v", f"{source}:{target}:{mode}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path, help="WORK from run.py")
    ap.add_argument("--threads", type=int, default=8, choices=range(1, 33))
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    ap.add_argument("--cpu-offset", type=int, default=0)
    ap.add_argument("--cpu-step", type=int, choices=(1, 2), default=1)
    ap.add_argument(
        "--guard",
        action="store_true",
        help="Verify the full four-layer protection policy using a --float-control panel.",
    )
    ap.add_argument("--outer-eight", action="store_true")
    ap.add_argument(
        "--pv-delta",
        action="store_true",
        help="CPU-only direct difference between the v3 INT8 and FP16 PV outputs",
    )
    args = ap.parse_args()
    if args.pv_delta and (args.guard or args.outer_eight):
        ap.error("--pv-delta checks all layers. Do not pass a guard option.")
    if args.outer_eight and not args.guard:
        ap.error("--outer-eight requires --guard")
    work = args.work.resolve(strict=True)
    if work.parent != REPORTS or not work.name.startswith("quant-attention-resume-pv-"):
        ap.error("Use the WORK directory from run.py")
    result = work / REPLAY
    doc = json.loads((result / "report.json").read_text())
    assert doc["completed"] and "pv8" in doc["sha256"]
    frozen = doc["config"].get("panel")
    if doc["config"].get("panel_trial") and not (args.guard and args.outer_eight):
        ap.error(
            "A scheduling panel contains the eight-layer policy. Use --guard --outer-eight."
        )
    if (args.guard or args.pv_delta) and (
        not frozen
        or not doc["config"].get("export_all")
        or "inner16" not in doc["sha256"]
        or doc["config"]["wide"] != doc["config"]["mid"]
    ):
        ap.error(
            "--guard and --pv-delta need an exported --float-control panel with unchanged QK scores"
        )
    expected = len(doc["config"]["contexts"]) * 96 if frozen else 2
    from run import digest

    assert doc["config"]["center_sha256"] == digest(HERE / "center_runtime.py")
    if doc["config"].get("thresholds"):
        import phase_pages

        cfg = doc["config"]
        assert cfg["advance_tiles"]
        phase_pages.validate(cfg)
        if "page_source" in cfg:
            assert cfg["page_source"] == digest(HERE / "phase_pages.py")
        assert cfg["threshold_source"] == digest(HERE / "phase_policy.py")
    if doc["config"].get("prefix_sha256"):
        assert doc["config"]["prefix_sha256"] == digest(HERE / "prefix_v.py")
    out = Path(tempfile.mkdtemp(dir=result, prefix="pytorch-"))
    image = subprocess.check_output(
        ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    if image != PIN:
        raise RuntimeError("The pinned CPU reference image is unavailable")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--runtime=runc",
        "--pull=never",
        "--network",
        "none",
        "--ipc=private",
        "-e",
        "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        "-e",
        f"OMP_NUM_THREADS={args.threads}",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        *mount(HERE, "/src"),
        *mount(result, "/data"),
        *mount(out, "/out", "rw"),
        "-w",
        "/src",
        "--entrypoint",
        "python3",
    ]
    if frozen:
        live = Path(frozen).resolve(strict=True)
        if REPORTS not in live.parents or not (live / "pv-r0").is_dir():
            raise ValueError(live)
        if len(doc["records"]) != expected or not all(
            t["bitwise"] for t in doc["records"]
        ):
            raise RuntimeError("The C8 replay failed to reproduce all cases")
        if any(
            (t["metrics"]["pv8"]["rejects"] or t["metrics"]["pv8"]["flag_diff"])
            and not t["metrics"]["pv8"].get("common_fallback_exact", False)
            for t in doc["records"]
        ):
            raise RuntimeError(
                "Missing fallback coverage: recapture with the current panel.py"
            )
        cmd += mount(live, "/live")
        script = [
            "full_reference.py",
            "/live",
            "--panel",
            "/data",
            "--out",
            "/out/rows",
            "--workers",
            str(args.workers),
            "--threads",
            str(args.threads),
            "--cpu-offset",
            str(args.cpu_offset),
            "--cpu-step",
            str(args.cpu_step),
        ]
        if not doc["config"].get("export_all"):
            script.append("--partial")
        if args.guard:
            script.append("--guard")
            if args.outer_eight:
                script.append("--outer-eight")
        path = "rows/all.json"
        if args.pv_delta:
            assert doc["config"]["advance_tiles"]
            script = ["pv_delta.py"]
            path = "paired.json"
    else:
        script = ["contract.py", "/data", "--out", "/out/check.json", "--all"]
        path = "check.json"
    print("CHECKS", out / path, flush=True)
    subprocess.run([*cmd, image, "-u", *script], check=True)
    data = json.loads((out / path).read_text())
    assert len(data) == expected
    print("PASSED", len(data), flush=True)


if __name__ == "__main__":
    main()
