"""Run all CPU checks for one immutable capture, optionally resuming.

Supports the 192-call fixed capture and three independent natural QA captures.
Uses only offline CPU containers. Run from the host of the private artifacts.
Choose --workers and --threads explicitly when sharing CPU resources.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from evidence import STEM, SHORT, read
from qa_summary import TASKS, validate, summarize

HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_files(trial, source):
    expected = {f"tail-layer-{i}.pt" for i in range(192)}
    files = set(p.name for p in (trial/source).glob("*.pt"))
    if files != expected:
        raise ValueError(f"{source}: need 192 captures, missing {len(expected-files)}, extra {len(files-expected)}")


def drive(root, timed, workers, threads, spot):
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    wd = root/"run"
    binary = digest(wd/"long_variant"/(STEM+".xpubin"))
    short = digest(wd/(SHORT+".xpubin"))
    plan = digest(wd/"p800_pv_config.hpp")
    if spot:
        meta = read(root/"untimed.json")
        assert meta["binary"] == binary
        validate(wd/"results/spot.json", binary, meta["board"])
        cases = [(name, "qa-audit-"+name) for name in sorted(TASKS)]
    else:
        meta = read(root/"fixed.json")["formal"]
        assert meta["k640"] == binary and meta["early_sha"] == short
        cases = [("", "live-tensors")]
    for _, source in cases:
        verify_files(wd, source)
    dest = wd/"audit_impl.py"
    if dest.exists():
        if digest(dest) != digest(HERE/"verify_stack.py"):
            raise ValueError("Verifier changed. Use the same verifier to resume or take a new capture.")
    else:
        shutil.copyfile(HERE/"verify_stack.py", dest)
    for series, source in cases:
        def check_rank(rank):
            tag = f"check-{series or 'live'}-{rank}-of-{workers}"
            log = wd/(tag+".log")
            cmd = ["bash", str(HERE/"lab.sh"), "cpu", str(wd), dest.name,
                   "--input", source, "--workers", str(workers), "--rank", str(rank),
                   "--threads", str(threads), "--first", "0", "--last", "192"]
            if series:
                cmd += ["--series", series]
            env = os.environ.copy()
            env["P800_TIMEOUT_SECONDS"] = env.get("P800_CPU_TIMEOUT", "28800")
            with log.open("ab") as stdout:
                print(tag, log, flush=True)
                subprocess.run(cmd, stdout=stdout, stderr=subprocess.STDOUT, env=env, check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(check_rank, range(workers)))
        prefix = series+"-" if series else ""
        output = root/("qa-"+series+".json" if series else "stack.json")
        files = [str(wd/f"{prefix}stack-{j}-of-{workers}.json") for j in range(workers)]
        subprocess.run([sys.executable, "-B", str(dest), "--merge", *files,
                        "--out", str(output)], check=True)
        result = read(output)
        assert (result["k640"],result["early"],result["plan"]) == (binary,short,plan)
        assert set(map(int,result["rows"])) == set(range(192))
        assert all(0 <= r["l2"] <= r["max_head_l2"] < .01 for r in result["rows"].values())
    if spot and timed:
        report = summarize(root, timed)
        (root/"qa_spot.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,help="replay_case directory containing run/")
    p.add_argument("--spot",action="store_true",help="validate three natural QA traces instead of a fixed capture")
    p.add_argument("--timed",type=Path,help="independent run/results/natural.json to match each QA record")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    if not (1 <= args.workers <= 192 and args.threads > 0) or (args.timed and not args.spot):
        p.error("positive worker/thread count required, --timed requires --spot")
    drive(args.root.resolve(strict=True),args.timed,args.workers,args.threads,args.spot)


if __name__ == "__main__":
    main()
