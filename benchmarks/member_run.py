"""Copied next to receipt.json by pipeline.py. No package install required."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def verify(tree, job):
    if job["mode"] not in ("baseline", "candidate"):
        raise ValueError("Unknown mode")
    if job["mode"] == "baseline" and job["staged"] != job["snapshot"]:
        raise ValueError("Frozen checkout does not match its snapshot")
    if "archive" in job:
        # MUSA supports an archive transfer without .git. Reject stray imports.
        present = {str(f.relative_to(tree).as_posix()) for f in tree.rglob("*")
                   if ".git" not in f.relative_to(tree).parts and (f.is_file() or f.is_symlink())}
        expected = job["archive"]
        if present != set(expected):
            raise ValueError("Incomplete or contaminated archive: " + str(sorted(present ^ set(expected))[:4]))
        for name, sha in expected.items():
            f = tree / name
            if f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
                raise ValueError("Stale source: " + name)
    else:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=tree, text=True).strip()
        if (not (tree / ".git").exists() or git("rev-parse", "HEAD") != job["staged"]
                or git("status", "--porcelain", "--untracked-files=all")):
            raise ValueError("Not the clean staged checkout. Edit and commit upstream, then stage again.")


def card_uuid(bdf, table, listing):
    """Join Linux device -> PCI bus address -> management index -> runtime UUID."""
    indices = [row[1] for row in map(str.split, table.splitlines()) if len(row) >= 7
               and row[2] == "P800" and row[6].lower().lstrip("0") == bdf.lower().lstrip("0")]
    if len(indices) != 1 or not indices[0].isdigit():
        raise ValueError("Cannot identify a single P800 at " + bdf)
    values = re.findall(r"^XPU " + indices[0] + r": .*UUID: ([^)\s]+)\)", listing, re.M)
    if len(values) != 1:
        raise ValueError("Ambiguous xpu-smi -L result")
    return values[0]


def select_device(env):
    device = Path(env["P800_DEVICE"]).resolve(strict=True)
    if not device.is_char_device() or not re.fullmatch("xpu[0-9]+", device.name):
        raise ValueError("Choose one idle /dev/xpuN")
    pci = (Path("/sys/class/kunlun") / device.name / "device").resolve(strict=True).name
    uuid = card_uuid(pci, subprocess.check_output(["xpu-smi"], text=True),
                     subprocess.check_output(["xpu-smi", "-L"], text=True))
    if env.get("P800_UUID", uuid) != uuid:
        raise ValueError("P800_UUID disagrees with the PCI address of P800_DEVICE")
    env["P800_UUID"] = uuid


def check_history(tree, job, env, *, planning=False):
    """Catch reusing a sealed R44 scratch tree after an edit to the generator."""
    script = (tree / job["launcher"]).read_text(encoding="utf8")
    variants = re.findall(r"^h=([a-z0-9-]+)$", script, re.M)
    if not variants or variants[-1] != job.get("variant", variants[0]):
        raise ValueError("R44 launcher and receipt disagree")
    name = variants[-1]
    built = Path(env["PV_SCRATCH"]) / "kernels" / name
    if not built.is_absolute():
        raise ValueError("Use an absolute PV_SCRATCH")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "check"
        subprocess.run(["bash", "backends/mthreads_s5000/tools/history.sh", "prepare", str(work)],
                       cwd=tree, env=env, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-B", "research/s5000_pv/generate.py", str(work), name],
                       cwd=tree, env=env, check=True)
        if planning:
            return
        manifest = json.loads((built / "build.json").read_bytes())
        files = [work / "w8a8.mu", *work.glob("*.hpp")]
        expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        expected["candidate.so"] = hashlib.sha256((built / "candidate.so").read_bytes()).hexdigest()
        if manifest != expected or any((built / p.name).read_bytes() != p.read_bytes() for p in files):
            raise ValueError("Wrong R44 build. Use fresh PV_SCRATCH and start with build.")
    print("R44 history", name, expected["candidate.so"], flush=True)
    return name


def dev64(tree, job, env, name):
    """Run the same 64 development items in an independent engine on A or B."""
    scratch = Path(env["PV_SCRATCH"])
    inputs = Path(env["PV_INPUTS"])
    root = Path(env["FLAGOS_S5000_ROOT"])
    gpu, prefix = env["GPU"], env["PV_RUN"]
    if (not all(p.is_absolute() and p.is_dir() for p in (root, inputs, scratch))
            or not re.fullmatch("[0-7]", gpu) or not re.fullmatch("[a-z0-9][a-z0-9-]{1,22}", prefix)):
        raise ValueError("Check GPU, PV_RUN and the absolute paths in GUIDE.md")
    report = root / "reports" / (prefix + "-dev64")
    if report.exists() or (scratch / "verified-dev64.json").exists():
        raise ValueError("Use a fresh run for dev64")
    pv = tree / "research/s5000_pv"
    script = (tree / job["launcher"]).read_text(encoding="utf8")
    guard, = re.findall(r"^g=([a-z0-9-]+)$", script, re.M)
    writer, = re.findall(r"^writer=([a-z0-9-]+)$", script, re.M)
    op_path = scratch / "op.json"
    op = json.loads(op_path.read_bytes())
    reference = json.loads((scratch / "op-output.json").read_bytes())
    if (reference["timing_sha256"] != hashlib.sha256(op_path.read_bytes()).hexdigest()
            or not (scratch / "ir.json").is_file()):
        raise ValueError("Complete ir, op and reference in this scratch before dev64")
    if str(op["gpu"]) != gpu or op["proof"]["variant"] != name or op["guard"]["variant"] != guard:
        raise ValueError("Repeat op with this variant on the same card")
    env = {k: v for k, v in env.items() if not k.startswith("S5000_")}
    env.update(S5000_ATTENTION_FROM=str(scratch / "kernels" / name),
               S5000_GUARD_FROM=str(scratch / "kernels" / guard),
               S5000_WRITER_FROM=str(scratch / "writer" / writer))
    table = subprocess.check_output(["mthreads-gmi", "-i", gpu, "-cf"], text=True)
    if not re.search(r"^" + gpu + r"\s+MTT S5000.*\|0%\s+0MiB\b", table, re.M):
        raise ValueError("Refusing to use a busy or unknown device")
    subprocess.run([sys.executable, "-B", pv / "launch.py", report.name, gpu, "w8a8", inputs,
                    "--warmup", "4", "--count", "64", "--first", "0", "--adaptive",
                    "--protect", "4", "14", "45"], cwd=tree, env=env, check=True)
    if (report / "exit-status").read_text().strip() != "0":
        raise ValueError("Incomplete dev64 engine")
    data = report / "requests.jsonl"
    with data.open(encoding="utf8") as f:
        head, *records, end = map(json.loads, f)
    rows = records[4:]
    keys = (pv / "request_ids.txt").read_text().splitlines()[:64]
    if (head["warmup"] != 4 or head["first"] != 0 or head["count"] != 64 or not end["completed"]
            or [r["index"] for r in rows] != list(range(64))
            or [r["input_hash"] for r in rows] != keys or any(r["mode"] != "candidate" for r in rows)):
        raise ValueError("Not the fixed 64 development items")
    groups = {d: [r for r in rows if r["domain"] == d] for d in ("hotpot", "squad", "lookup")}
    if [len(g) for g in groups.values()] != [32, 16, 16]:
        raise ValueError("Wrong development task mix")
    em = sum(sum(r["correct"] for r in g) / len(g) for g in groups.values()) / 3
    f1 = sum(sum(r["token_f1"] for r in groups[d]) / len(groups[d]) for d in ("hotpot", "squad")) / 2
    fields = sum(r["fields"] for r in groups["lookup"]) / 16
    subprocess.run([sys.executable, "-B", pv / "proof_chain.py", scratch / "op.json",
                    scratch / "verified-dev64.json", data, "--ir", scratch / "ir.json"],
                   cwd=tree, env=env, check=True)
    print(f"DEV64 only | macro EM {em:.2%} | QA F1 {f1:.2%} | fields {fields:.2%}")


def command(job, args):
    candidate = job["mode"] == "candidate"
    chip, launcher = job["chip"], job["launcher"]
    if not args:
        raise ValueError("See GUIDE.md for arguments or use --check")
    if chip == "ascend_910c":
        if args[0] != "pack" or any(a.startswith("--") and "--candidate".startswith(a) for a in args):
            raise ValueError("Use pack OUTPUT. The receipt selects the mode.")
        auto = ["--candidate"] if candidate and job["track"] == "moe" else []
        return [sys.executable, "-B", launcher, *auto, *args[1:]]
    if chip == "tiangai150":
        if args[0] != "test":
            raise ValueError("Use test [owner options]. The receipt selects the mode.")
        return ["bash", launcher, "develop" if candidate else "reproduce", *args[1:]]
    if chip == "kunlun_p800" and args[0] == "tail":
        return ["bash", str(Path(launcher).with_name("tail.sh")), *args[1:]]
    if chip in ("kunlun_p800", "mthreads_s5000"):
        return ["bash", launcher, *args]
    raise ValueError("Unsupported member workflow")


def main(home, args):
    job = json.loads((home / "receipt.json").read_bytes())
    tree = home / "src"
    verify(tree, job)
    print(job["chip"], job["track"], job["mode"], job["staged"], job.get("variant", ""), flush=True)
    if args == ["--check"]:
        return 0
    cmd = command(job, args)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE", "PYTHONHOME"):
        env.pop(key, None)
    if job["chip"] == "mthreads_s5000":
        # Reject a bad candidate before spending minutes compiling controls.
        name = check_history(tree, job, env, planning=args[0] == "build")
        if args == ["dev64"]:
            dev64(tree, job, env, name)
            return 0
        if args == ["--check-build"]:
            return 0
    if job["chip"] == "kunlun_p800" and args[0] != "prepare":
        select_device(env)
    return subprocess.call(cmd, cwd=tree, env=env)


if __name__ == "__main__":
    try:
        sys.exit(main(Path(__file__).resolve().parent, sys.argv[1:]))
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
