"""Select and stage Qwen3 W8A8 pipelines from local Git objects. No accelerator or network."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import pipeline_workspace as workspace
from lowbit_ops.pipelines import prefill_steps

RECIPES = ROOT / "recipes/qwen3_30b_a3b"
TRACKS = ("attention", "moe")
PATHS = ("guide", "launcher", "edit", "evidence")
PIN = re.compile("[0-9a-f]{40}")
REF = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]*")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_ref(value):
    return (isinstance(value, str) and REF.fullmatch(value) and ".." not in value
            and "//" not in value and not value.endswith("/"))


def validate(profile):
    if profile == {"status": "in_progress"}:
        return
    status = profile["status"]
    require(status in {"main", "handoff", "research", "integrated"}, "unknown release status")
    require(profile["version"] and profile["note"], "missing version or guidance")
    ref = profile["ref"]
    require(valid_ref(ref) and ref.startswith(("heads/", "tags/")), "invalid upstream ref")
    if status == "integrated":
        require(PIN.fullmatch(profile["origin_commit"]), "need an original release commit")

    for item in [profile, *profile.get("dependencies", [])]:
        require(PIN.fullmatch(item["commit"]), "need a full commit ID")
        if "tag" in item:
            require(valid_ref(item["tag"]), "invalid prerequisite tag")
    for key in PATHS:
        name = profile[key]
        path = PurePosixPath(name)
        require(not path.is_absolute() and path.parts and ".." not in path.parts
                and ":" not in name and "\\" not in name and name == str(path), f"unsafe {key}")


def profiles(config):
    require(config["family"] in ("gpu", "npu") and config["tp"] in (1, 2), "invalid chip")
    if "member_guide" in config:
        guide = config["member_guide"]
        require(valid_ref(guide) and guide.startswith("docs/workspaces/") and
                (ROOT / guide).is_file(), "missing member workflow guide")
    steps = prefill_steps(32768, config["layer_chunk"], 8192)
    require([kv for x in steps for kv in x.attention_kv_lengths] == [8192, 16384, 24576, 32768],
            "expected four 8K attention blocks")
    for track in TRACKS:
        entry = config[track]
        if "use" in entry:
            require(track == "moe" and entry["use"] == "attention" and set(entry) == {"use", "edit"},
                    "only a joint release can reuse the attention checkout")
            entry = dict(config["attention"], edit=entry["edit"])
        if entry.get("status") == "integrated":
            marker = entry["import_marker"]
            require(marker == entry["evidence"] and valid_ref(marker), "invalid import marker")
            intro = git("log", "-1", "--format=%H", "--diff-filter=A", "HEAD", "--", marker)
            require(intro, "missing import history for " + marker)
            entry = dict(entry, commit=intro)
        validate(entry)
        yield track, entry


def catalog():
    configs = {p.stem: read(p) for p in sorted((RECIPES / "pipelines").glob("*.json"))}
    baseline = read(ROOT / "baselines/qwen3_30b_w8a8.json")
    recipe = read(RECIPES / "w8a8.json")
    require(recipe["model"] == baseline["model"] and recipe["precision"] == "W8A8", "wrong model")
    require(configs.keys() == baseline["platforms"].keys(), "missing or unknown platform")
    require(set(recipe["operators"]) == {"attention", "gemm", "softmax", "rmsnorm", "swiglu"},
            "expected five operators")
    for op in recipe["operators"]:
        for family in ("gpu", "npu"):
            target = ROOT / "src/lowbit_ops/ops" / op / (family + ".py")
            require(target.is_file(), f"missing {op}/{family} entry")
    for chip, c in configs.items():
        for _, entry in profiles(c):
            if entry["status"] != "in_progress":
                file = workspace.editable(chip, c, entry)
                require((ROOT / file).is_file(), f"missing editable source {file}")
        for folder in ("backends", "integrations/vllm"):
            require((ROOT/"src/lowbit_ops"/folder/chip).is_dir(), f"missing {folder}/{chip}")
    return configs


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *map(str, args)], cwd=cwd, text=True,
                                   encoding="utf8", stderr=subprocess.PIPE).strip()


def verify(entry):
    rev = entry["commit"]
    # Only inspect Git objects. A fork's default remote need not be the upstream.
    for item in [entry, *entry.get("dependencies", [])]:
        obj = item["commit"]
        tag = item.get("tag")
        if item.get("ref", "").startswith("tags/"):
            tag = item["ref"][5:]
        try:
            require(git("rev-parse", "--verify", obj+"^{commit}") == obj, "invalid commit")
            if tag:
                require(git("rev-parse", "--verify", "refs/tags/"+tag+"^{commit}") == obj,
                        f"tag {tag} does not match {obj}")
        except subprocess.CalledProcessError:
            hint = "fetch full history of refs/"+entry["ref"]+" from upstream"
            if tag:
                hint = "fetch tag "+tag+" from upstream"
            raise ValueError(f"missing {obj}, {hint}") from None
    files = git("ls-tree", "-r", "--name-only", rev, "--", *(entry[k] for k in PATHS))
    for key in PATHS:
        require(entry[key] in files.splitlines(), f"{rev[:12]} missing {entry[key]}")
    if "workspace" in entry:
        runtime = entry["workspace"]["runtime"]
        names = git("ls-tree", "-r", "--name-only", runtime, "--",
                    entry["launcher"], entry["edit"]).splitlines()
        for key in ("launcher", "edit"):
            require(entry[key] in names, f"runtime {runtime[:12]} missing {entry[key]}")


def prepare(entry, dest, branch):
    validate(entry)
    require(entry["status"] != "in_progress", "MoE in progress, no promoted checkout")
    dest = dest.absolute()
    require(not dest.exists() and not dest.is_symlink(), "select a new directory")
    require(not dest.resolve().is_relative_to(ROOT), "choose a sibling outside the project")
    verify(entry)
    flags = ["--detach"]
    if branch is not None:
        require(valid_ref(branch) and branch.startswith(("backend/", "research/", "op/", "runtime/")),
                "choose a new personal branch under backend/, research/, op/ or runtime/")
        flags = ["--no-track", "-b", branch]
    git("-c", "core.autocrlf=false", "worktree", "add", *flags, dest, entry["commit"])
    require(git("rev-parse", "HEAD", cwd=dest) == entry["commit"], "unexpected checkout")
    print(f"worktree  {dest}")
    print(f"guide     {dest / entry['guide']}")


def is_ancestor(older, newer):
    proc = subprocess.run(["git", "merge-base", "--is-ancestor", older, newer], cwd=ROOT,
                          stderr=subprocess.PIPE, text=True)
    if proc.returncode not in (0, 1):
        raise ValueError(proc.stderr.strip())
    return proc.returncode == 0


def review_range(base, head, configs):
    """Check provenance, not an arbitrary line-count threshold or forced daily sync."""
    base, head = (git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
                  for ref in (base, head))
    fork = git("merge-base", base, head)
    print(f"base={base[:12]} candidate={head[:12]} common={fork[:12]}")
    print(git("diff", "--shortstat", fork, head))
    seen = set()
    for chip, config in configs.items():
        for track, profile in profiles(config):
            commit = profile.get("origin_commit", profile.get("commit"))
            if not commit or commit in seen or profile["status"] == "main":
                continue
            seen.add(commit)
            if profile["status"] == "integrated":
                # A fork without the private experiment still checks all published releases.
                if subprocess.run(["git", "cat-file", "-e", commit+"^{commit}"], cwd=ROOT,
                                  stderr=subprocess.DEVNULL).returncode:
                    continue
            if not is_ancestor(commit, base) and is_ancestor(commit, head):
                raise ValueError(
                    f"proposed history includes the {chip}/{track} snapshot {commit[:12]}. "
                    "Keep the original branch, port the delta to a branch from main. "
                    "See CONTRIBUTING.md."
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    pr = sub.add_parser("pr", help="detect accidental merges of standalone research histories")
    pr.add_argument("--base", required=True, help="target branch or SHA")
    pr.add_argument("--head", default="HEAD", help="candidate branch or SHA")
    check = sub.add_parser("check")
    check.add_argument("--git", action="store_true", help="verify tracked releases in full history")
    for action in ("show", "prepare", "stage"):
        cmd = sub.add_parser(action)
        cmd.add_argument("chip")
        cmd.add_argument("track", choices=TRACKS)
        if action in {"prepare", "stage"}:
            cmd.add_argument("dest", type=Path)
        if action == "stage":
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--baseline", action="store_true", help="restore measured code without edits")
            group.add_argument("--develop", action="store_true", help="stage the current development entry")
            cmd.add_argument("--variant", help="S5000 --develop only: crestfront, front, crest or a full FP8 history name")
        if action == "prepare":
            cmd.add_argument("--branch", help="new development branch, otherwise detached")
    args = parser.parse_args()
    configs = catalog()
    if args.action == "pr":
        review_range(args.base, args.head, configs)
        return
    if args.action in ("list", "check"):
        for chip, config in configs.items():
            for track, entry in profiles(config):
                status = entry["status"]
                line = f"{chip:16} {config['family']} {track:10} {status:12}"
                print(line, entry.get("version", "-"), entry.get("commit", "")[:12])
                if args.action == "check" and args.git and status != "in_progress":
                    verify(entry)
                    if "use" not in config[track]:
                        paths = workspace.mapping(chip, config, entry)
                        if paths:
                            changes = workspace.validate_pins(ROOT, config, paths, entry)
                            print("  modified vs pinned runtime:", len(changes), *changes)
                            adapters = workspace.layout(config, entry).get("develop_only", [])
                            if adapters:
                                print("  --develop only:", *adapters)
        return
    require(args.chip in configs, "unknown platform, see list")
    config = configs[args.chip]
    entry = dict(profiles(config))[args.track]
    require(entry["status"] != "in_progress", "no promoted MoE yet, keep your current branch")
    if args.action == "stage":
        verify(entry)
        proof = workspace.export(ROOT, args.chip, args.track, config, entry, args.dest,
                                 baseline=args.baseline, develop=args.develop, variant=args.variant)
        print(proof["mode"], "source", proof["source"], "staged", proof["staged"])
        print(args.dest.resolve() / "receipt.json")
        if "runner" in proof:
            print(args.dest.resolve() / "GUIDE.md")
            print("python3 -B", args.dest.resolve() / proof["runner"], "--check")
        else:
            print(args.dest.resolve() / "src" / proof["launcher"])
        return
    if args.action == "prepare":
        prepare(entry, args.dest, args.branch)
        return
    steps = prefill_steps(32768, config["layer_chunk"], 8192)
    print(json.dumps(dict(chip=args.chip, track=args.track, family=config["family"], tp=config["tp"],
                          working_source=str(workspace.editable(args.chip, config, entry)),
                          member_guide=config.get("member_guide", entry["guide"]),
                          layer_tokens=[s.layer_tokens for s in steps],
                          logical_routed_rows=[s.routed_rows(8) for s in steps],
                          attention_kv=[s.attention_kv_lengths for s in steps],
                          **entry), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.stderr.strip() or "git failed")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        sys.exit(f"pipeline: {exc}")
