"""Build a standalone developer checkout without merging a historic repository tree."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
from zipfile import ZipFile


def run(root, *args, binary=False):
    data = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", *map(str, args)],
        cwd=root, stderr=subprocess.PIPE)
    return data if binary else data.decode("utf8").strip()


def parts(name):
    if not name or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", p) for p in name.split("/")):
        raise ValueError(f"invalid directory in pipeline map: {name}")
    return PurePosixPath(name)


def layout(config, entry=None):
    """A track can pin its own runtime without replacing a chip's shared one."""
    if entry is None:
        entry = config["attention"]
    options = entry.get("workspace", config.get("workspace"))
    if options is None and "workspace" not in entry:
        return None
    if not isinstance(options, dict) or not options:
        raise ValueError("expected a non-empty workspace")
    pin = options["runtime"]
    if pin not in [entry["commit"], *(item["commit"] for item in entry.get("dependencies", []))]:
        raise ValueError("runtime must match this track's release or a declared prerequisite")
    return options


def mapping(chip, config, entry=None):
    options = layout(config, entry)
    if options is None:
        return {}
    base = PurePosixPath("src/lowbit_ops/backends") / parts(chip) / parts(options["directory"])
    result = {base / (parts(sub) if sub else ""): parts(path)
              for sub, path in options["maps"].items()}
    if not result or len(set(result.values())) != len(result):
        raise ValueError("empty or ambiguous pipeline map")
    return result


def editable(chip, config, profile):
    file = PurePosixPath(profile["edit"])
    paths = mapping(chip, config, profile)
    if not paths:
        return file
    for src, dest in paths.items():
        if file.parent == dest:
            return src / file.name
    raise ValueError(f"no working source for {file}")


def sources(root, commit, paths):
    if not paths:
        return {}
    contents = run(root, "archive", "--format=zip", commit, *paths, binary=True)
    files = {}
    found = set()
    with ZipFile(io.BytesIO(contents)) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            rel = PurePosixPath(item.filename)
            if (rel.parent not in paths or rel.suffix not in {".py", ".hip", ".sh", ".h", ".hpp"}
                    or not re.fullmatch(r"[a-zA-Z0-9_-]+[.][a-z]+", rel.name)
                    or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"unmapped or unsafe source {rel}")
            found.add(rel.parent)
            target = paths[rel.parent] / rel.name
            files[str(target)] = (str(rel), archive.read(item))
    if found != set(paths):
        raise ValueError("missing mapped directory")
    return files


def registered_sources(root, paths, options):
    """Require an explicit inventory so a renamed file cannot silently use the old blob."""
    files = sources(root, "HEAD", paths)
    groups = options.get("files")
    if not isinstance(groups, dict) or set(groups) != set(options["maps"]):
        raise ValueError("declare files for each mapped directory")
    required = set()
    for sub, names in groups.items():
        if (not isinstance(names, list) or not names
                or not all(isinstance(x, str) and re.fullmatch(r"[a-zA-Z0-9_-]+[.][a-z]+", x)
                           for x in names) or len(set(names)) != len(names)):
            raise ValueError(f"invalid source inventory for {sub!r}")
        required.update(str(parts(options["maps"][sub]) / name) for name in names)
    missing, extra = sorted(required - files.keys()), sorted(files.keys() - required)
    if missing or extra:
        raise ValueError(f"missing mapped entry: {missing}, unregistered files: {extra}. "
                         "Update the inventory and runtime imports together.")
    optional = options.get("develop_only", [])
    if (not isinstance(optional, list) or not all(isinstance(k, str) for k in optional)
            or len(set(optional)) != len(optional) or not set(optional) <= required):
        raise ValueError("develop_only must list unique mapped targets")
    return files


def validate_pins(root, config, paths, entry=None):
    """Return changes vs the measured source, allowing legitimate edits."""
    if not paths:
        return []
    options = layout(config, entry)
    files = registered_sources(root, paths, options)
    rev = options["runtime"]
    tree = run(root, "ls-tree", "-r", rev, "--", *paths.values())
    original = {line.split("\t")[1]: line.split()[2] for line in tree.splitlines()}
    changed = []
    for name, (src, data) in files.items():
        if name in options.get("develop_only", []):
            continue
        blob = b"blob " + str(len(data)).encode() + b"\0" + data
        if hashlib.sha1(blob).hexdigest() != original.get(name):
            changed.append(src)
    return changed


def protect_mixed_eols(tree):
    """Preserve historical bytes only in the newly initialized standalone checkout."""
    if not (tree / ".git").is_dir():
        raise ValueError("refusing to touch a shared Git directory")
    rules = []
    for line in run(tree, "ls-files", "--eol").splitlines():
        attr, _, name = line.partition("\t")
        if not attr.startswith("i/mixed ") or "attr/text" not in attr:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", name):
            raise ValueError(f"ambiguous historical path {name}")
        blob = run(tree, "hash-object", "--no-filters", "--", name)
        if blob != run(tree, "rev-parse", "HEAD:" + name):
            raise ValueError(f"historical bytes changed: {name}")
        rules.append("/" + name + " -text")
    if rules:
        path = tree / ".git/info/attributes"
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write("\n".join(rules) + "\n")
    return len(rules)


def install_target(tree, name, data):
    # Some owners discover new helper modules in a subdirectory absent at the
    # pin. Only create directories from the validated inventory, never follow
    # a link (including an in-tree one) or overwrite a directory.
    if not re.fullmatch(r"[a-zA-Z0-9_-]+[.][a-z]+", PurePosixPath(name).name):
        raise ValueError("invalid mapped filename")
    parent = tree
    for part in PurePosixPath(name).parent.parts:
        parts(part)
        parent = parent / part
        if parent.is_symlink():
            raise ValueError(f"unexpected target {parent}")
        parent.mkdir(exist_ok=True)
    target = tree / name
    if target.is_symlink() or target.resolve() != target:
        raise ValueError(f"unexpected target {target}")
    target.write_bytes(data)


def history_variant(data, variant):
    """Override R44's measured history arm only. Keep the double/FP16 controls fixed."""
    if not re.fullmatch(r"e4(?:-[a-z0-9]+)+", variant) or len(variant) > 180:
        raise ValueError("expected one complete R44 e4 history name")
    text = data.decode("utf8")
    anchor = "double=${h/-k3-v3-/-}"
    matches = re.findall(r"^h=(e4-[a-z0-9-]+)$", text, re.M)
    if (len(matches) != 1 or text.count(anchor + "\n") != 1
            or text.index(anchor) < text.index(matches[0]) or "-k3-v3-" not in matches[0]
            or variant.split("-").count("vendor") != 1 or not variant.endswith("-epi-g1x0")
            or variant == matches[0].replace("-k3-v3-", "-") or f"old={variant}" in text.splitlines()):
        raise ValueError("incompatible R44 history name, control collision or launcher drift")
    stages = dict(re.findall(r"-(k|v)([0-9]+)(?=-)", variant))
    if "-join-" in variant and len(stages) == 2 and stages["k"] != stages["v"]:
        raise ValueError("The joined K/V pipeline requires equal stage counts")
    return text.replace(anchor + "\n", anchor + "\nh=" + variant + "\n").encode("utf8")


def export(root, chip, track, config, entry, dest, *, baseline=False, develop=False,
           variant=None):
    """Only committed code. Atomic publication, independent .git, no upstream ref updates."""
    # absolute() preserves ".." on Python 3.10. Canonicalize the parent only:
    # a dangling symlink at the leaf must still count as an occupied path.
    dest = dest.parent.resolve() / dest.name
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("use a fresh directory outside the project")
    if run(root, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("commit your changes or stage from a clean worktree")
    rev = run(root, "rev-parse", "HEAD")
    paths = mapping(chip, config, entry)
    options = layout(config, entry)
    files = registered_sources(root, paths, options) if paths and not baseline else {}
    dev_files = (options or {}).get("develop_only", [])
    member = config.get("member_guide")
    if variant is not None and not (develop and member and chip == "mthreads_s5000"):
        raise ValueError("--variant requires mthreads_s5000 attention --develop")
    if develop and (baseline or not (dev_files or member)):
        raise ValueError("select a supported development workspace without --baseline")
    if not baseline and not develop:
        for name in dev_files:
            del files[name]
    start = options["runtime"] if paths else (entry["commit"] if baseline else rev)
    edit = editable(chip, config, entry)
    if paths and not baseline and entry["edit"] not in files:
        raise ValueError(f"missing mapped entry {edit}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "job"
        tree = out / "src"
        tree.mkdir(parents=True)
        run(tree, "init", "-q", "--template=")
        # A real local Git history is needed by the archived source exporters.
        # Fetch only the selected revision and dependencies, never the developer's remotes.
        refs = [start, entry["commit"]]
        for dependency in entry.get("dependencies", []):
            ref = dependency["commit"]
            if "tag" in dependency:
                ref += ":refs/tags/" + dependency["tag"]
            refs.append(ref)
        run(tree, "-c", "protocol.file.allow=always", "fetch", "-q", "--no-tags",
            str(root), *dict.fromkeys(refs))
        run(tree, "checkout", "--detach", "-q", start)
        eols = protect_mixed_eols(tree)
        records = {}
        if variant is not None:
            script = entry["launcher"]
            if script in files:
                source, original = files[script]
            else:
                source = f"{start}:{script}"
                original = run(tree, "show", "HEAD:" + script, binary=True)
            # Resolve aliases only for the registered S5000 recipe. Bind the
            # full history name to both the launcher and the receipt.
            variant = options.get("variants", {}).get(variant, variant)
            files[script] = (source + " + --variant", history_variant(original, variant))
        for name, (source, data) in files.items():
            install_target(tree, name, data)
            records[name] = {"source": source, "sha256": hashlib.sha256(data).hexdigest()}
        if files:
            run(tree, "add", "-f", "--", *files)
            if run(tree, "diff", "--cached", "--name-only"):
                # The launcher can read HEAD via git archive. Commit only in this disposable
                # detached checkout, otherwise edits silently vanish from the compiled code.
                run(tree, "-c", "user.name=Lowbit staging", "-c", "user.email=stage@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", f"Stage {chip} from {rev}")
        if not (tree / entry["launcher"]).is_file() or not (tree / entry["edit"]).is_file():
            raise ValueError("missing entry in staged checkout")
        staged = run(tree, "rev-parse", "HEAD")
        if run(tree, "status", "--porcelain"):
            raise ValueError("staging left uncommitted changes")
        if files:
            checked = run(tree, "ls-tree", "-r", staged, "--", *files)
            content = {line.split("\t")[1]: line.split()[2] for line in checked.splitlines()}
            for name, (_, data) in files.items():
                blob = b"blob " + str(len(data)).encode() + b"\0" + data
                if hashlib.sha1(blob).hexdigest() != content.get(name):
                    raise ValueError(f"source did not enter Git tree: {name}")
        if config.get("separate_git_dir"):
            # The pinned checkout verifier expects a worktree with a .git file.
            # Keep all metadata private to this export, even after out.rename().
            (tree / ".git").rename(out / ".stage-git")
            (tree / ".git").write_bytes(b"gitdir: ../.stage-git\n")
            if run(tree, "rev-parse", "HEAD") != staged or run(tree, "status", "--porcelain"):
                raise ValueError("separating Git metadata changed the staged checkout")
        guide = run(root, "show", entry["commit"] + ":" + entry["guide"], binary=True)
        if member:
            (out / "ARCHIVE.md").write_bytes(guide)
            role = "A · 封存复跑" if baseline else "B · 候选开发"
            guide = (f"> {role} · `{chip}/{track}` · `{staged[:12]}`\n\n".encode("utf8")
                     + run(root, "show", rev + ":" + member, binary=True))
            (out / "run.py").write_bytes(run(root, "show", rev + ":benchmarks/member_run.py", binary=True))
        elif develop:
            dev_guide = run(root, "show", rev + ":" + options["develop_guide"], binary=True)
            guide = dev_guide + b"\n---\n\n" + guide
        (out / "GUIDE.md").write_bytes(guide)
        mode = "baseline" if baseline else "candidate"
        receipt = dict(chip=chip, track=track, mode=mode,
                       source=rev, snapshot=entry["commit"],
                       runtime=start, staged=staged, launcher=entry["launcher"],
                       edit=str(edit), preserved_mixed_eols=eols, files=records)
        if develop:
            receipt["development"] = True
        if member:
            receipt["runner"] = "run.py"
            if variant is not None:
                receipt["variant"] = variant
            if chip == "mthreads_s5000":
                # A MUSA host may only receive a source archive without Git.
                # Bind every exported file, including frozen helper scripts.
                receipt["archive"] = {
                    p: hashlib.sha256((tree / p).read_bytes()).hexdigest()
                    for p in run(tree, "ls-files", "-z").split("\0") if p
                }
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n",
                                         encoding="utf8")
        out.rename(dest)
    return receipt
