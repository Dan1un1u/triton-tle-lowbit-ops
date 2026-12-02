"""Build an isolated 32K profiling job from the validated server runner."""
import argparse
import base64
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
REMOTE_ROOT = "/data/flagos-qwen3-int8-2507/reports/quant-attention-resume-Jt8gkS"
ARCHIVED_RUN = "paged-attention-e2e-by-length"


def replace_line(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def originals():
    base = ARCHIVE / ARCHIVED_RUN
    items = {p.name: p.read_text(encoding="utf-8") for p in base.glob("*.py")}
    for folder, filename in (
        ("tle-e2e-w8a8-prefill-profile", "prefill_profile_worker.py"),
        ("tle-e2e-decode-route-result", "analyze_route_ab.py"),
        ("tle-e2e-w8a8-attribution", "attribute_w8.py"),
        ("tle-e2e-w8a8-prefill-export", "export_prefill.py"),
    ):
        items[filename] = (ARCHIVE / folder / filename).read_text(encoding="utf-8")
    return items


def bundle(name):
    inputs = originals()
    for path in HERE.glob("*_profile_32k.py"):
        inputs[path.name] = path.read_text(encoding="utf-8")
    inputs["expected.json"] = json.dumps(json.loads(
        (ARCHIVE / (ARCHIVED_RUN + "-report.json")).read_bytes())["config"], indent=2) + "\n"
    script = (ARCHIVE / ARCHIVED_RUN / "run-lengths.sh").read_text(encoding="utf-8")
    script = replace_line(script, f"name={ARCHIVED_RUN}", f"name={name}")
    script = replace_line(
        script,
        '    python3 -u /mid-ab/bench_lengths.py "/result/$arm.json"',
        '    python3 -u /mid-ab/bench_profile_32k.py "/result/$arm.json"\n'
        '    python3 -u /mid-ab/export_profile_32k.py /result /result/profile-summary.json',
    )
    inputs["run-32k.sh"] = script
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for filename, body in sorted(inputs.items()):
            data = body.encode()
            item = tarfile.TarInfo(filename)
            item.size = len(data)
            item.mode = 0o600
            archive.addfile(item, io.BytesIO(data))
    return gzip.compress(buf.getvalue(), mtime=0), inputs


def main(queue):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"profile-32k-attention-gemm-{stamp}"
    package, inputs = bundle(name)
    (HERE / "run-32k.sh").write_text(inputs["run-32k.sh"], encoding="utf-8", newline="\n")
    for path, source in inputs.items():
        if path.endswith(".py"):
            compile(source, path, "exec")
    if not queue:
        return
    job = f'''set -euo pipefail
umask 077
root={REMOTE_ROOT}
name={name}
input="$root/$name-input"
test -f /data/flagos-qwen3-int8-2507/.flagos-qwen3-int8
mkdir "$input"
base64 -d > "$input/input.tgz" <<'FLAGOS_INPUT_ARCHIVE'
{base64.encodebytes(package).decode().rstrip()}
FLAGOS_INPUT_ARCHIVE
printf '%s  %s\\n' {sha256(package).hexdigest()} "$input/input.tgz" | sha256sum -c --status
tar -xzf "$input/input.tgz" -C "$input"
cd "$input"
bash -n run-32k.sh
nohup bash -c 'bash run-32k.sh "$1"; rc=$?; printf "%s\\n" "$rc" > driver.status; exit "$rc"' _ "$root" </dev/null >driver.log 2>&1 &
printf 'FLAGOS_32K_STARTED %s %s\\n' "$name" "$!"
'''
    path = HERE / "queue" / "010-profile-32k.sh"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(job, encoding="utf-8", newline="\n")
    tmp.replace(path)
    (HERE / "run-id.txt").write_text(name + "\n", encoding="utf-8")
    assert re.fullmatch(r"[a-z0-9-]+", name)
    print(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", action="store_true")
    main(parser.parse_args().queue)
