"""Prepare two isolated diagnostic jobs for the existing 910C session."""
import argparse
import ast
import base64
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

from prepare_run import ARCHIVE, HERE, REMOTE_ROOT, replace_line


TIMELINE = "qk-prefill-mid-prefix-tail-instruction"
GATE = "tle-decode-moe8-gate-up-v2"
MOE_EVIDENCE = "f37f73c8e0fd519c793299f4c3209bb736225206548dc1811c057bd7841272dc"
ATTENTION_EVIDENCE = "b4edaca36a47e126089a6ec0cd8852ed03a63f6575b877187e5c987946f19550"


def read(path):
    return path.read_text(encoding="utf-8")


def inputs(*names):
    return {name: read(HERE / name) for name in names}


def attention(name):
    source = ARCHIVE / TIMELINE
    script = replace_line(read(source / "run-mid-instruction.sh"), f"name={TIMELINE}", f"name={name}")
    start = "    python3 -u /mid-trace/trace_mid.py prepare\n"
    end = "    python3 -u /mid-trace/trace_mid.py report\n"
    a, b = script.index(start), script.index(end) + len(end)
    script = script[:a] + r'''    python3 -u /mid-trace/trace_attention_32k.py prepare
    for tile in 0 127; do
        slot="/result/query$((tile * 64))/kv32768"
        if timeout --kill-after=8s 180s msprof op simulator --soc-version=Ascend910_9382 --core-id=0 \
            --launch-count=1 --kernel-name=token_prefill_carried --output="$slot/simulation" \
            --application="python3 -u /mid-trace/trace_attention_32k.py simulate $tile" >"$slot/simulation.log" 2>&1; then
            status=0
        else
            status=$?
        fi
        printf "%s\n" "$status" > "$slot/simulation.status"
    done
    python3 -u /mid-trace/trace_attention_32k.py report
''' + script[b:]
    evidence_bytes = (ARCHIVE / "qk-prefill-physical-v-nz-test-v7-report.json").read_bytes()
    assert sha256(evidence_bytes).hexdigest() == ATTENTION_EVIDENCE
    evidence = json.loads(evidence_bytes)
    assert evidence["completed"]
    fixture = json.dumps({"fixture_sha256": evidence["ranks"]["0"]["fixture_sha256"]}) + "\n"
    return dict(inputs("trace_attention_32k.py", "timeline_32k.py"),
                **{"trace_mid.py": read(source / "trace_mid.py"), "run.sh": script,
                   "attention_fixture.json": fixture})


def gate_up(name):
    source = ARCHIVE / GATE
    loader = replace_line(read(source / "bench_decode_gate_up.py"),
                          "def read_gate_up(path, rank):", "def read_gate_up(path, rank, layer=0):")
    old = 'f"model.layers.0.mlp.experts.{expert}"'
    assert loader.count(old) == 2
    loader = loader.replace(old, 'f"model.layers.{layer}.mlp.experts.{expert}"')
    script = replace_line(read(source / "run-gate-up.sh"), f"name={GATE}", f"name={name}")
    script = replace_line(script, "npu-smi info -t proc-mem -i 0 -c 0", "npu-smi info -t proc-mem -i 1 -c 0")
    script = replace_line(script, "docker run --rm --pull=never", "docker run --rm --runtime=ascend --pull=never")
    script = replace_line(
        script, "--device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc",
        "-e ASCEND_VISIBLE_DEVICES=2")
    script = replace_line(
        script, "    python3 -u /variant/bench_decode_gate_up.py /result/report.json --checkpoint /model",
        "    python3 -u /variant/bench_gate_up_32k.py /result/report.json --checkpoint /model --cases /variant/cases.json")
    audited = (ARCHIVE / "tle-attention-gemm-e2e-report.json").read_bytes()
    assert sha256(audited).hexdigest() == MOE_EVIDENCE
    evidence = json.loads(audited)
    assert evidence["completed"]
    config = evidence["setup"]
    rank_zero, = (row for row in evidence["verification"]["moe_workers"] if row["rank"] == 0)
    cases = [dict(layer=check["ordinal"] % 48, chunk=check["ordinal"] // 48 + 1,
                  expert_counts=check["expert_counts"])
             for check in rank_zero["checks"] if check["ordinal"] in (0, 191)]
    assert [case["layer"] for case in cases] == [0, 47]
    assert all(sum(case["expert_counts"]) == 65536 for case in cases)
    cases_json = json.dumps(dict(checkpoint_index_sha256=config["checkpoint_index_sha256"], cases=cases)) + "\n"
    return dict(inputs("bench_gate_up_32k.py", "prefill_gate_up_tail.py"),
                **{"bench_decode_gate_up.py": loader, "decode_gate_up.py": read(source / "decode_gate_up.py"),
                   "cases.json": cases_json, "run.sh": script})


def pack(items):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, source in sorted(items.items()):
            if name.endswith(".py"):
                ast.parse(source, filename=name)
            body = source.encode()
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(body), 0o600
            tar.addfile(member, io.BytesIO(body))
    return gzip.compress(buffer.getvalue(), mtime=0)


def job(name, package):
    payload = base64.encodebytes(package).decode().rstrip()
    digest = sha256(package).hexdigest()
    return f"""set -euo pipefail
umask 077
root={REMOTE_ROOT}
name={name}
input="$root/$name-input"
test -f /data/flagos-qwen3-int8-2507/.flagos-qwen3-int8
mkdir "$input"
base64 -d > "$input/input.tgz" <<'FLAGOS_PROBE_ARCHIVE'
{payload}
FLAGOS_PROBE_ARCHIVE
printf '%s  %s\\n' {digest} "$input/input.tgz" | sha256sum -c --status
tar -xzf "$input/input.tgz" -C "$input"
cd "$input"
bash -n run.sh
nohup bash -c 'bash run.sh "$1"; rc=$?; printf "%s\\n" "$rc" >driver.status; exit "$rc"' _ "$root" </dev/null >driver.log 2>&1 &
printf 'FLAGOS_32K_PROBE_STARTED %s %s\\n' "$name" "$!"
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    opts = parser.parse_args()
    datetime.strptime(opts.stamp, "%Y%m%d-%H%M%S")
    dest = HERE / "prepared"
    dest.mkdir(exist_ok=True)
    for kind, build in (("attention", attention), ("gemm", gate_up)):
        name = f"profile-32k-{kind}-{opts.stamp}"
        items = build(name)
        package = pack(items)
        (dest / f"{name}.tgz").write_bytes(package)
        (dest / f"{name}-run.sh").write_text(items["run.sh"], encoding="utf-8", newline="\n")
        (dest / f"{name}-queue.sh").write_text(job(name, package), encoding="utf-8", newline="\n")
        print(name, sha256(package).hexdigest(), len(items))


if __name__ == "__main__":
    main()
