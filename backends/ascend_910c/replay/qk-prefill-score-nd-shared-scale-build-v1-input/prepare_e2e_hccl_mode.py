"""Build same-image, same-request serving comparisons for HCCL AIV."""

import json
from pathlib import Path
import tarfile

from prepare_probes import job, pack
from prepare_run import replace_line


HERE = Path(__file__).resolve().parent
W8_TEMPLATE = "profile-32k-attn-gemm-vllm-5arm-v1"
BF_TEMPLATE = "tle-e2e-decode-route-bf16"

IN_CONTAINER = """    case "$1" in
        default) ;;
        aiv) export HCCL_OP_EXPANSION_MODE=AIV ;;
        *) exit 64 ;;
    esac
    export FLAGOS_TEST_COMM_MODE="$1"
"""


def prepare(name, index, files):
    payload = pack(files)
    dest = HERE / "prepared" / name
    dest.mkdir()
    (dest / "input.tgz").write_bytes(payload)
    (dest / "run.sh").write_text(files["run.sh"], encoding="utf-8", newline="\n")
    target = HERE / "queue" / f"{index}-run-{name}.sh"
    pending = target.with_suffix(".pending")
    pending.write_text(job(name, payload), encoding="utf-8", newline="\n")
    pending.rename(target)
    print(target.name)


def w8a8():
    name = "profile-32k-combined-hccl-mode-v1"
    with tarfile.open(HERE / "prepared" / W8_TEMPLATE / "input.tgz") as archive:
        files = {entry: archive.extractfile(entry).read().decode() for entry in archive.getnames()}
    run = replace_line(files["run.sh"], f"name={W8_TEMPLATE}", f"name={name}")
    old = "for arm in c8_before c8_gemm c8_attention c8_combined c8_after; do"
    assert run.count(old) == 2
    run = run.replace(old, "for arm in default aiv; do")
    start = run.index('    arm="$1"\n')
    end = run.index('    export VLLM_CACHE_ROOT', start)
    run = run[:start] + IN_CONTAINER + """    export FLAGOS_DECODE_ARM=optimized FLAGOS_32K_C8_ARM=c8_combined FLAGOS_ROUTE_MODE="$2"
    export FLAGOS_DOWN_MODE=route_ids256 FLAGOS_DECODE_PREFIX=1 FLAGOS_DECODE_GATE_UP=1
    export FLAGOS_32K_PACK_ROWS=64 FLAGOS_32K_WARMUPS=2 FLAGOS_32K_ROUNDS=8
    export FLAGOS_32K_C8_PAGE=512 FLAGOS_32K_GATE_HALF=1 FLAGOS_32K_TRACE=1
""" + run[end:]
    files["run.sh"] = run
    source = files["bench_c8_vllm_32k.py"]
    files["bench_c8_vllm_32k.py"] = replace_line(
        source, '    write(output, report)\n    for i in range(warmups):',
        '    report["communication"] = dict(arm=os.environ["FLAGOS_TEST_COMM_MODE"],\n'
        '                                   expansion=os.environ.get("HCCL_OP_EXPANSION_MODE", "default"))\n'
        '    write(output, report)\n    for i in range(warmups):')
    prepare(name, 212, files)


def bf16():
    name = "profile-32k-bf16-hccl-mode-v1"
    source_dir = HERE.parent / BF_TEMPLATE
    run = (source_dir / "run-bf16.sh").read_text()
    run = replace_line(run, f"name={BF_TEMPLATE}", f"name={name}")
    run = replace_line(run, """    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 12 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi""", """    for mode in default aiv; do
        if [[ -s "$output/$mode/container.cid" ]]; then
            docker stop --time 12 "$(cat "$output/$mode/container.cid")" >/dev/null 2>&1 || true
        fi
    done""")
    begin = run.index('timeout --kill-after=20s')
    start, body = run[:begin], run[begin:]
    body = body.replace('$output/', '$arm_output/').replace('$output:/result', '$arm_output:/result')
    body = replace_line(body, '$(basename "$root")-$name" \\', '$(basename "$root")-$name-$mode" \\')
    body = replace_line(body, """    python3 -u /variant/bench_bf16.py /result/bf16.json --rounds 8
' > "$arm_output/worker.log" 2>&1""",
                        IN_CONTAINER + """    python3 -u /variant/bench_bf16.py /result/bf16.json --rounds 8
' _ "$mode" > "$arm_output/worker.log" 2>&1""")
    run = start + """for mode in default aiv; do
    arm_output="$output/$mode"
    mkdir "$arm_output"
""" + body + "done\n"
    source = (source_dir / "bench_bf16.py").read_text()
    source = replace_line(source, '    report["warmups"] =',
                          '    report["communication"] = dict(arm=os.environ["FLAGOS_TEST_COMM_MODE"],\n'
                          '                                   expansion=os.environ.get("HCCL_OP_EXPANSION_MODE", "default"))\n'
                          '    report["warmups"] =')
    prepare(name, 213, {"run.sh": run, "bench_bf16.py": source})


if __name__ == "__main__":
    report = json.loads((HERE / "evidence/combined-reference-c8-result.json").read_bytes())
    assert report["completed"] and report["page_size"] == 512
    w8a8()
    bf16()
