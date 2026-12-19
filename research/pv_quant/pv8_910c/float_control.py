"""Original BF16 control, separate from the W8A8 C8/PV comparison.

Host copies the frozen runner into a private directory. The model worker only
counts graph replays. Public questions are scored with unconstrained generation.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent

if str(HERE) == "/variant":
    import torch
    from bench_fixed_decode_bf16 import FixedBF16Worker

    class Counted(FixedBF16Worker):
        def pv_metrics(self):
            if not hasattr(self, "pv_graph"):
                self.pv_graph = 0
                native = torch.npu.NPUGraph.replay

                def count(graph, *args, **kwargs):
                    result = native(graph, *args, **kwargs)
                    self.pv_graph += 1
                    return result

                torch.npu.NPUGraph.replay = count
            return [self.rank, self.pv_graph]


def run_worker(out):
    from e2e_bench_common import request, setup, token_hash, write
    from fixed_decode_verify import FixedRequestReplay
    from tokenizers import Tokenizer

    from paired_tasks import benchmark_score, long_pair

    engine, ids, sampler, cfg = setup(
        "bf16",
        worker_cls="float_control.Counted",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler",
    )
    assert cfg["graph"] == "FULL_DECODE_ONLY" and cfg["prefill_chunk"] == 32768
    assert (
        engine.llm_engine.vllm_config.scheduler_config.async_scheduling
        and not cfg["decode_prefix"]
    )
    token = Tokenizer.from_file("/models/float/tokenizer.json")
    replay = FixedRequestReplay(engine, cfg)
    meta = json.loads((HERE / "batches.json").read_text())
    data = {
        "completed": False,
        "config": cfg,
        "board": meta["board"],
        "trajectory_sha256": replay.sha256,
        "batches": meta["blocks"],
        "samples": [],
        "tasks": [],
    }

    def status():
        pairs = sorted(engine.collective_rpc("pv_metrics", timeout=60))
        assert [z[0] for z in pairs] == [0, 1]
        return [z[1] for z in pairs]

    def graph(start):
        end = status()
        counts = [e - s for e, s in zip(end, start, strict=True)]
        assert counts == [127, 127], (start, end, counts)
        return counts

    status()
    for index in range(18):
        before = status()
        row, _ = replay.call(
            partial(request, engine, ids, sampler, "bf16", "fixed-" + str(index))
        )
        row["replays"] = graph(before)
        if index >= 2:
            data["samples"].append(row)
    write(out, data)
    for block in data["batches"]:
        records = json.loads((HERE / block["file"]).read_bytes())
        assert len(records) == block["count"]
        for index in range(len(records)):
            prompt, record = long_pair(records, index)
            before = status()
            row, answer = request(
                engine, prompt, sampler, "bf16", "case-" + str(len(data["tasks"]))
            )
            calls = graph(before)
            result = benchmark_score(token, answer, record.pop("answer"))
            data["tasks"].append(
                dict(
                    **record,
                    **result,
                    replays=calls,
                    block=block["file"],
                    input_sha=token_hash(prompt),
                    elapsed_ms=[
                        1000 * row[z] for z in ("prefill_s", "decode_s", "wall_s")
                    ],
                )
            )
            print(
                "PV_FLOAT",
                len(data["tasks"]),
                record["kind"],
                result["correct"],
                flush=True,
            )
            if len(data["tasks"]) % 8 == 0:
                write(out, data)
    data["completed"] = True
    write(out, data)


def host():
    from live import SOURCE, original
    from prepare_longbench import DATA, TEMPLATE, VERSION, digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--board", type=int, required=True, choices=range(8))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--only", help="Name of one block for a smoke test")
    a = parser.parse_args()
    m = original(a.source)
    m.check_board(
        subprocess.check_output(["npu-smi", "info", "-m"], text=True), a.board
    )
    folder = "c8-decode-host-reference-v1"
    root = m.new_run({folder})
    runner = root / folder / "bf16-input"
    shutil.copytree(m.BACKEND / folder / "bf16-input", runner)
    for name, h in {
        "bench_fixed_decode_bf16.py": "e0c53b216a0ee5b0c6aa4f6559fcfd8de808e7bd9cb42f1f12cfa5f255f42ffd",
        "e2e_bench_common.py": "3a2170adaadc02c741ff52331ec617359376c59f86e2bbac3dd4bf20ec971f4c",
        "fixed_decode_tokens.py": "c2f61e046da5957919e3838dcb39127b1652dcff96cd3ecacc117da94f28b109",
        "fixed_decode_verify.py": "83ab98d2aebcfb88053e0057fcb26f623f576d3140178b36ec354e96c872b054",
        "run.sh": "1d362644dd989d4b2f566c3cec5c097d4d40915d0fde1b9b08632471dda01c35",
    }.items():
        assert digest(runner / name) == h, name
    (root / folder / "trajectory").symlink_to(
        m.FROZEN / m.MODEL / "trajectory", target_is_directory=True
    )
    for name in ("float_control.py", "paired_tasks.py"):
        shutil.copyfile(HERE / name, runner / name)
    meta = m.read(a.manifest)
    assert (
        meta["version"] == VERSION
        and meta["data_sha256"] == DATA
        and meta["template_sha256"] == TEMPLATE
    )
    assert meta["tokenizer_sha256"] == digest(m.PROJECT / "models/float/tokenizer.json")
    blocks = []
    for i, b in enumerate(meta["batches"]):
        assert b["file"] == f"block{i:02d}.json"
        if a.only and b["file"] != a.only:
            continue
        dest = runner / b["file"]
        shutil.copyfile(a.manifest.parent / b["file"], dest)
        assert digest(dest) == b["sha256"]
        blocks.append(b)
    assert blocks
    m.save(runner / "batches.json", {"blocks": blocks, "board": a.board})
    sh = runner / "run.sh"
    for old, new in [
        ("flock -w 1600 9", "flock -w 3600 9"),
        ("20s 1800s docker run", "20s 3200s docker run"),
        ("proc-mem -i 1 ", f"proc-mem -i {a.board} "),
        (
            "ASCEND_VISIBLE_DEVICES=2,3 ",
            f"ASCEND_VISIBLE_DEVICES={2 * a.board},{2 * a.board + 1} ",
        ),
        (
            '/variant/bench_fixed_decode_bf16.py /result/bf16.json "$FLAGOS_FIXED_PHASE"',
            "/variant/float_control.py --worker /result/bf16.json",
        ),
    ]:
        m.replace_once(sh, old, new)
    dest = root / folder / "bf16-after/default"
    print("PAIRED", dest, flush=True)
    subprocess.run(
        ["bash", sh, root],
        check=True,
        env=dict(os.environ, FLAGOS_FIXED_PHASE="after", FLAGOS_FIXED_ACCESS="ro"),
    )
    data = m.read(dest / "bf16.json")
    assert data["completed"] and len(data["tasks"]) == sum(b["count"] for b in blocks)
    assert len(data["samples"]) == 16
    print("DONE", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimizations")
    if sys.argv[1:2] == ["--worker"]:
        run_worker(Path(sys.argv[2]))
    else:
        host()
