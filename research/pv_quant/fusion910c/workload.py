"""Measure the same graph and timer on diverse prompts, without grading or profiling.

Choose cases by their input digest, never by an observed answer or by speed.
Only token IDs are staged in the private input directory. Do not export them.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from campaign import SETS
import tasks

HERE = Path(__file__).resolve().parent
COMMON = "3a2170adaadc02c741ff52331ec617359376c59f86e2bbac3dd4bf20ec971f4c"
DRIVER = "c4b4bf9f6ab80c927c4c137966b7b21180dfa8006b847c897ae2161cdf9e86a9"
DIRECTIONS = ("forward", "reverse")
N = 16
PROMPTS = {
    "forward": "47dcbae13f35567cd9ec89b96c840716f8c1a1acc2cab82c3d7e5c275fe1e1f8",
    "reverse": "0a3279aab02d82646a6ede89200dda238e665d7eff0553b4b134b3bb5a29c27c",
}


# New timing population, disjoint from the first 4x16. These are development
# prompts, not new quality observations. Index 293 of LongBench-v2, used for
# the fallback stress test, is outside both timing populations.
FOLLOWUP = {
    "forward": "8f62c3a6dabba6ebe8d82ca767dd621d937165b2782c1aac718fd6714efe9138",
    "reverse": "501a85b0ee7245b45d0d5fcb0e3995aa9021116082aa2259057970338e8a8c3e",
}


def population(large):
    return (N, 64, FOLLOWUP) if large else (0, N, PROMPTS)


def ordered(rows, direction, large=False):
    """Interleave four equally sized strata, each chosen by lowest input SHA."""
    assert direction in DIRECTIONS and set(rows) == set(SETS)
    assert len({k for d in rows.values() for k in d}) == sum(map(len, rows.values()))
    start, count, _ = population(large)
    chosen = {ds: sorted(rows[ds])[start : start + count] for ds in SETS}
    assert all(len(x) == count for x in chosen.values())
    order = [(ds, chosen[ds][i]) for i in range(count) for ds in SETS]
    return order if direction == "forward" else order[::-1]


def select(assets, direction, large=False):
    start, count, _ = population(large)
    keep = start + count
    rows = {}
    seen = set()
    for ds, (kind, _, counts, first) in SETS.items():
        best = rows[ds] = {}
        for block, n in enumerate(counts, first):
            for item in tasks.select(assets, [(kind, block, 0, n)]):
                meta = item["meta"]
                if kind == "fresh":
                    assert meta["domain"] == ds
                key = meta["input_token_sha256"]
                assert key not in seen
                seen.add(key)
                if len(best) < keep or key < max(best):
                    best[key] = item["ids"]
                    if len(best) > keep:
                        del best[max(best)]
    assert len(seen) == sum(sum(x[2]) for x in SETS.values()) == 1627
    return [(ds, k, rows[ds][k]) for ds, k in ordered(rows, direction, large)]


def stage_prompts(stage, assets, direction, large=False):
    _, count, pins = population(large)
    data = select(assets, direction, large)
    blob = json.dumps(data, separators=(",", ":")).encode()
    assert sha256(blob).hexdigest() == pins[direction]
    with (stage / "timing-input.json").open("xb") as stream:
        stream.write(blob)
    return dict(
        direction=direction,
        sha=sha256(blob).hexdigest(),
        common=COMMON,
        per_task=count,
        order=[[ds, k] for ds, k, _ in data],
    )


LOADER = """
    from hashlib import sha256
    import json
    from e2e_bench_common import token_hash
    import e2e_bench_common as common
    spec = WORKLOAD_SPEC
    assert sha256(Path(common.__file__).read_bytes()).hexdigest() == spec['common']
    data = (Path(__file__).parent / 'timing-input.json').read_bytes()
    assert sha256(data).hexdigest() == spec["sha"]
    prompts = json.loads(data)
    assert spec["per_task"] in (16,64)
    assert len(prompts)==4*spec["per_task"]==len({k for _, k, _ in prompts})
    assert [[ds, k] for ds, k, _ in prompts] == spec["order"]
    assert all(len(ids_) == 32768 and k == token_hash(ids_) for _, k, ids_ in prompts)
    report["workload"] = spec
    report["multi"] = []
"""

CANDIDATE = """
    # call() performs the original per-request worker, graph and dispatch checks.
    # Only the prompt changes. No forced token IDs or table changes in the loop.
    for i in range(2):
        call("guard", f"pv-guard-setup-{i}", free=True)
    for i, (ds, key, ids) in enumerate(prompts):
        assert token_hash(ids) == key
        row = call("guard", f"pv-guard-document-{i}", free=True)
        assert not row["fixed_decode_workers"] and row["decode_graph_replays"] == 127
        report["multi"].append(dict(task=ds, input_sha=key, metrics=row))
        if (i+1) % 8 == 0:
            print("DOCUMENTS", i+1, flush=True)
            write(output,report)
"""

# This passive per-rank counter is the same one used to check native W8A8.
BF_COUNTER = """
    def document_counter(self):
        import torch
        if not hasattr(self,"_counted_graphs"):
            self._counted_graphs = 0
            original = torch.npu.NPUGraph.replay
            def counted(graph, *args, **kwargs):
                result = original(graph, *args, **kwargs)
                self._counted_graphs += 1
                return result
            torch.npu.NPUGraph.replay = counted
        return [self.rank,self._counted_graphs]
"""

BF_PREFIX = """
    assert phase == "after"
    report = dict(completed=False, setup=config, physical_devices=DIES)
"""

BF_LOOP = """
    def snapshot():
        status = sorted(engine.collective_rpc("document_counter", timeout=60))
        assert [x[0] for x in status] == [0,1]
        return [x[1] for x in status]
    snapshot()
    for i in range(2):
        request(engine, ids, sampler, arm, f"setup-{i}")
    for i, (ds, key, ids) in enumerate(prompts):
        assert token_hash(ids) == key
        start = snapshot()
        row, generated = request(engine, ids, sampler, arm, f"document-{i}")
        end = snapshot()
        calls = [b-a for a,b in zip(start,end,strict=True)]
        assert calls == [127,127] and token_hash(generated) == row["output_token_sha256"]
        report["multi"].append(dict(task=ds, input_sha=key, metrics=row, replays=calls))
        if (i+1) % 8 == 0:
            print("DOCUMENTS", i+1, flush=True)
            write(output,report)
    report["completed"] = True
    write(output,report)
"""


def insert(original, start, stop, body):
    assert original.count(start) == original.count(stop) == 1
    a, b = original.index(start), original.index(stop)
    assert a < b
    out = original[:a] + body + "\n" + original[b:]
    compile(out, "workload_stage.py", "exec")
    return out


def candidate(stage, bench, assets, direction, cfg, large=False):
    spec = stage_prompts(stage, assets, direction, large)
    cfg["workload"] = spec
    text = bench.read_text()
    if cfg.get("fia"):
        assert "    def call(mode, label, audit=False, host=None, free=False):" in text
    else:
        assert "    def call(mode, label, audit=False, free=False):" in text
    assert "pv-guard-document" not in text and 'report["free_output"] = []' in text
    bench.write_text(
        insert(
            text,
            '    for target, count in (("warmups", warmups), ("samples", rounds)):',
            '    report["kv_after"] = fixed_tables("check")',
            LOADER.replace("WORKLOAD_SPEC", repr(spec)) + CANDIDATE,
        )
    )


def bf_source(text, spec, board):
    assert text.count("    pass") == 1
    return insert(
        text.replace("    pass", BF_COUNTER),
        '    if phase == "before":',
        "if __name__",
        BF_PREFIX.replace("DIES", repr([2 * board, 2 * board + 1]))
        + LOADER.replace("WORKLOAD_SPEC", repr(spec))
        + BF_LOOP,
    )


def bf16(opts):
    # Wrap the pinned launcher only in this child process, after its integrity
    # checks. Change only the copy it creates in the new private run directory.
    sys.path.insert(1, str(HERE.parent / "protected910c"))
    import bf16_recall as driver

    assert sha256(Path(driver.__file__).read_bytes()).hexdigest() == DRIVER
    original = driver.replace
    applied = []

    def hook(path, before, after):
        original(path, before, after)
        if path.name == "bench_fixed_decode_bf16.py":
            assert not applied and before == "physical_devices=[2, 3]"
            assert path.parent.name == "bf16-input"
            assert driver.REPORTS in path.parents and driver.FROZEN not in path.parents
            spec = stage_prompts(path.parent, opts.assets, opts.direction, opts.large)
            path.write_text(bf_source(path.read_text(), spec, opts.board))
            applied.append(path)
        elif path.name == "run.sh":
            assert len(applied) == 1

    driver.replace = hook
    sys.argv = ["bf16_recall.py", "--board", str(opts.board), "--private", "--timing"]
    driver.main()
    assert len(applied) == 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--board", type=int, required=True, choices=range(8))
    cli.add_argument("--direction", choices=DIRECTIONS, required=True)
    cli.add_argument(
        "--large", action="store_true", help="Second timing set of 256 prompts"
    )
    bf16(cli.parse_args())
