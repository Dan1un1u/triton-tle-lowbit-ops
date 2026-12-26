"""Untimed production checks for the verified 1099 and late-guard recipes against PyTorch at every layer and chunk.

Run independent ranges by index, never by the outcome or estimated difficulty
of a prompt. Emit only scalar distances, protection counts and hashes.
"""

import argparse
import json
from pathlib import Path

VAR = 1099
KEYS = (8192, 16384, 24576, 32768)
ORDER = [(n, layer) for n in KEYS for layer in range(48)]
METRICS = ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2")


def budget():
    # The Q and output pair uses 24 GiB per request. Leave additional
    # space for the host runtime and other users. No activation files.
    mem = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
    if int(mem) * 1024 < 48 * 1024**3:
        raise MemoryError("Host has less than 48 GiB available for a full live check")


def main():
    from bw1000_official_aiter_graph import publish
    from pv_common import (
        BASE,
        CASE_HASH,
        inputs,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=range(6), required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=64)
    a = p.parse_args()
    assert __debug__ and 0 <= a.start < a.end <= 64
    budget()
    run = json.loads(Path("run.json").read_bytes())
    variant = run.get("grid_variant", VAR)
    assert variant in (VAR, *range(1111, 1125))
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="sensitive.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, True)
    report.update(rpc(engine, "arm_pv", variant, list(KEYS), 256))
    assert report["binary"] == run["tested"]["proof"]["binary"]
    assert report["stage"] == run["tested"]["proof"]["stage"]
    assert report["dispatch"]["pci_bus_id"] == int(run["tested"]["pci"][5:7], 16)
    assert rpc(engine, "install_sensitive", True, variant)
    # With a more conservative guard even a warmup can select over a
    # hundred layers. Stream those Q and output tensors into host memory
    # from the first request to stay within the same 64 GiB device budget.
    if variant != VAR:
        assert rpc(engine, "watch_every_output")
    assert rpc(engine, "select_pv", True)
    cases, _ = read_inputs([a.shard], 0)
    cases = cases[a.start : a.end]
    params = sampler(True)
    report.update(
        arm=f"{variant}_live_grid",
        case_set=CASE_HASH,
        shards=[a.shard],
        start=a.start,
        end=a.end,
        limit=0,
        probe=run["probe"],
        source=run["pinned"],
        tested=run["tested"],
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
    )
    path = Path("grid.json")
    publish(path, report)
    for i in range(-1, len(cases)):
        budget()
        if i < 0:
            shard, index, example = -1, -1, ("warmup", inputs()[0])
        else:
            shard, index, example = cases[i]
            assert shard == a.shard and index == a.start + i
        rec, _ = natural_request(engine, params, example[1])
        audit = rec["audit"]
        obs = audit["pv"]
        assert obs["calls"] == obs["fit_calls"] == 192 and obs["checked_heads"] == 768
        assert obs["variant"] == variant and {int(n): v for n, v in obs["by_keys"].items()} == {
            n: 48 for n in KEYS
        }
        print("checking", shard, index, flush=True)
        (rows,) = engine.collective_rpc("compare_live", timeout=900, args=())
        if i >= 0 or variant != VAR:
            assert [(r["keys"], r["layer"]) for r in rows] == ORDER
        else:
            # Only the 1099 warmup uses the sensitive set. Exclude all warmups.
            assert rpc(engine, "watch_every_output")
        tiles = sum((r["keys"] - 256) // 128 - cut for r in rows for cut in r["cuts"])
        assert tiles == obs["shifted_tiles"]
        assert sum(r["shifts"] for r in rows) == sum(obs["shifted_heads"].values())
        assert sum(r["waves"] for r in rows) == obs["rescue_waves"]
        sample = dict(
            shard=shard,
            index=index,
            domain=example[0],
            input_hash=rec["input_hash"],
            output_hash=rec["output_hash"],
            calls=obs["calls"],
            graphs=audit["graph_replays"],
            forced=audit["frozen_output_steps"],
            shifts=obs["shifted_heads"],
            waves=obs["rescue_waves"],
            tiles=tiles,
            checked=rows,
        )
        report["samples" if i >= 0 else "warmup"].append(sample)
        publish(path, report)
        print(
            "checked",
            shard,
            index,
            len(rows),
            *(round(max(r[k] for r in rows) * 100, 6) for k in METRICS),
            flush=True,
        )
    report["complete"] = True
    publish(path, report)


if __name__ == "__main__":
    main()
