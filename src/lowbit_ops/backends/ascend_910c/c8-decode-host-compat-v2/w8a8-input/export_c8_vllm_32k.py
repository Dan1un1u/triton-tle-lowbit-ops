"""Verify actual C8/BF16 kernel selection and summarize 32K device costs."""
import json
import re
from pathlib import Path
from statistics import mean
import sys

from analyze_route_ab import STEPS, classify, export, normalized
from attribute_w8 import average, digest, sample_trace
from export_prefill import summarize

LAYERS = 48


def matched(signatures, fragment):
    return [row for row in signatures if fragment in normalized(row["type"] + row["name"])]


def count(rows):
    return sum(row["count"] for row in rows)


def device_sample(root, source, destination, prefill):
    path = export(source, destination)
    report = sample_trace(path, digest(path), prefill, classify)
    return path, report, summarize(path)["signature"]


def main(root, output):
    host_path = root / "c8-result.json"
    host = json.loads(host_path.read_bytes())
    assert host["completed"] and host["physical_devices"] == [2, 3]
    assert host["config"]["graph"] == "FULL_DECODE_ONLY" and host["config"]["input_tokens"] == 32768
    assert host["arm"] in ("c8_before", "c8_gemm", "c8_attention", "c8_combined")
    candidate = True
    compact = host["page_size"] == 512
    gate_half = host["arm"] in ("c8_gemm", "c8_combined")
    prefill = []
    chunk_tokens = host["config"]["prefill_chunk"]
    last_chunk = 32768 // chunk_tokens
    attention_tiles = chunk_tokens // 8192
    expert_rows = chunk_tokens * 8
    for chunk in range(1, last_chunk + 1):
        for rank in (0, 1):
            suffix = Path(f"rank{rank}") / f"chunk{chunk}"
            path, sample, signatures = device_sample(
                root, root / "prefill-traces" / suffix, root / "exports" / "prefill" / suffix, True)
            path_native = matched(signatures, "fusedinferattention")
            path_mixed = matched(signatures, "tokenprefillcarried")
            native = LAYERS if chunk == 1 else 0
            assert (count(path_native), count(path_mixed)) == (native, attention_tiles * LAYERS - native -
                    (LAYERS if chunk == 1 and host["native_first_16k"] else 0))
            packs = matched(signatures, "packlogicalkv" if compact else "packc8pages")
            gates = []
            for item in signatures:
                kind = normalized(item["type"] + item["name"])
                x_shape = tuple(map(int, re.findall(r"\d+", item["input"].split(";", 1)[0])))
                if ("groupedmatmul" in kind and x_shape == (expert_rows, 2048)
                        or "swiglu" in kind and x_shape == (expert_rows, 768)
                        or "dynamicquant" in kind and x_shape == (expert_rows, 384)):
                    gates.append(item)
            sample.update(gate_candidates=gates, gate_device_ms=sum(item["ms"] for item in gates))
            for probe in ("swiglu", "dynamicquant"):
                if gate_half:
                    stages = [row for row in gates if probe in normalized(row["type"] + row["name"])
                              and "groupedmatmul" not in normalized(row["type"] + row["name"])]
                    assert count(stages) == LAYERS, (rank, chunk, probe, gates)
            assert count(packs) == (LAYERS if candidate and chunk == last_chunk else 0), (rank, chunk, packs)
            sample.update(rank=rank, chunk=chunk, pack_ms=sum(row["ms"] for row in packs),
                          pack_signatures=packs, task_path=str(path.relative_to(root)))
            prefill.append(sample)
            print("FLAGOS_C8_PREFILL_EXPORTED", chunk, rank, sample["pack_ms"], flush=True)

    decode = []
    for step in STEPS:
        for rank in (0, 1):
            suffix = Path(f"rank{rank}") / f"step{step}"
            path, sample, signatures = device_sample(
                root, root / "traces" / "optimized" / suffix, root / "exports" / "decode" / suffix, False)
            reductions = count(matched(signatures, "hcomallreduce"))
            gathers = count(matched(signatures, "hcomallgather"))
            aiv = matched(signatures, "aivallreduce")
            sample.update(tp_reductions=reductions, tp_gathers=gathers,
                          aiv_reduce_calls=count(aiv), aiv_signatures=aiv)
            fast_qk = matched(signatures, "qkropebyhead")
            orig_qk = matched(signatures, "splitqkvrmsnormrope")
            sample.update(original_qk_calls=count(orig_qk))
            sample.update(qk_by_head_calls=count(fast_qk),
                          qk_by_head_ms=sum(row["ms"] for row in fast_qk))
            reads = matched(signatures, "fusedinferattention")
            sample.update(cache_read_calls=count(reads))
            has_int8_cache = all("INT8" in row["input_dtypes"].split(";") for row in reads)
            sample.update(int8_cache=bool(reads) and has_int8_cache == candidate)
            writes = matched(signatures, "updatelogicalkv" if compact else "writec8token")
            sample.update(cache_write_calls=count(writes))
            sample.update(rank=rank, step=step, task_path=str(path.relative_to(root)),
                          cache_read_ms=sum(row["ms"] for row in reads),
                          cache_write_ms=sum(row["ms"] for row in writes),
                          read_signatures=reads, write_signatures=writes)
            decode.append(sample)
            print("FLAGOS_C8_DECODE_EXPORTED", step, rank, sample["cache_read_ms"], sample["cache_write_ms"], flush=True)


    coverage = []
    for row in decode:
        keys = ("rank", "step", "qk_by_head_calls", "original_qk_calls", "cache_read_calls", "cache_write_calls",
                "int8_cache", "tp_reductions", "tp_gathers", "aiv_reduce_calls")
        evidence = {name: row[name] for name in keys}
        evidence["full"] = (row["qk_by_head_calls"] == row["cache_read_calls"] == row["cache_write_calls"] == LAYERS
                            and row["original_qk_calls"] == 0 and row["int8_cache"])
        coverage.append(evidence)
    eligible = {step for step in STEPS if {x["rank"] for x in coverage if x["step"] == step and x["full"]} == {0, 1}}
    assert eligible, coverage
    decode = [x for x in decode if x["step"] in eligible]
    value = dict(completed=True, arm=host["arm"], host_sha256=digest(host_path),
                 decode_coverage=coverage, fully_paired_steps=sorted(eligible),

                 pack_ms_last_chunk=mean(row["pack_ms"] for row in prefill if row["chunk"] == last_chunk),
                 decode_read_ms_per_step=mean(row["cache_read_ms"] for row in decode),
                 decode_write_ms_per_step=mean(row["cache_write_ms"] for row in decode),
                 decode_ms_per_step=average(decode, "kernel_ms"),
                 prefill=prefill, decode=decode)
    output.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print("FLAGOS_C8_EXPORT_COMPLETE", host["arm"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
