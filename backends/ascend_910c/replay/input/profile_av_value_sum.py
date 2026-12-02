"""Isolate the V read done by INT8 AV zero-point correction."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from quant_attention import attention

from profile_av_qdq import CONFIG, SOURCE_SHA, digest, paired_times, profile, publish


def restore_tensor(spec):
    data = spec["data"]
    if data is None:
        return torch.empty_strided(spec["shape"], spec["stride"], device="npu",
                                   dtype=getattr(torch, spec["dtype"]))
    if list(data.stride()) == spec["stride"]:
        return data.to("npu")
    size = 1 + sum((n - 1) * s for n, s in zip(spec["shape"], spec["stride"]))
    storage = torch.zeros(size, dtype=data.dtype)
    storage.as_strided(spec["shape"], spec["stride"]).copy_(data)
    return storage.to("npu").as_strided(spec["shape"], spec["stride"])


def main(original, results):
    assert digest(Path(attention.__file__)) == SOURCE_SHA
    baseline = json.loads((original / "report.json").read_text())
    snapshot = original / "replay-inputs.pt"
    assert digest(snapshot) == baseline["launch"]["snapshot_sha256"]
    saved = torch.load(snapshot, map_location="cpu", weights_only=True)
    tensors = [restore_tensor(spec) for spec in saved["tensors"]]
    args = [tensors[spec["tensor"]] if "tensor" in spec else spec["scalar"] for spec in saved["slots"]]
    index = {name: i for i, name in enumerate(saved["names"])}
    args[index["PV_INT8"]] = True
    get = lambda key: args[index[key]]
    assert get("BLOCK_K") == CONFIG["block_keys"] and get("BLOCK_Q") == CONFIG["block_queries"]
    tiles = (get("KEYS") + get("BLOCK_K") - 1) // get("BLOCK_K")
    kv_heads = get("KV_HEADS")
    batch = get("tables_ptr").shape[0]
    grid = (tiles, batch * kv_heads, 1)
    value_sums = torch.empty((batch * kv_heads, tiles, get("V_WIDTH")), dtype=torch.int32, device="npu")

    def provision_value_sum():
        attention._paged_value_sums[grid](
            get("v_ptr"), get("tables_ptr"), get("lengths_ptr"), value_sums,
            get("KEYS"), kv_heads, get("V_WIDTH"), get("V_STRIDE"), get("PACKED"),
            get("PAGE_SIZE"), get("PAGES"), get("V_PAGE_STRIDE"), get("TABLE_STRIDE"), tiles,
            get("BLOCK_K"), get("BLOCK_V"), get("DIRECT_NIBBLES"), num_warps=4,
        )

    with_sums = args.copy()
    with_sums[index["REUSE_VALUE_SUMS"]] = True
    with_sums[index["value_sums_ptr"]] = value_sums
    kernel = attention._attention[tuple(saved["grid"])]

    def original_av():
        return kernel(*args, **saved["options"])

    def prepared():
        return kernel(*with_sums, **saved["options"])

    def including_provision():
        provision_value_sum()
        return prepared()

    results.mkdir(parents=True, exist_ok=False)
    output = get("output_ptr")
    proof = original_av()
    original_binary = baseline["compiler"]["int8_av"]["files"][".npubin"]["sha256"]
    from hashlib import sha256
    assert sha256(proof.asm["npubin"]).hexdigest() == original_binary
    expected = output.clone()
    including_provision()
    torch.npu.synchronize()
    assert torch.equal(output, expected)
    del expected
    result = {"stages_fixed": "QK, weight quantization, AV INT8 and output numerical rules",
              "original_binary_sha256": original_binary, "bitwise_equal": True,
              "precomputed_table_bytes": value_sums.nbytes, "profiles": {}}
    publish(results, result, "vsum_correctness")
    arms = {"original_int8_av": original_av, "int8_av_with_cached_sum": prepared,
            "precompute_sum_only": provision_value_sum, "int8_av_including_precompute": including_provision}
    samples = paired_times(arms)
    result["median_ms"] = {name: median(times) for name, times in samples.items()}
    result["samples_ms"] = samples
    publish(results, result, "vsum_timing", result["median_ms"])
    for metric in ("PipeUtilization", "MemoryAccess"):
        result["profiles"][metric] = {}
        for label in ("original_int8_av", "int8_av_with_cached_sum", "precompute_sum_only"):
            op = "_paged_value_sums" if label == "precompute_sum_only" else "_attention"
            result["profiles"][metric][label] = profile(results, label, metric, arms[label], op)
        publish(results, result, "vsum_profile", {"metric": metric})
    publish(results, result, "vsum_done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    cfg = ap.parse_args()
    main(cfg.native, cfg.out)
