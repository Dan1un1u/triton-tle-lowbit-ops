"""Extract per-chunk native dispatches and time from a separate profiled request."""
import argparse
import json
import statistics
from pathlib import Path


def summarize(path):
    with path.open() as stream:
        events = json.load(stream)["traceEvents"]
    cut, = [e["ts"] for e in events if e.get("name") == "FLAGOS_S5000_DECODE_BEGIN"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel" and e["ts"] < cut),
                     key=lambda x:x["ts"])
    patterns = {"writer": "fused_writeback(", "stage": "_musa_prefill_pack_paged_kv",
                "history": "history_q160_cached_anchor", "tail": "causal_q96_one_producer"}
    raw = {k: [round(e["dur"], 4) for e in kernels if v in e["name"]] for k,v in patterns.items()}
    result = {"prefill_kernel_sum_ms": sum(e["dur"] for e in kernels)*1e-3, "prefill_matches": {},
              "units": "us", "includes_profiler": True}
    for k, samples in raw.items():
        stats = {}
        assert len(samples) == 192, (k, len(samples))
        for i in range(4):
            chunk = samples[i*48:(i+1)*48]
            stats[(i+1)*8192] = dict(total=sum(chunk), median=statistics.median(chunk), raw=chunk)
        result["prefill_matches"][k] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    summary = summarize(args.trace)
    for k, v in summary["prefill_matches"].items():
        print(k, [round(i["total"] / 1000., 2) for i in v.values()])
    args.result.write_text(json.dumps(summary, indent=2))
