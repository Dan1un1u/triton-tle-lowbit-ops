"""Validate the evidence for the performance-only 910C fixed P experiment."""
from pathlib import Path
from statistics import median
import json

from audit_optimized import check


def main():
    root = Path(__file__).resolve().parent
    reference = json.loads((root / "shared_results.json").read_text())["512fast"]
    results = json.loads((root / "throughput_results.json").read_text())
    assert set(results) == {"static", "carry", "stream", "overlap", "chain", "half",
                            "lookahead", "deep", "dual", "repeat"}
    for name, report in results.items():
        error = check(report, reference)
        assert report["hardware"]["logical_die"] == 12
        for rank, row in report["ranks"].items():
            assert row["checks"]["normal"]["rejects"] == 0
            assert row["checks"]["forced_fallback"]["rejects"] > 0
            assert row["candidate_captures"] > 0
            times = row["medians_ms"]
            for field, samples in row["samples_ms"].items():
                assert len(samples) == 24 and 0 < median(samples) == times[field]
            trial = times["complete_paged_int8_pv"]
            for control in ("s8", "cann"):
                base = row["samples_ms"][f"complete_{control}"]
                probe = row["samples_ms"]["complete_paged_int8_pv"]
                saved = [x - y for x, y in zip(base, probe)]
                summary = row["paired_savings"][control]
                assert summary["faster_pairs"] == sum(t > 0 for t in saved)
                assert summary["median_saved_ms"] == median(saved)
            print(name, rank, f"{trial:.4f} ms", f"max impl L2 {error:.6%}",
                  f"vs C8 {times['complete_s8']/trial:.4f}x",
                  f"vs CANN {times['complete_cann']/trial:.4f}x")
        profiles = report["ranks"]["0"]["profiles"]
        assert "FusedInferAttentionScore" in profiles["cann"]["PipeUtilization"]["kernels"]
        # Fixed 8K/32K workload. The half-page variant writes fewer masked QK scores.
        # 1024 query/head tiles, 49..64 bands per tile, 32 KiB per partial.
        kernels = profiles["paged_int8_pv"]["MemoryAccess"]["kernels"]
        kernel, = kernels.values()
        count = sum(range(49, 65)) * 64 if name == "static" else 1024
        scores_kb = sum(range(193, 257)) * 16 * 32
        if name.startswith("half"):
            scores_kb = sum(range(385, 513)) * 8 * 16
        assert kernel["median_counters"]["aic_L0C_to_GM_datas(KB)"] == scores_kb + 32 * count


if __name__ == "__main__":
    main()
