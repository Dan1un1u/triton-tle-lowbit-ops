"""Localize differences to floating PV on matched states, never use task answers."""

from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path

from campaign import parts
from layer_plan import select
from quality_matrix import signature
from score import read, pointer, tensor_rows, check_cfg
from shadow_stats import statistics


# Only the 64 calibration prompts determine eligibility. The other
# 1,563 inputs describe the risk; they are not an independent test.
BASE = [15, 32, 34, 36]
TAIL9 = [15, 22, 24, 25, 26, 27, 28, 30, 32, 34, 36, 37, 39]


def protect(info):
    return sorted(
        set(BASE)
        | {int(k) for k, r in info["pilot"].items() if r["at_or_above_1pct"] >= 3}
    )


def locate(folder, label, summary, long_only=False):
    pilot = {
        r["input_token_sha256"] for r in read(pointer(folder, "qaPilot"))["retrieval"]
    }
    assert len(pilot) == 64
    inputs, flagged, sources = set(), set(), set()
    by_arm, loc, ctx, tag, heads = (Counter() for _ in range(5))
    by_layer = defaultdict(list)
    preset = defaultdict(list)
    passed = defaultdict(list)
    changes, divergent = [], []
    peak = (0, None)
    for ds, batch, _ in parts():
        if long_only and ds != "long":
            continue
        path = pointer(folder, f"{label}-{ds}{batch}")
        report = read(path)
        check_cfg(report, report["physical_board"])
        cfg = report["pv"]
        assert cfg["all_documents"] and signature(report) == summary["config"]
        assert report["retrieval_completed"]
        sources.add(sha256(path.read_bytes()).hexdigest())
        for item in report["retrieval"]:
            request = item["input_token_sha256"]
            assert request not in inputs
            inputs.add(request)
            for z in tensor_rows(path.parent, item):
                i, r, c = z["layer"], z["rank"], z["context"]
                arm = select(cfg, "guard", i, c)
                key = (i, r, c)
                err = z["l2"]
                assert len(z["heads"]) == 16
                by_layer[i].append(err)
                (preset if request in pilot else passed)[i].append(err)
                if z["flag_diff"]:
                    changes.append([i, r, c, z["flag_diff"], err])
                if z["max_row"] > peak[0]:
                    peak = (
                        z["max_row"],
                        dict(task=ds, layer=i, rank=r, context=c, tensor=err),
                    )
                if err < 0.01:
                    continue
                flagged.add(request)
                by_arm[arm] += 1
                tag[ds] += 1
                ctx[c] += 1
                loc[key] += 1
                k = max(range(16), key=z["heads"].__getitem__)
                heads[i, r, k] += 1
                if z["rejects"] or z["flag_diff"]:
                    divergent.append([i, r, c, z["rejects"], z["flag_diff"]])
    assert len(inputs) == summary["documents"]
    assert len(pilot & inputs) == (16 if long_only else 64)
    assert sources == set(summary["sources"])
    assert sum(loc.values()) == summary["all"]["matched_pv"]["at_or_above_1pct"]
    assert sum(z[3] for z in changes) == summary["changed_flags"]
    assert set(by_layer) == set(range(48))
    assert all(len(v) == 6 * len(inputs) for v in by_layer.values())

    def ordered(freq):
        return [list(key) + [val] for key, val in freq.most_common()]

    def summarize(group):
        return {
            i: statistics(values) for i, values in group.items() if max(values) >= 0.01
        }

    return dict(
        sources=sorted(sources),
        documents=len(inputs),
        with_tail=len(flagged),
        flagged=sum(loc.values()),
        by_task=dict(tag),
        by_context=dict(ctx),
        by_arm=dict(by_arm),
        locations=ordered(loc),
        peak_head_by_tensor=ordered(heads),
        flag_changes=changes,
        with_rejection=divergent,
        single_row_peak=peak,
        layers=summarize(by_layer),
        pilot=summarize(preset),
        rest=summarize(passed),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--prefix", default="fused")
    p.add_argument("--shadow", type=Path, required=True)
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--long-only", action="store_true")
    opt = p.parse_args()
    result = locate(opt.dir, opt.prefix, read(opt.shadow), opt.long_only)
    print(result["flagged"], result["with_tail"], result["locations"][:8])
    opt.save.write_text(
        json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
