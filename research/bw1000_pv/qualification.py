"""Check that two disjoint evaluation panels used one immutable BW1000 experiment.

This reader never sees prompts, answers or model files. It works on exported
manifests. The two panels remain separate, including confidence intervals.
"""
import argparse
import json
import statistics
from pathlib import Path

from next_stage import validate
from unseen import PRIMARY, SEAL, SEAL2

ROSTER = ("bf16", "native", "frozen", "v1119", "candidate")
SHARED = ("bus", "graph_mode", "arm", "sampling", "checks", "variant", "binary",
          "stage", "policy", "dataflow", "refinement", "quant", "aiter_prefill",
          "producer", "decode_pages", "decode_mv", "decode_route", "expert_next",
          "mixer", "producer_sha", "n_warmup","norm_router","hidden_qkv","wave_tail")


def load(folder, name):
    return json.loads((folder/(name+".json")).read_bytes())


def panel(folder, case_set, *, target="candidate"):
    assert target in ("candidate","bridge_natural")
    data = {arm: load(folder, target if arm=="candidate" else arm) for arm in ROSTER}
    std = data["candidate"]["rows"]
    ids = [x["request"] for x in std]
    assert len(ids) == len(set(ids)) == 384
    for arm, record in data.items():
        validate(record)
        cfg = record["config"]
        assert cfg["case_set"] == case_set
        assert cfg["arm"] == ("pv" if arm in ("v1119", "candidate") else arm)
        if arm == "v1119":
            assert cfg["variant"] == 1119 and not cfg.get("refinement") and not cfg.get("dataflow")
        if arm == "candidate":
            assert cfg["dataflow"] and cfg["refinement"] and cfg["decode_mv"]
            assert any(k in cfg for k in ("norm_router","hidden_qkv","wave_tail"))==(target=="bridge_natural")
            assert cfg["binary"] == data["v1119"]["config"]["binary"]
        assert [(x["request"], x["domain"]) for x in record["rows"]] == [
            (x["request"], x["domain"]) for x in std]
    assert len({x["config"]["bus"] for x in data.values()}) == 1
    return data


def aligned(old, extra):
    for arm in ROSTER:
        for key in SHARED:
            assert old[arm]["config"].get(key) == extra[arm]["config"].get(key), (arm, key)
    seen = {x["request"] for x in old["candidate"]["rows"]}
    unseen = {x["request"] for x in extra["candidate"]["rows"]}
    assert not seen.intersection(unseen), "Independent panel reuses inputs"


def verify_pair(first, second, *, series=1):
    if not __debug__:
        raise RuntimeError("Use unoptimized Python")
    a, b = (load(d, "manifest") for d in (first, second))
    assert a["source"] == b["source"] and a["board"] == b["board"]
    assert series in (1,2)
    target="candidate" if series==1 else "bridge_natural"
    old=panel(first,PRIMARY,target=target)
    extra=panel(second,SEAL if series==1 else SEAL2,target=target)
    if series==2:
        aligned(panel(first,PRIMARY),panel(second,SEAL2))
    aligned(old, extra)
    return old, extra


def sensitivity(data):
    """Retain all runs. Check sensitivity to dropping any single 64-item shard."""
    def point(group):
        stats = {}
        for arm in ROSTER:
            rows = [x for x in data[arm]["rows"] if x["shard"] in group]
            stats[arm] = {k: statistics.fmean(x[k] for x in rows)
                          for k in ("wall_s", "prefill_s", "decode_s", "correct")}
        out = stats["candidate"]
        def gain(k):
            return stats["bf16"][k]/out[k]
        return dict(speed=gain("wall_s"), prefill=gain("prefill_s"), decode=gain("decode_s"),
                    native_pp=(out["correct"]-stats["native"]["correct"])*100,
                    saved_1119_ms=(stats["v1119"]["wall_s"]-out["wall_s"])*1000)
    shards = set(range(6))
    one = [point([i]) for i in range(6)]
    rest = [point(shards-{i}) for i in range(6)]
    return dict(shards=one, leave_one_out={k: [f(x[k] for x in rest) for f in (min, max)] for k in rest[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("--series",type=int,choices=(1,2),default=1)
    a = parser.parse_args()
    from next_check import check
    for folder in (a.original, a.holdout):
        check(folder)
    pair = verify_pair(a.original, a.holdout,series=a.series)
    print(json.dumps({label: sensitivity(x) for label, x in zip(("original", "holdout"), pair)}, indent=2))


if __name__ == "__main__":
    main()
