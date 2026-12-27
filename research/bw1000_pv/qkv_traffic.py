"""Paired screen for the QKV producer. A faster but changed byte disqualifies the layout."""
import math
from statistics import median


def bounds(values):
    """Inverted two-sided sign test. Does not account for timing drift."""
    vals = sorted(values)
    n = len(vals)
    cut = -1
    tail = 0
    for i in range(n//2):
        tail += math.comb(n,i)
        if 2*tail > 0.05 * (1 << n):
            break
        cut = i
    if cut < 0:
        raise ValueError("Not enough paired timing samples")
    return [vals[cut],vals[-cut-1]]


def review(data):
    assert data["complete"] and data["synthetic"]
    tables = {}
    for row in data["tests"]:
        tp, clock, cases = row["slot_type"], row["times"], row["check"]
        assert row["rows"] == 8192 and row["pages"] >= 514 and tp not in tables
        assert clock["graph_replay_verified"] and clock["graph_batch"] == 4
        series = clock["samples_us"]
        assert set(cases) == set(series) == set(clock["median_us"])
        assert {"round","control"} <= set(cases)
        out = tables[tp] = {}
        for name,t in cases.items():
            s = series[name]
            assert all(math.isfinite(v) and v > 0 for v in s)
            assert math.isclose(median(s),clock["median_us"][name],rel_tol=1e-6)
            assert set(t["implementation_l2"]) == set("qkv")
            assert all(v>=0 and math.isfinite(v) for v in t["implementation_l2"].values())
            valid = (t["all_page_bytes_exact"] and t["query_exact"]
                     and max(t["implementation_l2"].values()) < .01)
            if name in ("round","control"):
                assert valid
            if name!="control":
                assert len(t["binary"]["sha256"])==64
            delta = [a-b for a,b in zip(series["round"],s,strict=True)]
            out[name] = dict(exact=valid,median_us=median(s),net_us=median(delta),
                             confidence_us=bounds(delta),wins=sum(x>0 for x in delta))
    assert set(tables)=={"torch.int32","torch.int64"}
    assert len({frozenset(t) for t in tables.values()}) == 1
    return tables


if __name__=="__main__":
    import json
    import sys
    from pathlib import Path
    print(json.dumps(review(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
