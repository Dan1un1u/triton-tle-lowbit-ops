"""Post-evaluation checks for a fixed EF contrast, with no token data.

Use the same observed questions in every breakdown. These summaries cannot
replace rerunning one question under another allocator or estimate independent
replications. Do not feed this report back into the evaluation policy.
"""
from collections import defaultdict
import json
from pathlib import Path

from decompose import aligned, load
from stats import compare

ROOT = Path(__file__).resolve().parent / "evidence"


def group(indices, data, label):
    result = defaultdict(lambda: dict(n=0, lost=0, gained=0, net=0))
    for i in indices:
        before = int(data["E"][i]["correct"])
        after = int(data["F"][i]["correct"])
        rec = result[label(i)]
        rec["n"] += 1
        rec["lost"] += int(after < before)
        rec["gained"] += int(after > before)
        rec["net"] += after - before
    return dict(sorted(result.items()))


def summarize(folder):
    d = load(folder)
    ix, domains, y = aligned(d, "ABEF")
    assert len(ix) in (384, 576)
    result = compare(domains, y["E"], y["F"])["by_domain"]["lookup"]
    subset = [i for i in ix if d["E"][i]["task"] == "lookup"]
    assert len(subset) == result["n"]
    views = {}
    for name, label in {
        "slot": lambda i: d["E"][i]["slot"],
        "order": lambda i: "E_first" if int(d["E"][i]["seq"]) < int(d["F"][i]["seq"]) else "F_first",
        "window": lambda i: str(i // 96 + 1),
        "baseline_correct_AB": lambda i: d["A"][i]["correct"] + d["B"][i]["correct"],
    }.items():
        views[name] = group(subset, d, label)
        for metric in ("n", "lost", "gained"):
            assert sum(z[metric] for z in views[name].values()) == result[metric]
    assert len(views["window"]) == len(ix)//96
    assert all(z["n"] == len(subset) // len(views["window"]) for z in views["window"].values())
    assert set(views["slot"]) == set("0123")
    assert set(views["order"]) == {"E_first", "F_first"}
    rec = json.loads((folder / "retrieval.json").read_bytes())
    changed = rec["steps"]["EF"]
    primary = rec["primary"]
    ordered = primary["F"]["fields"] - primary["E"]["fields"]
    assert ordered == changed["stable_em_net_fields"] + changed["flip_em_net_fields"]
    for key in ("lost", "gained"):
        assert result[key] == changed[key]["n"] == sum(changed[key]["wrong_fields"])
    return dict(lookup=result, slices=views, ordered_net=ordered,
                one_wrong={k:changed[k]["wrong_fields"][1] for k in ("lost","gained")})


def both():
    return {tag:summarize(ROOT / tag) for tag in ("diagnosis","confirmation")}


if __name__=="__main__":
    assert __debug__
    print(json.dumps(both(), indent=2, allow_nan=False))
