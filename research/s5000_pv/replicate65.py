"""Within-configuration output reproducibility, always on the original prompts.

These comparisons concern identity and scores only. Never pool timings or
treat replays of the same questions as additional test data.
"""
from pathlib import Path
import json
from stage35 import validate

DATA = Path(__file__).resolve().parent / "evidence"
PAIRINGS = {
    "bf16": [("post44","bf16"), ("cross44","bf16")],
    "frozen": [("post44","frozen"), ("adj44","frozen"), ("paired3","frozen"), ("cross44","frozen")],
    "matched": [("model51","matched"), ("cross44","matched")],
    "candidate": [("adj44","candidate"), ("paired3","candidate"), ("model51","r44"), ("cross44","candidate")],
}
SAME = ("vllm","torch","triton","arm","writer","guard","guard_error","fp16_hashes",
        "active_fp8","active_fp16")


def read_arm(folder,study,key):
    s = json.loads((folder / (study+"-summary.json")).read_bytes())
    meta = s["metadata"][key]
    path = folder / meta["file"]
    assert path.parent == folder
    record,rows = validate(path,s["section"])
    assert record == meta
    assert (key == "bf16") == (record["arm"] == "bf16")
    if key in ("candidate","double","r44"):
        assert record["active_fp8"] == 135 and record["writer"]
    if key == "matched":
        assert record["active_fp8"] == 0 and record["writer"]
    if key == "frozen":
        assert record["mode"] == "frozen" and record["arm"] == "portable"
    return record,rows


def counts(a,b):
    assert len(a) == len(b) and len(a) > 0
    assert all(x["input_hash"] == y["input_hash"] and x["domain"] == y["domain"] for x,y in zip(a,b))
    out = {}
    for tag in ("all","hotpot","squad","lookup"):
        pairs = [(x,y) for x,y in zip(a,b) if tag == "all" or x["domain"] == tag]
        same = gain = loss = change = 0
        extra = 0.
        for x,y in pairs:
            exact = x["output_hash"] == y["output_hash"]
            metric = "fields" if x["domain"] == "lookup" else "token_f1"
            if exact:
                assert x["correct"] == y["correct"] and x[metric] == y[metric]
            same += exact
            gain += y["correct"] > x["correct"]
            loss += y["correct"] < x["correct"]
            change += y[metric] != x[metric]
            extra += y[metric] - x[metric]
        out[tag] = dict(n=len(pairs), identical_tokens=same, gain_em=gain,
                        loss_em=loss, secondary_changed=change)
        if tag != "all":
            out[tag].update(secondary=metric, delta_pp=100*extra/len(pairs))
    return out


def compare(folder):
    out = {}
    def check(name,anchor,repeat,depth=False):
        initial,x = read_arm(folder,*anchor)
        later,y = read_arm(folder,*repeat)
        assert initial["file"] != later["file"]
        fields = SAME + (() if depth or anchor[1] == "matched" else ("variant","fp8_hashes"))
        for k in fields:
            assert initial.get(k) == later.get(k), (anchor,repeat,k)
        if depth:
            assert initial["fp8_hashes"] != later["fp8_hashes"]
        out[name] = dict(earlier_file=initial["file"], compared_file=later["file"],
                         boards=[initial["gpu"],later["gpu"]], depth_control=depth,
                         scores=counts(x,y))
    for key,runs in PAIRINGS.items():
        for pair in runs:
            check(key+"-"+pair[0], ("stage44",key),pair)
    check("candidate-extra", ("extra44","candidate"), ("hold64","r44"))
    check("depth", ("same52","double"), ("same52","candidate"),True)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    result = compare(DATA)
    (DATA / "replicate65.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    for title,data in result.items():
        print(title, data["boards"], data["scores"]["all"])
