"""CPU-only checks for a redacted 384 request result.

This binds the printed numbers to the recorded experiment. To verify the
underlying measurements on the private server, run study_protocol.py and
robustness.py on the original logs before exporting the two summaries.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from robustness import COUNTS, TIMES
from study_protocol import stamp, PRIMARY, SEAL3, reserve


def near(a,b):
    if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9):
        raise ValueError(f"inconsistent aggregates {a:g} and {b:g}")


def fraction(task,n):
    assert task["n"]==n and type(task["hits"]) is int and 0<=task["hits"]<=n
    near(task["em"],task["hits"]/n)
    return task["hits"]


def validate_quality(tasks):
    hits=sum(fraction(tasks[k],n) for k,n in COUNTS.items())
    assert hits==fraction(tasks["all"],sum(COUNTS.values()))


def bind(lock,agg,blocks,panel):
    assert panel in ("primary","independent") and agg["name"]==panel
    assert lock["primary"]==PRIMARY and lock["independent"]==reserve(lock["identity"])!=PRIMARY
    assert lock["target"]==2.1 and lock["requests_per_set"]==384 and lock["require_s296_output_match"]
    identity=lock["identity"]
    assert agg["protocol"]==blocks["selection"]==stamp(lock)
    assert identity["source"]==agg["study"]==blocks["study"]==agg["manifest"]["study"]
    assert lock[panel]==agg["manifest"]["case_set"]==blocks["case_set"]
    assert agg["replays"]==127 and agg["bf16"]==dict(aiter_prefill=192,
             aiter_graph={"1:10005+20000":48},solution={"1":"10005+20000","8192":"13001+23001"})
    candidate=identity["candidate"]
    assert blocks["candidate"]==candidate and candidate.endswith("+cross")
    summary=agg["summary"]
    assert summary["draws"]==20000 and summary["n"]==384
    arms=summary["arms"]
    assert set(arms)=={"bf16","native","s296",candidate}
    assert agg["sequence_differences"]==384-summary["same_sequences"]
    assert agg["sequence_test"]==(agg["sequence_differences"]==0)
    for v in arms.values():
        validate_quality(v["tasks"])
        assert all(0<v["times"][t]["mean"]<600 for t in TIMES)
    for ctrl in ("s296","native","bf16"):
        pair=summary["pairs"][candidate+"_vs_"+ctrl]
        other=blocks["controls"][ctrl]
        for key in TIMES:
            base=arms[ctrl]["times"][key]["mean"]
            new=arms[candidate]["times"][key]["mean"]
            for item in (pair["speed"][key],other["seconds"][key]):
                near(item["ratio"],base/new)
                near(item["saved_ms"],(base-new)*1000)
            if ctrl=="s296":
                rec=agg["timing"][key]
                assert len(rec["blocks_of_16_ms"])==24 and len(rec["order_means_ms"])==2
                for k in ("blocks_of_16_ms","order_means_ms"):
                    near(fmean(rec[k]),(base-new)*1000)
                assert rec["blocks_faster"]==sum(k>0 for k in rec["blocks_of_16_ms"])
        for k,n in {**COUNTS,"all":384}.items():
            p=pair["tasks"][k]
            check=other["quality"][k]
            assert p["won"]==check["gains"] and p["lost"]==check["losses"]
            assert 0<=p["won"]+p["lost"]<=n and check["n"]==n
            assert p["won"]-p["lost"]==arms[candidate]["tasks"][k]["hits"]-arms[ctrl]["tasks"][k]["hits"]
            near(p["delta"],(p["won"]-p["lost"])/n)
        assert other["quality"]["all"]["matched_outputs"]==pair["identical_128"]
        if ctrl=="s296":
            assert pair["identical_128"]==summary["same_sequences"]
    return candidate


def render(lock,agg,blocks,panel):
    c=bind(lock,agg,blocks,panel)
    summary=agg["summary"]
    label="原有题组" if panel=="primary" else "独立留出题组"
    print(f"## {label} · 384 题\n")
    print("|模型|Prefill ms|Decode ms|整请求 ms|Hotpot /192|SQuAD /96|Lookup /96|总计 /384|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("bf16","native","s296",c):
        a=summary["arms"][arm]
        cells=[f'{a["times"][k]["mean"]*1000:.2f}' for k in TIMES]
        cells+=[str(a["tasks"][k]["hits"]) for k in ("hotpot","squad","lookup","all")]
        print("|"+arm+"|"+"|".join(cells)+"|")
    print("\n|对照|整请求加速|逐题配对 95% 区间|连续 16 题分块 95% 区间|净省 ms|答对率差，百分点及 95% 区间|完整序列相同|")
    print("|---|---:|---:|---:|---:|---:|---:|")
    def bounds(x):return f"{x[0]:.4f} 至 {x[1]:.4f}"
    for ctrl in ("bf16","native","s296"):
        pair=summary["pairs"][c+"_vs_"+ctrl]
        v=pair["speed"]["wall_s"]
        b=blocks["controls"][ctrl]["seconds"]["wall_s"]
        q=pair["tasks"]["all"]
        print(f'|{ctrl}|{v["ratio"]:.4f}×|{bounds(v["ratio_ci95"])}|{bounds(b["ratio_block_ci95"])}|'
              f'{v["saved_ms"]:.2f}|{100*q["delta"]:+.2f} [{100*q["ci95"][0]:+.2f}, '
              f'{100*q["ci95"][1]:+.2f}]|{pair["identical_128"]} / 384|')
    print()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("checks disabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",choices=["primary","independent"])
    for k in ("selection","aggregate","robust"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    render(*(json.loads(f.read_bytes()) for f in (a.selection,a.aggregate,a.robust)),panel=a.panel)
