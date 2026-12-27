"""Precision cost of screening on a subset of this panel, without replacement.

This is a finite-cohort diagnostic, not a population confidence interval.
Use one set of sampled question IDs for all 4 lengths and both arms.
"""
from pathlib import Path
import json
import sys
from collections import Counter
from length_driver import CONTEXTS
from score_panel import DOMAINS


def diagnostics(data,candidate=None,repeats=10000,seed=19832):
    import numpy as np
    rng=np.random.default_rng(seed)
    meta=data["meta"]
    measured=data["measure"]
    if candidate is None:
        candidate=next((key for key in ("prefix-live-local","prefix-live-io") if key in measured),"prefix-live-wide")
    a=measured[candidate]["samples"]
    w=measured["w8a8"]["samples"]
    assert len(a)==len(w)==len(meta)==384*4 and repeats>=100
    groups={}
    for i,row in enumerate(meta):
        key=row[2]
        if key not in groups:
            groups[key]=(row[1],{})
        assert groups[key][0]==row[1] and row[3] not in groups[key][1]
        groups[key][1][row[3]]=i
    assert Counter(x[0] for x in groups.values())==dict(zip(DOMAINS,(192,96,96)))
    differences={task:np.asarray([x[0]-y[0] for x,y in zip(a,w)],dtype=np.float64)[
                np.array([[m[n] for n in CONTEXTS] for k,m in groups.values() if k==task])]
                for task in DOMAINS}
    total,expanded=resample(differences,rng,repeats,(48,96,144,192,240,288,312,336,360,372,384))
    trials={k:expanded[k] for k in (48,96,192)}
    joint={}
    for k,draws in expanded.items():
        worst=np.max(np.abs(draws-total[None,:]),axis=1)
        joint[str(k)]=dict(q95_abs_pp=100*float(np.quantile(worst,.95,method="higher")),
                           within_1pp=float(np.mean(worst<=.01+1.e-13)),
                           within_3pp=float(np.mean(worst<=.03+1.e-13)))
    assert joint["384"]["q95_abs_pp"]<1.e-10
    out={}
    for i,n in enumerate(CONTEXTS):
        target=total[i]
        f=data["results"]
        assert abs((f[candidate][str(n)]["macro"]-f["w8a8"][str(n)]["macro"])-target)<1.e-12
        estimates=stats(i,target,trials)
        out[str(n)]=dict(target_pp=100*float(target),subsets=estimates)
    return dict(repeats=repeats,seed=seed,candidate=candidate,observed=out,joint=joint)


def resample(differences,rng,repeats,sizes=(48,96,192)):
    import numpy as np
    size=next(iter(differences.values())).shape[1]
    assert len(set(sizes))==len(sizes) and all(0<k<=384 and k%4==0 for k in sizes)
    trials={k:np.zeros((repeats,size)) for k in sizes}
    total=np.zeros(size)
    for task,expected in zip(DOMAINS,(192,96,96)):
        diffs=differences[task]
        assert diffs.shape==(expected,size)
        total+=diffs.mean(axis=0)/len(DOMAINS)
        for start in range(0,repeats,128):
            end=min(repeats,start+128)
            order=np.argsort(rng.random((end-start,len(diffs))),axis=-1)
            prefix=diffs[order].cumsum(axis=1)
            for k in sizes:
                q=len(diffs)*k//384
                trials[k][start:end]+=prefix[:,q-1]/(q*len(DOMAINS))
    return total,trials


def stats(i,target,trials):
    import numpy as np
    estimates={}
    for k,x in trials.items():
        dif=x[:,i]-target
        estimates[str(k)]=dict(q95_abs_pp=100*float(np.quantile(np.abs(dif),.95,method="higher")),
                within_1pp=float(np.mean(np.abs(dif)<=.01+1.e-13)),
                within_3pp=float(np.mean(np.abs(dif)<=.03+1.e-13)))
    return estimates


def prior(ledger,repeats=10000,seed=19832):
    """Apply the same design to the 32K-only stage before length experiments."""
    import numpy as np
    rows=ledger["observations"]
    assert len({r["meta"]["input_hash"] for r in rows})==len(rows)==384
    changes={}
    for task in DOMAINS:
        pairs=[r["measurements"] for r in rows if r["meta"]["domain"]==task]
        changes[task]=np.asarray([m["early-flags"]["correct"]-m["w8a8"]["correct"]
                                  for m in pairs],dtype=float).reshape(-1,1)
    total,trials=resample(changes,np.random.default_rng(seed),repeats)
    return dict(seed=seed,repeats=repeats,target_pp=100*float(total[0]),
                candidate="early-flags",reference="w8a8",
                gains_losses={k:[int((v>0).sum()),int((v<0).sum())] for k,v in changes.items()},
                subsets=stats(0,total[0],trials))


def tables(result):
    rows=["# 日常抽多少题合适","",
          "对正式样本中的每个问题保留两种模型和四种长度的配对关系，从 384 题中按任务分层、不放回抽样 10,000 次。每轮各取 48、96、192 题，保持 2∶1∶1 配比。分别计算三项任务等权命中率的自研与原生 W8A8 之差，减去相同长度的 384 题全量差值。","",
          "| 输入 | 384 题命中率差 | 抽题数 | 绝对偏差 P95 | 偏差 ≤1 个百分点 | 偏差 ≤3 个百分点 |",
          "|---|---:|---:|---:|---:|---:|"]
    for n,g in result["observed"].items():
        for k,v in g["subsets"].items():
            rows.append(f'| {int(n)//1024}K | {g["target_pp"]:+.2f} pp | {k} | {v["q95_abs_pp"]:.2f} pp | {v["within_1pp"]:.1%} | {v["within_3pp"]:.1%} |')
    rows+=["","## 如果四个长度都要可信","",
           "同一次抽样取四个长度中最大的绝对偏差。下表统计这个最大偏差的 P95 和四档同时落在给定范围内的比例。最右列以一次四档全量自然生成的请求总时长为 100%，按分层样本比例估算期望请求成本。启停、预热及评分另计。","",
           "| 不同题数 | 每套请求数 | 最大偏差 P95 | 四档均在 1 个百分点内 | 四档均在 3 个百分点内 | 请求成本 |",
           "|---:|---:|---:|---:|---:|---:|"]
    for k,s in result["joint"].items():
        n=int(k)
        rows.append(f'| {k} | {n*4} | {s["q95_abs_pp"]:.2f} pp | {s["within_1pp"]:.1%} | {s["within_3pp"]:.1%} | {n/384:.1%} |')
    rows+=["","pp 表示百分点。该表衡量减少题量会带来多大的抽样波动，只对当前题库有意义。没有模拟模型本身的重跑差异，也无法估算未见题的正确率。这里的比例与单算子 PyTorch L2 门槛无关。",
           "","真实任务间相关性和四个长度的联合区间另见[正式对照](RESULTS.md)。[重抽样结果](../evidence/prefix_budget.json)"]
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3
    doc=diagnostics(json.loads(Path(sys.argv[1]).read_bytes()))
    out=Path(sys.argv[2])
    assert not out.exists() and not out.with_suffix(".md").exists()
    out.write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    out.with_suffix(".md").write_bytes(tables(doc).encode())
