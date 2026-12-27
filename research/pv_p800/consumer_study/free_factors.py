"""Price the *combination* of consumer choice and free gain selection.

Within a KV head, a method applies to every 64-row group but the gain it
produces can depend on the group. The relaxation can see the true error and
switch method for each calibration request independently. It never splices
pieces of different heads or panels into a lower cost within that head.
Only summary counts are used. There is no new device policy to run.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from region_bank import E,read,CRITERIA,choices
from fit_clock import save
from gain_score import ALL,NAMES,load,series
from ceiling import RELAX
from grouped_scales import MODES
from interval_oracle import optimum
from reach import PRICE,necessary

C=Path(__file__).resolve().parent
METHODS=(("unchanged",("flat",)),
         ("producer",("flat","offline","sample","factor","head8","head16","head32")),
         ("future",("flat","offline","sample","factor","head8","head16","head32","oracle")))
RULES=(("strict",7,CRITERIA),("layer",7,RELAX),("all",len(ALL),RELAX))


def minimum(cost,select):
    """One nonnegative whole-head squared error per request and window."""
    assert cost.ndim==5 and cost.shape[:2]==(48,len(ALL))
    assert np.isfinite(cost).all() and np.min(cost)>=0.
    assert len(set(select))==len(select)>0
    return cost[:,:,select].min(axis=2,keepdims=True)


def census(src,n,rules,coupled=False):
    blocks=[series(src,i,"best",slice(n)) for i in range(96)]
    count=[]
    tokens=[]
    for i in range(48 if coupled else 96):
        pair=(blocks[i],blocks[i+48]) if coupled else (blocks[i],)
        links,ok,cost=choices(pair,"history" if coupled else "lone",rules)
        size,loc=optimum((links&63).sum(1),cost,ok)
        use=links[list(loc)].T
        assert size==int((use&63).sum())
        count.append(size)
        tokens.append(use.tolist())
    return dict(total=sum(count),per_slot=count,witness=tokens)


def compute():
    base=load(E/"consumer_gain_cost.npz")
    with np.load(E/"consumer_groups.npz",allow_pickle=False) as g:
        assert np.array_equal(base["count"],g["count"])
        pool={k:np.concatenate((base[k],g[k]),axis=2) for k in ("cost0","cost1")}
    history=read(E/"consumer_reach.json")
    allowance=history["slack"]["after"]
    target=history["cap_ms"]
    cases={}
    for tag,methods in METHODS:
        idx=[(NAMES+MODES).index(name) for name in methods]
        assert "row" not in methods and all(not m.startswith("panel") for m in methods)
        data=dict(power=base["power"],count=base["count"],modes=("best",))
        for k,a in pool.items():
            data[k]=minimum(a,idx)
        cases[tag]={}
        for label,n,rules in RULES:
            free=census(data,n,rules)
            linked=census(data,n,rules,True)
            assert linked["total"]<=free["total"]
            for entry in free,linked:
                entry["budget"]=necessary(entry["total"],allowance,target)
                entry["required_us"]=(target-allowance)*1000/entry["total"]
            cases[tag][label]=dict(loose=free,history=linked)
    for label,n,rules in RULES:
        for key in ("loose","history"):
            t=[cases[name][label][key]["total"] for name,_ in METHODS]
            assert sorted(t)==t
    for key,ref in (("loose",1129),("history",697)):
        assert cases["unchanged"]["strict"][key]["total"]==ref
    assert cases["unchanged"]["layer"]["loose"]["total"]==2773
    return dict(arms=cases,cap_ms=target,slack=allowance,price=PRICE)


def document(data):
    lines=["# 如果每个 KV 头都能免费选择行补偿","",
         "这是联合放宽。每层、每个长分块、每个 KV 头各选一个固定窗口。所有输入共用相同窗口，但允许每次看到整头真实输出误差后免费更换补偿方法。"
         "一次决策覆盖该头全部抽样消费者。另算一次把两个长分块的共同完整历史绑定的结果。没有引入两种 V，也未改变一次矩阵调用的恢复倍率数。","",
         "对每个窗口和输入，先取该头各方法归一化后的最小误差平方和。四头输出不重叠，按头加总后再同层预算比较。"
         "这样对每次输入最有利的头级方法组合可以同时实现，给定这项额外能力的最多面板数可以精确求出。"
         "每个方法都在完整的一段上评分，保留了不同面板误差的交叉项。","",
         "原方案固定 64 行共享。上游任选加入离线、192 点、两者组合及 8、16、32 行一次性组补偿。预知将来再加入全历史行能量。"
         "逐面板多倍率、重新排列物理行、未试过的补偿函数、任意位置和不同片上接口均不在这次枚举中。","",
         "| 输入约束 | 允许的方法 | 最多面板，历史绑定 | 最多面板，独立 | 条件上界 ms | 距目标至少差 ms | 所需每面板系数 µs |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for label,title in (("strict","七组，原保护"),("layer","七组，层 1%"),("all","十组，层 1%")):
        for tag,key in (("unchanged","原方案"),("producer","上游任选"),("future","预知将来")):
            group=data["arms"][tag][label]
            free=group["loose"]
            budget=free["budget"]
            lines.append(f"| {title} | {key} | {group['history']['total']} | {free['total']} | {budget['with_no_excess']:.3f} | {budget['required']:.3f} | {free['required_us']:.2f} |")
    lines+=["",f"时间列均按更宽松的独立选区计。沿用每面板 {data['price']*1000:.0f} µs 加上逐层截距合计 {data['slack']:.3f} ms 的条件。"
            f"目标 {data['cap_ms']:.2f} ms。最后一列给出截距不变、没有核外收益时，需要把每面板系数至少提高到多少才可能达标。","",
            "数量上界只对应指定离散窗口网格、方法集合与抽样行。时间上界还要求所有未计时位置都服从实测不等式、补偿免费且不改变其他环节。"
            "若额外时间减少来自改调度、改变修复量或其他模块，就应单独测出这部分。不得把本表算作新候选的实测值。","",
            "[时延条件](REACH.md) · [真实查表误差](PHASE.md) · [选择程序](free_factors.py) · [各层证据](../evidence/consumer_free_factors.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--build",action="store_true")
    arg=p.parse_args()
    assert __debug__
    result=compute()
    text=document(result)
    path=E/"consumer_free_factors.json"
    if arg.build:
        save(path,result)
        (C/"FREE_FACTORS.md").write_bytes(text.encode())
    else:
        assert read(path)==result and (C/"FREE_FACTORS.md").read_text(encoding="utf-8")==text
    print("\n".join(text.splitlines()[10:18]))
