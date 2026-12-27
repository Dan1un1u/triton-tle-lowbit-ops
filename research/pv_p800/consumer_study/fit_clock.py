"""Optimize observed timeloss of *complete launch pairs*, not dot counts.

The finite oracle does not predict unmeasured alternative starts, binary
changes, more regular off-chip updates, or changes to later model inputs.
Time-optimized tables are only for independent confirmation, never defaults.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import math
from statistics import median

import numpy as np

from region_bank import E,ZERO,BINARY,read,packet,conflicts
from time_bank import schedule,check_words,reference_sequence,digest

C=Path(__file__).resolve().parent
FAMILIES=("off","current","same","history","lone","union")


def validate_item(doc,expected,packet_hash,fixed,rounds=9,*,pilot=False):
    i=doc["index"]
    assert doc["smoke"] is pilot and 96<=i<192
    assert doc["plans"]==packet_hash and doc["rounds"]==rounds
    assert doc["board"]==fixed["board"] and doc["binary"]==BINARY==fixed["k640"]
    trace=doc["graph"]
    assert trace["sequence_hash"]==digest(json.dumps(reference_sequence(i)).encode())
    assert trace["consumers"]==[[16,56]]*4 and trace["waves"]==[[0,192,8],[192,96,8]]
    z=doc["record"]
    assert z["source"]==expected["sources"][i-96] and z["before_after"]
    r=z["arms"]["127"]
    assert r["vs_capture"]==0 and r["invalid"]==z["zero"]["invalid"]==[0,0,0]
    for item in (z["zero"],r):
        assert len(item["marks"])==6 and all(len(m)==64 for m in item["marks"])
    words=expected["bank"][i-96]
    if pilot:
        active=expected["active"][i-96]
        sel=sorted({0,len(words)//2,len(words)-1,words.index(active) if active in words else 0})
        words=[words[j] for j in sel]
    check_words(i,words)
    wide=max(range(len(words)),key=lambda k:sum(w&63 for w in words[k]))
    assert trace["probes"][0]==wide
    assert trace["probes"][2]==(r["marks"][:3]==z["zero"]["marks"][:3])
    assert z["power"]>0 and 0<=r["error"]/z["power"]<.01**2
    return z["timing"]


def load_results(folders):
    source=read(E/"consumer_bank.json")
    packet_path=C/"region_inputs.json"
    p=read(packet_path)
    assert p==packet(source)
    formal=read(E/"prefix_live_local.json")["formal"]
    stamp=sha256(packet_path.read_bytes()).hexdigest()
    records={}
    for directory in folders:
        for f in directory.glob("slot-*.json"):
            d=read(f)
            i=d["index"]
            assert f.stem==f"slot-{i}" and i not in records
            validate_item(d,p,stamp,formal)
            records[i]=d
    assert sorted(records)==list(range(96,192))
    return [records[i] for i in sorted(records)]


def decode(idx,n,samples,rounds=9):
    """One absolute wall time per candidate per round. No pipe summation."""
    controls=[[] for _ in range(rounds)]
    table=np.zeros((rounds,n))
    tasks=list(schedule(idx,n,rounds))
    assert len(samples)==len(tasks)
    for (rep,k),value in zip(tasks,samples):
        assert type(value) is int and 0<value<1.e8
        if k<0:
            controls[rep].append(value)
        else:
            assert not table[rep,k]
            table[rep,k]=value
    table[:,0]=list(map(median,controls))
    assert np.isfinite(table).all() and (table>0.).all()
    return table/1.e6


def solve(bank,source,scores):
    # scores[slot][choice] is measured gain in ms. Separate independent
    # optima per slot from the coupled optimum per pair of slots.
    maps=[{tuple(t):i for i,t in enumerate(w)} for w in bank]
    assert all(m[ZERO]==0 for m in maps)
    def val(i,w):
        return float(scores[i][maps[i][tuple(w)]])
    selections={"off":[list(ZERO) for t in bank],"current":source["tables"]["current"]}
    for rule in ("same","history","lone"):
        options=source["rows"][rule]
        double=rule!="lone"
        picks=[]
        for i,t in enumerate(options):
            def key(row):
                gain=sum(val(i+48*j,b) for j,b in enumerate(row[:-1]))
                return -gain,row[-1],row[:-1]
            best=min(t["witnesses"],key=key)[:-1]
            assert len(best)==(2 if double else 1)
            picks.append(best)
        selections[rule]=[r for part in zip(*picks) for r in part]
    selections["union"]=[choices[int(np.argmax(s))] for choices,s in zip(bank,scores)]
    assert list(selections)==list(FAMILIES)
    for k,t in selections.items():
        if k=="same":
            assert t[:48]==t[48:]
        if k=="history":
            assert all((mask_diff(a,b)==0) for a,b in zip(t[:48],t[48:]))
    return selections


def mask_diff(a,b):
    from region_bank import panel_mask
    return sum((panel_mask(x)^panel_mask(y))&((1<<25)-1) for x,y in zip(a,b))


def values(bank,tables,v):
    return [float(v[i][choices.index(t)]) for i,(t,choices) in enumerate(zip(tables,bank))]


def summary(raw,source):
    p=packet(source)
    stamp=sha256((C/"region_inputs.json").read_bytes()).hexdigest()
    assert p==read(C/"region_inputs.json")
    formal=read(E/"prefix_live_local.json")["formal"]
    bank=source["bank"]
    assert len(raw)==len(bank)==96
    samples=[]
    for i,doc in enumerate(raw):
        assert doc["index"]==96+i
        measured=validate_item(doc,p,stamp,formal)
        samples.append(decode(i+96,len(bank[i]),measured))
    assert all(len({r["graph"]["sequence_hash"] for r in grp})==1
               for grp in (raw[:48],raw[48:]))
    def margins(indices):
        times=[np.median(t[indices],axis=0) for t in samples]
        return [t[0]-t for t in times],sum(float(t[0]) for t in times)
    gains,zero=margins(list(range(9)))
    full=solve(bank,source,gains)
    lines={}
    parts=[list(range(0,9,2)),list(range(1,9,2))]
    held={k:[] for k in FAMILIES}
    for i,j in (parts,parts[::-1]):
        left,_=margins(i)
        right,_=margins(j)
        for k,selection in solve(bank,source,left).items():
            held[k].append(sum(values(bank,selection,right)))
    for mode,t in full.items():
        o=values(bank,t,gains)
        panels=sum(x&63 for w in t for x in w)
        lines[mode]=dict(total=sum(o),by_chunk=[sum(o[:48]),sum(o[48:])],held=held[mode],
                         gains=o,panels=panels,conflicts=conflicts(t))
    assert lines["union"]["total"]>=max(m["total"] for m in lines.values())-1.e-10
    assert lines["off"]["total"]==0
    for k in ("same","history","lone"):
        assert lines[k]["total"]>=-1.e-10
    total=1000*formal["medians"]["wall_s"]
    return dict(request_ms=total,zero_ms=zero,goal_ms=.01*total,lines=lines,tables=full,
                rounds=9,options=sum(map(len,bank)),replays=sum(len(t["record"]["timing"]) for t in raw))


def document(doc):
    d=doc["lines"]
    labels=["全浮点 PV","现行 P127","两次调用全程共用","共同完整历史共用","每次调用单独选","放宽至所有已测位置"]
    t=["# 免除选区开销后，矩阵接口还留多少时间","",
       "用固定的 96 份实机状态。24K 和 32K 各测 48 层，K640 与整模的 SHA-256 相同。在每次调用的设备图内只替换四个区间描述字。更新描述字的操作放在起始事件之前，每次重放包含 192 和 96 个工作组的两次发射。其余量化、读入、等待、QK、在线指数、同码分母、PV、部分和写回都保留。未计入选择、量化前的准备、归一化、修复和后续层传播。","",
       f"共测 {doc['options']:,} 组区间，含穿插的零窗口共重放 {doc['replays']:,} 次。以每组九次的中位数、各轮零窗口中位数的中位数为准。全浮点 PV 的两段主核累计 {doc['zero_ms']:.3f} ms。正数表示少花的毫秒。","",
       "| 选择范围 | 面板数 | 24K | 32K | 合计 | 按奇数轮选，偶数轮测 | 按偶数轮选，奇数轮测 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
    for title,k in zip(labels,FAMILIES):
        v=d[k]
        t.append(f"| {title} | {v['panels']} | "+" | ".join(f"{m:+.3f}" for m in [*v["by_chunk"],v["total"],*v["held"]])+" |")
    t+=["","## 上界的适用范围","",
        "令 t(i,w) 为层块 i 取控制字 w 的实测中位时长，t(i,0) 为该层块的浮点 PV 对照。先对各自的可选集取 t(i,0) − t(i,w) 的最大值，再对 i 求和。共用区间时，先把同一层两次调用的差值相加再取最大值。最末行进一步允许在所有送测控制字之间独立选择。任何由这些控制字组成的方案，其在相同输入、相同调度、计时矩阵固定条件下的总节省都不超过最后一行。","",
        f"冻结其他时间，1% 内部判断线按本轮候选 {doc['request_ms']:.2f} ms 计为 {doc['goal_ms']:.2f} ms。即使让选择免费，末行还能比当前选区多省 {d['union']['total']-d['current']['total']:.3f} ms。这是主核归因，不是新配置的实测整请求倍数。","",
        "每个宽度组合仅保留校准风险最小的一组起点，另计入现行表及不同共享条件产生的候选。末行放宽后没有在实机上对全部组合复验完整浮点 PV 偏差。增补 1% 的实机精度约束只能缩小选集。奇偶交叉列用于辨别择快偏差，不能消除同一张卡的温度和测量顺序影响。该上界不覆盖未测位置、不同数值表示、其他输入引起的重算变化或新矩阵接口。","",
        "[标定准入](REGIONS.md) · [计时及哨兵](../evidence/consumer_clock.json) · [时延最优选择](../evidence/consumer_pick.json) · [测量程序](time_bank.py)"]
    return "\n".join(t)+"\n"


def save(path,data):
    path.write_bytes((json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode())


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--from-runs",nargs="+",type=Path)
    args=arg.parse_args()
    assert __debug__
    if args.from_runs:
        save(E/"consumer_clock.json",load_results(args.from_runs))
    scores=summary(read(E/"consumer_clock.json"),read(E/"consumer_bank.json"))
    text=document(scores)
    if args.from_runs:
        save(E/"consumer_pick.json",scores)
        (C/"TIME.md").write_bytes(text.encode())
    else:
        assert scores==read(E/"consumer_pick.json") and text==(C/"TIME.md").read_text(encoding="utf8")
    print("\n".join(text.splitlines()[8:14]))
