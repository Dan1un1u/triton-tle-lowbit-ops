"""Independent diagnostics on the finite measured clock table.

All coupled choices are looked up by bit mask. For example, two placements
with the same noninitial V panels on the shorter history are compatible
even when the longer history has additional integer panels. The solver
operates on measured paired-wave times, never on a sum of pipeline counters.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import numpy as np

from region_bank import E,CRITERIA,read,panel_mask
from fit_clock import save
from gain_score import load,series,TRAIN,ALL
from ceiling import RELAX,grids,admissible_records

C=Path(__file__).resolve().parent


def signature(ctl,policy):
    if policy=="same":
        return tuple(ctl)
    assert policy=="history"
    return tuple(panel_mask(v)&((1<<25)-1) for v in ctl)


def split_gain(choices):
    assert choices.ndim==2 and choices.shape[1]==3
    w=np.argmax(choices,axis=0)
    return choices[w[0],0],choices[w[1],2],choices[w[2],1]


def plans(options,scores,eligible,policy):
    best={}
    for w,u,ok in zip(options,scores,eligible):
        if not ok:
            continue
        key=signature(w,policy)
        if key not in best:
            best[key]=np.stack([u,u,u])
        else:
            z=best[key]
            for j in range(3):
                if u[j]>z[j,j]:
                    z[j]=u
    return best


def joined(left,right):
    # Each row j stores the full three-way clocks for the choice made
    # using column j. First combine *corresponding* admissible pairs.
    keys=sorted(left.keys()&right.keys())
    assert (0,0,0,0) in keys
    data=np.stack([left[k]+right[k] for k in keys])
    which=np.argmax(np.diagonal(data,axis1=1,axis2=2),axis=0)
    return data[which[0],0,0],data[which[1],1,2],data[which[2],2,1]


def solve(options,times,mask):
    values=[split_gain(t[ok]) for t,ok in zip(times,mask)]
    ans={"lone":np.sum(values,axis=0).tolist()}
    for policy in ("history","same"):
        p=[plans(c,t,m,policy) for c,t,m in zip(options,times,mask)]
        answers=[joined(a,b) for a,b in zip(p[:48],p[48:])]
        ans[policy]=np.sum(answers,axis=0).tolist()
    assert ans["same"][0]<=ans["history"][0]+1.e-10 and ans["history"][0]<=ans["lone"][0]+1.e-10
    return ans


def positions(slots,times):
    span=[]
    extras=0
    count=0
    lift=[]
    for table,clock in zip(slots,times):
        classes=defaultdict(list)
        for w,value in zip(table,clock):
            classes[tuple(v&63 for v in w)].append(value)
        local=0
        for k,points in classes.items():
            if len(points)<2:
                continue
            # Compare alternative positions at the exact same four widths.
            local+=1
            extras+=len(points)-1
            array=np.asarray(points)
            span.append(float(np.ptp(array[:,0])))
            lift.append((np.asarray(split_gain(array))-array.mean(axis=0)[[0,2,1]]).tolist())
        count+=int(local>0)
    return dict(slots=count,extra=extras,classes=len(span),mean_us=(np.mean(lift,axis=0)*1000).tolist(),
                span_us=(np.quantile(span,[.5,.9,.95,.99,1.])*1000).tolist())


def summary():
    slots,times,info=grids()
    gains=load(E/"consumer_gain_cost.npz")
    ix=[]
    for j,row in enumerate(slots):
        lookup={w:k for k,w in enumerate(series(gains,j,"flat")[0])}
        ix.append(np.asarray([[lookup[v] for v in w] for w in row]))
    out={}
    q={}
    masks=[]
    for name,rule,domains in [("safe",CRITERIA,slice(7)),("free",RELAX,slice(7)),
                              ("seen",RELAX,slice(10))]:
        a=[admissible_records(series(gains,j,"flat",domains),idx,rule) for j,idx in enumerate(ix)]
        masks.append(a)
        out[name]=solve(slots,times,a)
    assert all(v.all() for v in masks[1])
    # Alternative query: the true errors for the current request are free,
    # and a different choice may be made for every request.
    for j,name in enumerate(ALL):
        allowed=[admissible_records(series(gains,i,"flat",slice(j,j+1)),idx,RELAX)
                 for i,idx in enumerate(ix)]
        q[name]=np.sum([split_gain(t[m]) for t,m in zip(times,allowed)],axis=0).tolist()
    assert all(out["seen"]["lone"][0]<=m[0]+1.e-10 for m in q.values())
    assert abs(out["free"]["lone"][0]-read(E/"consumer_ceiling.json")["methods"]["flat"]["only_layer"]["ms"][0])<1.e-8
    return dict(group=out,per_request=q,all_requests=np.mean(list(q.values()),axis=0).tolist(),
                positions=positions(slots,times),distinct=sum(map(len,slots)),clocks=info)


def document(data):
    lines=["# 区间选择的乐观上界对假设有多敏感","",
           f"固定 K640、同一份控制字布局、同一批 96 个真实层块和 {data['distinct']:,} 个已测选项。"
           "每个选项用两波的总时延，扣除同层块、同轮次的浮点 PV 参照。表里取各层块在给定条件下的最大节省再相加，单位 ms。"
           "每层的两次长段若要共用区间，则要求两次的控制字在对应面板上的掩码相同。","",
           "| 选区约束 | 全部绑定 | 完整共同历史绑定 | 允许两次不同 | 奇选偶测 | 偶选奇测 |",
           "|---|---:|---:|---:|---:|---:|"]
    for tag,title in (("safe","七类输入，原保护"),("free","七类输入，仅层误差"),("seen","预知十类输入，仅层误差")):
        v=data["group"][tag]
        values=[v["same"][0],v["history"][0],*v["lone"]]
        lines.append("| "+title+" | "+" | ".join(f"{q:.3f}" for q in values)+" |")
    p=data["positions"]
    lo,hi=p["span_us"][0],p["span_us"][2]
    a,b,c=data["all_requests"]
    q,r,s=p["mean_us"]
    lines+=["","原保护保留标定层 0.4%、每 KV 头 0.6% 和最少有效行。仅层误差只用 1% 门槛。第一行重新检查两批计时表中符合原保护的全部位置，范围可以大于第一批单独测的严格集合。最后两列在允许两次不同的前提下对调奇偶轮择优和复核。","",
            f"再放宽到每个请求、每个层块可根据真实误差独立挑选，十组等权的乐观值为 {a:.3f} ms，交叉复核为 {b:.3f} 和 {c:.3f} ms。"
            "这一步仍以同一张时延表计价，未在另外九组输入上分别测量全部控制字。","",
            f"在 {p['slots']} 个层块中，有 {p['classes']:,} 组四头宽度完全相同但位置不同的计时，共 {p['extra']:,} 个额外位置。"
            f"组内快慢极差的中位数为 {lo:.2f} µs，95 分位为 {hi:.2f} µs。"
            f"对位置择快相对该组平均的节省，直接看为 {q:.2f} µs，奇偶互验为 {r:.2f}、{s:.2f} µs。"
            "极差包含测量噪声。该诊断没有假设相同宽度的代价必然相同。","",
            "未测的起点和宽度不能用同宽替代来证明硬上限。上述估计不适用于改矩阵指令、改任务排布、另选编码或动态生成新区域。各管线的活跃时长不参与求和。","",
            "[全部连续区间的数值敏感性](DENSE.md) · [原始上界计算](CEILING.md) · [实机独立复核](CONFIRM.md) · [同进程切换](ENGINE.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--build",action="store_true")
    arg=ap.parse_args()
    assert __debug__
    x=summary()
    text=document(x)
    if arg.build:
        save(E/"consumer_limit_scope.json",x)
        (C/"LIMITS.md").write_bytes(text.encode())
    else:
        assert read(E/"consumer_limit_scope.json")==x and (C/"LIMITS.md").read_text(encoding="utf8")==text
    print(text)
