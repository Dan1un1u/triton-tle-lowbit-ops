"""Audit the sparsity of the timing grid, without changing the XPU ABI.

Allow every positive integer starting position and width in the complete
noninitial history. Exact coverage, not a running-time model. Only the
unmodified 64-row P127 producer is considered in this extra sensitivity test.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from gain_score import load,series,ALL
from region_bank import E,read,word,conflicts,CRITERIA,admissible,two
from fit_clock import save
C=Path(__file__).resolve().parent
RELAX=(.01,None,0)


def options(n):
    return [0]+[word(i,w) for i in range(1,n+1) for w in range(1,n-i+2)]


def resources(z,grid,i):
    grid=grid[f"grid{i//48}"][i%48]
    cap=(24,37)[i//48]
    codes=options(cap)
    arr=np.concatenate((np.zeros((len(ALL),4,1)),grid),axis=2)
    assert np.isfinite(arr).all() and (arr>=0).all() and arr.shape==(10,4,len(codes))
    ref,n,e,cost=series(z,i,"flat")
    assert np.allclose(arr[:,:,[codes.index(x) for x in ref]],cost,rtol=1.e-4,atol=1.e-12)
    return codes,n,e,arr


def parts(width,cost,good):
    pairs,v=two(cost,good)
    w=width[pairs].sum(1)
    # Minima in each coordinate over *all* placements of a given length.
    # A cross-domain lower bound can only prune, never accept a pair.
    out={}
    for a in np.unique(w):
        sel=np.flatnonzero(w==a)
        b=v[sel]
        order=np.argsort(b.sum(1),kind="stable")
        out[int(a)]=(np.r_[b.min(0),b.sum(1).min()/b.shape[1]],pairs[sel[order]],b[order])
    return out


def compatible(left,right):
    low_a,x,a=left
    low_b,y,b=right
    if (low_a+low_b>1.+1.e-11).any():
        return None
    rev=len(a)>len(b)
    if rev:
        x,y,a,b=y,x,b,a
    # Remove impossibilities using the componentwise minimum of the
    # other side. All remaining acceptances check an actual pair.
    for _ in range(3):
        ka=(a+b.min(0)<=1.).all(1)
        if not ka.any():
            return None
        x,a=x[ka],a[ka]
        kb=(b+a.min(0)<=1.).all(1)
        if not kb.any():
            return None
        y,b=y[kb],b[kb]
        if ka.all() and kb.all():
            break
    batch=max(1,32768//len(b))
    for i in range(0,len(a),batch):
        allowed=(a[i:i+batch,None]+b[None]<=1.).all(2)
        if allowed.any():
            ii,jj=np.unravel_index(int(allowed.argmax()),allowed.shape)
            p,q=x[i+ii],y[jj]
            return np.r_[q,p] if rev else np.r_[p,q]
    return None


def maximum(choices,cost,allowed):
    w=np.asarray(choices,dtype=np.int64)&63
    assert cost.shape[:2]==allowed.shape==(4,len(w)) and (cost>=0).all()
    l=parts(w,cost[:2],allowed[:2])
    r=parts(w,cost[2:],allowed[2:])
    for width,x,y in sorted(((a+b,a,b) for a in l for b in r),reverse=True):
        indices=compatible(l[x],r[y])
        if indices is not None:
            assert w[indices].sum()==width
            assert cost[np.arange(4),indices].sum(0).max()<=1.+1.e-12
            return int(width),indices
    raise AssertionError("the all-floating plan must be admissible")


def widest(data,rule,domain):
    code,n,e,cost=data
    norm,allowed=admissible((code,n[domain],e[domain],cost[domain]),rule)
    cap,ids=maximum(code,norm,allowed)
    risk=cost[:,np.arange(4),ids].sum(1)/e.sum(1)
    layer=np.sqrt(risk)
    return dict(width=cap,selection=[code[i] for i in ids],errors=layer.tolist())


def compute(z,grid):
    old=read(E/"consumer_bank.json")["rows"]["lone"]
    relax=read(E/"consumer_relax.json")["rows"]
    res={}
    for name,rule,count in (("standard",CRITERIA,7),("layer",RELAX,7),("seen",RELAX,10)):
        rows=[]
        for i in range(96):
            stats=widest(resources(z,grid,i),rule,slice(count))
            assert max(stats["errors"][:count])<=rule[0]+1.e-11
            if name!="seen":
                assert stats["width"]>=(old if name=="standard" else relax)[i]["panels"]
            else:
                assert stats["width"]<=res["layer"]["rows"][i]["width"]
            rows.append(stats)
            if i%24==23:
                print("DENSE",name,i+1,sum(x["width"] for x in rows),flush=True)
        s=np.array([x["errors"] for x in rows])
        res[name]=dict(rows=rows,panels=sum(w["width"] for w in rows),risk=float(s[:,7:].max()),
                       by_chunk=[sum(t["width"] for t in rows[j:j+48]) for j in (0,48)],
                       over=int(np.count_nonzero(s[:,7:]>=.01)),
                       conflicts=conflicts([u["selection"] for u in rows]))
    return res


def document(report):
    lines=["# 不限制连续区间的起点与宽度会改变多少","",
           "只看当前 P127、同一份实际 INT8 QK、相同的 V 和还原协议。允许任何整数起点、任何连续宽度。仍保留第一个 640 键面板、非完整历史和因果段为浮点。24K 每头有 300 个非空位置，32K 每头有 703 个，另加全浮点。","",
           "先对每个区间计算计入同码分母的完整误差。把四个 KV 头拆成两对，枚举每对的所有合法位置。按长度从大到小合并，只有所有输入的实际误差都合格才接受。这里的最大值只指采样行上满足限制的面板数，不能用作按比例换算的时延。","",
           "| 输入约束 | 原网格最多 | 放开位置后 24K | 32K | 合计 | 其余三类输入中 ≥1% 的层块 |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,label,n in (("standard","七组原保护",1129),("layer","七组仅约束层误差",2773),("seen","十组都可见，仅约束层误差","未测")):
        row=report[k]
        a,b=row["by_chunk"]
        bad="已纳入选择" if k=="seen" else f"{row['over']}/288"
        lines.append(f"| {label} | {n} | {a} | {b} | {row['panels']} | {bad} |")
    lines+=["","最后一行是事后已知全部十类输入的诊断，不用于候选选择。所有行都没有在答案集上调参。多个最大解中仅保留一个，留出统计对应该解。时延实验以原始合法范围中的实测表为准。","",
            "[精确枚举器](dense_intervals.py) · [每个区间的误差平方和](../evidence/consumer_dense.npz) · [最宽选区和独立误差](../evidence/consumer_dense.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--build",action="store_true")
    args=ap.parse_args()
    assert __debug__
    z=load(E/"consumer_gain_cost.npz")
    with np.load(E/"consumer_dense.npz",allow_pickle=False) as f:
        grid=dict(f)
    result=compute(z,grid)
    body=document(result)
    if args.build:
        save(E/"consumer_dense.json",result)
        (C/"DENSE.md").write_bytes(body.encode())
    else:
        assert result==read(E/"consumer_dense.json")
        assert (C/"DENSE.md").read_text(encoding="utf8")==body
    print(body)
