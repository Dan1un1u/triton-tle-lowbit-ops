"""Finite admissible tables for the unmodified P800 K640 ABI.

Every consumer of one historical V panel must agree, including all 56
double and 16 single workgroups within a launch pair. We also compare
coupling the same panel across both long chunks. Calibration uses no QA.
A single witness per vector of widths is retained for device timing. A
maximum over *these* witnesses isn't an envelope over all possible starts.
"""
from hashlib import sha256
from pathlib import Path
from collections import Counter
import argparse
import itertools
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/"evidence"
TRAIN=("base","memo","program","stream","repeat","tables","logbook")
ZERO=(0,0,0,0)
BINARY="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"
CRITERIA=(.004,.006,1024)


def digest(obj):
    return sha256(json.dumps(obj,allow_nan=False).encode()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def export(source,output):
    raw={key:read(source/(key+".json")) for key in TRAIN}
    assert not output.exists()
    audit(raw,read(E/"peak_envelope.json")["source"]["127"])
    output.write_bytes((json.dumps(raw,separators=(",",":"),allow_nan=False)+"\n").encode())


def audit(raw,old):
    assert tuple(raw)==TRAIN and all(digest(raw[k])==old[k] for k in TRAIN)
    for name,t in raw.items():
        assert t["banks"]==32 and t["target"]==127 and t["integer_dots"]
        assert set(t["rows"])=={str(i) for i in range(96,192)}
        assert t["lengths"]==raw["base"]["lengths"]
        assert set(t)=={"banks","lengths","rows","target","integer_dots"}
        for row in t["rows"].values():
            assert len(row)==4 and all(set(f)=={"rows","energy","loss"} for f in row)


def word(start,length):
    assert 1<=start<=37 and 0<=length<=37 and start+length<=38
    if length==0:
        assert start==1
    return ((start-1)<<6)+length


def panel_mask(code):
    return ((1<<(int(code)&63))-1)<<(1+(int(code)>>6))


def bag(raw,slot):
    assert 0<=slot<96
    n=25 if slot<48 else 38
    rows=[raw[k]["rows"][str(slot+96)] for k in TRAIN]
    codes=[0]+[word(i,j) for i,j in raw["base"]["lengths"][str(n)]]
    count=np.array([[x["rows"] for x in row] for row in rows])
    power=np.array([[x["energy"] for x in row] for row in rows])
    sse=np.array([[[0.]+x["loss"] for x in row] for row in rows])
    assert (len(codes)==len(set(codes))==(52 if n==25 else 90) and
            all(panel_mask(code)<(1<<n) for code in codes))
    assert (0<=count).all() and (count<=2048).all()
    assert np.isfinite(sse).all() and (sse>=0.).all() and (power>=0.).all()
    assert (power.sum(1)>0).all()
    return codes,count,power,sse


def admissible(data,criteria=CRITERIA):
    """Only per-head pruning with nonnegative costs. No linearized L2."""
    codes,count,power,sse=data
    layer,head,rows=criteria
    norm=sse/(power.sum(axis=1)[:,None,None]*layer**2)
    allowed=norm<=1.
    if head is not None:
        allowed&=sse<=power[:,:,None]*head**2
    valid=np.all(allowed,axis=0)
    valid[:,1:]&=(count.min(axis=0)>=rows)[:,None]
    assert valid[:,0].all() and codes[0]==0
    return norm.transpose(1,2,0),valid


def pairs(a,b,mode):
    """Constrained sets of (24K,32K) packed control words per KV head."""
    if mode=="lone":
        assert b is None
        return [(v,) for v in a]
    if mode=="same":
        # All complete regular history and the previous causal portion.
        return [(v,v) for v in a if v in b]
    assert mode=="history"
    # Both K640 invocations can use the integer representation only on
    # complete non-initial history panels. Tie the intersection.
    mask=(1<<25)-1
    return [(u,v) for u in a for v in b if panel_mask(u)==(panel_mask(v)&mask)]


def choices(inputs,mode,criteria=CRITERIA):
    links=pairs(inputs[0][0],inputs[1][0] if len(inputs)==2 else None,mode)
    good=np.ones((4,len(links)),dtype=bool)
    costs=[]
    for dim,slot in enumerate(inputs):
        z,allowed=admissible(slot,criteria)
        idx=[slot[0].index(link[dim]) for link in links]
        good&=allowed[:,idx]
        costs.append(z[:,idx,:])
    x=np.concatenate(costs,axis=2)
    assert not x[:,0].any() and good[:,0].all()
    return np.array(links,dtype=np.int64),good,x


def two(cost,good):
    i,j=(np.flatnonzero(v) for v in good)
    u=np.stack((np.repeat(i,len(j)),np.tile(j,len(i))),axis=1)
    err=cost[0,u[:,0]]+cost[1,u[:,1]]
    b=(err<=1.).all(axis=1)
    return u[b],err[b]


def minima(links,good,cost):
    """One minimax calibrated witness for every feasible width vector.

    Keep the exact count of feasible *placements* separately. Each retained
    table meets every layer inequality. Per-head tests precede this step.
    Layer denominators and each head's entire interval error are from the
    original simulation, thus cross terms inside the interval are included.
    """
    l,a=two(cost[:2],good[:2])
    r,b=two(cost[2:],good[2:])
    count=0
    chosen={}
    lengths=links&63
    # Base 64, at most 8 widths, no collision in int64.
    mult=64**np.arange(links.shape[1]*4-1,-1,-1,dtype=np.int64)
    stride=max(1,60000//len(r))
    for i in range(0,len(l),stride):
        risk=(a[i:i+stride,None]+b[None]).max(axis=2)
        left,right=np.nonzero(risk<=1.)
        count+=len(left)
        if not len(left):
            continue
        allowed=np.concatenate((l[i+left],r[right]),axis=1)
        score=risk[left,right]
        width=lengths[allowed].reshape(len(allowed),-1)@mult
        order=np.lexsort((score,width))
        keep=order[np.r_[True,np.diff(width[order])!=0]]
        for j in keep:
            key=int(width[j])
            val=float(score[j]),tuple(map(int,allowed[j]))
            if key not in chosen or val<chosen[key]:
                chosen[key]=val
    assert 0 in chosen
    return count,[(links[list(ids)].T.tolist(),v) for k,(v,ids) in sorted(chosen.items())]


def compute(inputs,mode,criteria=CRITERIA):
    linked,ok,cost=choices(inputs,mode,criteria)
    count,witnesses=minima(linked,ok,cost)
    n=len(inputs)
    assert witnesses[0]==([[0]*4 for _ in range(n)],0.)
    def panels(c):
        return sum(w&63 for words in c for w in words)
    best=min(witnesses,key=lambda z:(-panels(z[0]),z[1],z[0]))
    public=[]
    for tables,risk in witnesses:
        public.append([*tables,risk])
    return dict(feasible=count,best=best[0],panels=panels(best[0]),witnesses=public)


def conflicts(slots):
    """Unique (layer,KV head,640 keys) used differently by P3 and P4."""
    assert len(slots)==96
    out=Counter()
    for a,b in zip(slots[:48],slots[48:]):
        for u,v in zip(a,b):
            x,y=panel_mask(u),panel_mask(v)
            assert x<(1<<25) and y<(1<<38)
            out["intersection"]+=(x&y).bit_count()
            out["overlap_disagreement"]+=((x^y)&((1<<25)-1)).bit_count()
            out["later_only"]+=(y>>25).bit_count()
            out["union"]+=(x|y).bit_count()
    return dict(out)


def optimum(rows):
    return [t for col in zip(*(r["best"] for r in rows)) for t in col]


def prod():
    return [[word(i,j) for i,j in r["intervals"]] for r in read(E/"window_pressure.json")["records"]]


def construct(raw,criteria=CRITERIA):
    grid=[bag(raw,i) for i in range(96)]
    controls={"current":prod()}
    banks=[{ZERO} for _ in grid]
    summary={}
    for mode in ("lone","history","same"):
        rows=[compute((row,),mode,criteria) for row in grid] if mode=="lone" else [
            compute((grid[j],grid[j+48]),mode,criteria) for j in range(48)]
        controls[mode]=optimum(rows)
        for i,row in enumerate(rows):
            for w in row["witnesses"]:
                for d,t in enumerate(w[:-1]):
                    banks[i+48*d].add(tuple(t))
        summary[mode]=rows
    for i,t in enumerate(controls["current"]):
        banks[i].add(tuple(t))
    return dict(criteria=criteria,tables=controls,
                conflicts={m:conflicts(slots) for m,slots in controls.items()},
                rows=summary,bank=[sorted(x) for x in banks])


def packet(doc):
    capture=read(E/"window_pressure.json")
    assert capture["binary"]==BINARY
    assert [j["index"] for j in capture["records"]]==list(range(96,192))
    return dict(binary=BINARY,bank=doc["bank"],active=doc["tables"]["current"],
                sources=[j["input"] for j in capture["records"]])


def report(doc):
    lines=["# 共享 V 后可选的连续区间","",
           "只读七类非计分实机数据。以已完成的 INT8 QK、查表结果和 V 编码为条件，保持 64 行的 P127 量化、同码分母和整段归一化。四个 KV 头各选一个连续窗口或关闭，窗口内逐块定标。每个头在每次调用中全体消费者使用相同精度。","",
           "每套标定请求按层比较全输出抽样相对 L2，阈值 0.4%。每个 KV 头按八个查询头的联合输出计算，阈值 0.6%。每个被选中的 KV 头须在每种输入上至少有 1,024 个有效行。阈值属于已有标定程序的预留量，最终仍单独测整层精度。","",
           "| 共享范围 | 24K 面板 | 32K 面板 | 合计 | 两次都选 | 共同历史中精度不一致 | 32K 新增可选范围内 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    labels={"current":"现行窗口","lone":"各块分别选择","history":"两块共同完整历史同精度","same":"两块所有位置同精度"}
    for mode,words in doc["tables"].items():
        c=doc["conflicts"][mode]
        h=[sum(w&63 for row in words[j:j+48] for w in row) for j in (0,48)]
        assert sum(h)==c["union"]+c["intersection"]
        lines.append(f'| {labels[mode]} | {h[0]} | {h[1]} | {sum(h)} | {c["intersection"]} | {c["overlap_disagreement"]} | {c["later_only"]} |')
    lines+=["","单位为层、KV 头、640 个历史键的组合。相同 V 只能在同一层和同一 KV 头中共享。24K 可选面板编号 1–24，32K 可选 1–37，编号从 0 开始。表内「两次都选」表示两次调用都使用 INT8 PV，同一面板在合计中计两次。","",
            "第三行允许 32K 新增的 25–37 面板在 24K 的因果区使用 FP16。第四行也要求这一部分两次一致。两种方案都只约束长段。8K、16K 和 Decode 不变，动态 INT8 物理 KV 页继续复用。现行程序在每次加载时转换 V，同一块无需常驻第二份 V。这张表的差额是把跨块决策绑定在一起的约束成本，不能算作实际多读或节省的字节。","",
            "## 送入真实时延评估的集合","",
            "| 规则 | 合格的窗口组合数 | 不同宽度组合数 | 其中全关 |",
            "|---|---:|---:|---:|"]
    for k,rows in doc["rows"].items():
        lines.append(f'| {labels[k]} | {sum(x["feasible"] for x in rows):,} | {sum(len(x["witnesses"]) for x in rows):,} | {len(rows)} |')
    lines+=["","上表按各层决策的局部组合数求和。后两行联合两块求解。每个宽度组合保留在七类标定上最坏层误差最小的一个位置，另保留现行窗口。先枚举两个 KV 头的组合，再合并成四头组合，依据不相交输出的误差平方和淘汰，保留同一头各面板之间的误差交叉项。实际送测的每次调用控制字去重后合计 "+format(sum(map(len,doc["bank"])),",")+" 组。","",
            "这一步给出候选集和该集合中的最大合格面板数，不直接预测时延。所有档位均固定矩阵入口，不能由面板数推断整请求节省。","",
            "[精确枚举程序](region_bank.py) · [逐层控制字及标定风险](../evidence/consumer_bank.json) · [七组误差统计](../evidence/consumer_costs.json)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--export",type=Path,help="directory with historical window_screen.py outputs")
    a.add_argument("--build",action="store_true")
    args=a.parse_args()
    assert __debug__
    path=E/"consumer_costs.json"
    if args.export:
        export(args.export,path)
    raw=read(path)
    audit(raw,read(E/"peak_envelope.json")["source"]["127"])
    ledger=construct(raw)
    text=json.dumps(ledger,separators=(",",":"),allow_nan=False)+"\n"
    packet_text=json.dumps(packet(ledger),separators=(",",":"))+"\n"
    outputs=((Path(__file__).with_name("region_inputs.json"),packet_text),
             (E/"consumer_bank.json",text),(Path(__file__).with_name("REGIONS.md"),report(ledger)))
    for file,content in outputs:
        if args.build:
            file.write_bytes(content.encode())
        else:
            assert file.read_text(encoding="utf8")==content
    print("Distinct control slots",sum(map(len,ledger["bank"])))
