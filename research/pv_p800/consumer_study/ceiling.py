"""Conditional speed ceilings for relaxed layer gates and free row gains.

The two time grids have separate controls. We always subtract a local
zero-window median. A changed row compensation is charged zero time here,
so retaining the old time grid is an explicit counterfactual assumption.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
from region_bank import E,read,admissible,CRITERIA,conflicts
from fit_clock import C,validate_item,decode,save
from gain_score import NAMES,TITLES,TRAIN,series,load,evaluate

RELAX=(.01,None,0)


def gather(folders):
    v={}
    for f in folders:
        for path in f.glob("slot-*.json"):
            row=read(path)
            assert row["index"] not in v and path.stem==f"slot-{row['index']}"
            v[row["index"]]=row
    assert sorted(v)==list(range(96,192))
    return [v[i] for i in sorted(v)]


def grids():
    fixed=read(E/"prefix_live_local.json")["formal"]
    slots=[[] for _ in range(96)]
    values=[[] for _ in range(96)]
    sources=[]
    seq=[]
    stats=[]
    for p,m,r in (("region","consumer_clock",9),("relax","consumer_relax_clock",5)):
        path=C/(p+"_inputs.json")
        data=read(path)
        stat=sha256(path.read_bytes()).hexdigest()
        records=read(E/(m+".json"))
        assert len(records)==96
        zero=0.
        for j,doc in enumerate(records):
            assert doc["index"]==j+96 and not doc["smoke"]
            ts=validate_item(doc,data,stat,fixed,r)
            if not sources or len(sources)<=j:
                sources.append(doc["record"]["source"])
                seq.append(doc["graph"]["sequence_hash"])
            assert doc["record"]["source"]==sources[j]
            assert seq[j]==doc["graph"]["sequence_hash"]
            words=data["bank"][j]
            x=decode(j+96,len(words),ts,r)
            zero+=float(np.median(x[:,0]))
            parts=[x,x[::2],x[1::2]]
            gains=[]
            for t in parts:
                v=np.median(t,axis=0)
                gains.append(v[0]-v)
            skip=int(p=="relax")
            slots[j]+=words[skip:]
            values[j].append(np.stack(gains,axis=1)[skip:])
        stats.append(dict(name=p,zero_ms=zero,sets=sum(map(len,data["bank"])),
                          replays=sum(len(o["record"]["timing"]) for o in records)))
    assert all(len(s)==len(set(map(tuple,s))) for s in slots)
    return slots,[np.concatenate(ls,axis=0) for ls in values],stats


def admissible_records(data,all_ids,criteria):
    norm,good=admissible(data,criteria)
    head=np.arange(4)[None,:]
    each=good[head,all_ids].all(1)
    layer=(norm[head,all_ids].sum(axis=1)<=1.).all(axis=1)
    return each&layer


def best(records,times,allow):
    labels=[]
    max_width=0
    stats=[]
    for ctl,delta,mask in zip(records,times,allow):
        assert mask[0] and delta.shape==(len(ctl),3)
        index=np.argmax(np.where(mask[:,None],delta,-np.inf),axis=0)
        vals=delta[index[0],0],delta[index[1],2],delta[index[2],1]
        labels.append(ctl[int(index[0])])
        max_width+=int(np.max((np.asarray(ctl)[mask]&63).sum(1)))
        stats.append([float(x) for x in vals])
    totals=np.asarray(stats)
    return dict(tables=labels,ms=totals.sum(0).tolist(),by_chunk=[float(t[:,0].sum()) for t in np.split(totals,2)],
                panels=sum(x&63 for row in labels for x in row),largest=max_width,
                allowed=sum(int(v.sum()) for v in allow),conflicts=conflicts(labels))


def summary(gains):
    slots,times,counts=grids()
    fixed=read(E/"prefix_live_local.json")["formal"]
    result=dict(costs=counts,choices=sum(map(len,slots)),threshold_ms=fixed["medians"]["wall_s"]*10,methods={})
    ids=[]
    for j,words in enumerate(slots):
        m={v:i for i,v in enumerate(series(gains,j,"flat")[0])}
        ids.append(np.asarray([[m[w] for w in t] for t in words]))
    for name in NAMES:
        out={}
        for label,rule in [("policy",CRITERIA),("only_layer",RELAX)]:
            valid=[admissible_records(series(gains,j,name,slice(len(TRAIN))),ids[j],rule) for j in range(96)]
            select=best(slots,times,valid)
            select["score"]=evaluate(gains,name,select["tables"])
            assert select["score"]["train"]["worst"]<=rule[0]+1.e-10
            if name=="flat":
                assert select["largest"]==(1129 if label=="policy" else 2773)
                if label=="only_layer":
                    assert all(v.all() for v in valid)
            out[label]=select
        result["methods"][name]=out
    return result


def document(report):
    text=["# 放宽标定余量，免费的行补偿能改变结论吗","",
          "固定同一张 P800、同一批 96 组真实输入和同一份 K640。两个矩阵计算都保持原入口。第一套计时覆盖现行标定规则，第二套放开每头约束、最少有效行和层级标定余量，仅要求七组标定输入每个层块的抽样 L2 均不超过 1%。","",
          "| 时延测量 | 组数（含全关） | 总重放次数 | 浮点 PV 对照累计 ms |",
          "|---|---:|---:|---:|"]
    for label,x in zip(("原有约束，九轮","新增位置，五轮"),report["costs"]):
        text.append(f"| {label} | {x['sets']:,} | {x['replays']:,} | {x['zero_ms']:.3f} |")
    text+=["",f"去重后合计 {report['choices']:,} 个实测控制字组合。每批先对同层块的浮点 PV 求差，再跨批比较。每个层块挑选能节省最多时间的组合，允许免费预知测量结果和误差。每个实际位置仍由同一 KV 头的所有消费者共用。时间按两次发射的整体时长计算，不能由流水计数之和代替。整请求的内部判断线为 {report['threshold_ms']:.2f} ms。","",
           "下列第一行使用真实 P127 计时。其余行假定新增的行补偿、尺度传递和转换都免费，还假定补偿不改变原控制字在设备上的运行时间。这里只更改数值准入判定。每面板逐行恢复需要不同的矩阵调用，单列作宽松参照。",""]
    for key,title in (("policy","原标定余量"),("only_layer","只保留 1% 的层级约束")):
        text+=["## "+title,"",
               "| P 的倍率 | 可选组合 | 最大面板数 | 速度最优面板数 | 按表净省 ms | 奇选偶测 / 偶选奇测 ms | 三组留出最差层 | ≥1% |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for label,n in zip(TITLES,NAMES):
            v=report["methods"][n][key]
            x=v["score"]["hold"]
            a,b,c=v["ms"]
            text.append(f"| {label} | {v['allowed']:,} | {v['largest']} | {v['panels']} | {a:.3f} | {b:.3f} / {c:.3f} | {x['worst']:.3%} | {x['bad']}/{x['n']} |")
        text.append("")
    text+=["## 如何解释","",
           "给定这张时延表及这组位置，受约束的任意策略都不能优于逐层块的最大节省之和。不同宽度的组合已对未补偿 P127 的七组输入做完整枚举，每个宽度保留风险最小的一组起点，另加入原始及联合选区。每种行补偿可能另有未进表的位置。上表没有覆盖改变后的全部宽度，也没有衡量从其他请求动态选择窗口的收益。","",
           "重复使用计时数据来择快会抬高估计，分半验证用于观察这种偏差。未见输入的保护成本、真实误差及后续层输入变化须在整模另测。这里的近似条件不能用来证明任意硬件、任意算子或任意起点的速度上限。","",
           "[原标定规则下的共享决策](REGIONS.md) · [实测时延](TIME.md) · [数值假设](SCALES.md) · [计算程序](ceiling.py) · [逐层最优选择](../evidence/consumer_ceiling.json)"]
    return "\n".join(text)+"\n"


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--runs",type=Path,nargs="+")
    a.add_argument("--build",action="store_true")
    x=a.parse_args()
    assert __debug__
    if x.runs:
        save(E/"consumer_relax_clock.json",gather(x.runs))
    s=summary(load(E/"consumer_gain_cost.npz"))
    body=document(s)
    p=E/"consumer_ceiling.json"
    if x.build:
        save(p,s)
        (C/"CEILING.md").write_bytes(body.encode())
    else:
        assert read(p)==s and (C/"CEILING.md").read_text(encoding="utf8")==body
    print("\n".join(body.splitlines()[13:36]))
