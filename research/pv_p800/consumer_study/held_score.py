"""Disentangle sparse, non-repaired rows from a full production response."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import math

from region_bank import E,read
from held_replay import ARMS,PREVIOUS,CHECK,merge,BINARY
from gain_score import load,series
from fit_clock import save
import numpy as np

C=Path(__file__).resolve().parent


def combine(folders):
    docs={}
    for folder in folders:
        for p in folder.glob("*.json"):
            q=read(p)
            key=q["domain"],q["index"]
            assert p.stem==f"{key[0]}-{key[1]}" and key not in docs
            docs[key]=q
    assert set(docs)=={(s,i) for s in CHECK for i in range(96,192)}
    return [docs[s,i] for s in CHECK for i in range(96,192)]


def audit(rows,*,fixed=None):
    if fixed is None:
        fixed=read(E/"prefix_live_local.json")["formal"]
    tag=fixed["board"]
    plans=C/"common_plans.json"
    digest=sha256(plans.read_bytes()).hexdigest()
    words=read(plans)
    conf={key:merge(words[key]) for key in ARMS}
    gains=load(E/"consumer_gain_cost.npz")
    out={k:[] for k in ARMS}
    ref=[]
    seen=set()
    for x in rows:
        domain,j=x["domain"],x["index"]
        assert domain in CHECK and 96<=j<192 and (domain,j) not in seen
        seen.add((domain,j))
        assert x["prior"]==PREVIOUS and x["board"]==tag and x["plans"]==digest and x["binary"]==BINARY
        assert x["controls"]=={name:z[j%48] for name,z in conf.items()}
        d=x["record"]
        assert d["before_after"] and d["timing"] is None and len(d["source"])==64
        assert d["arms"]["127"]["vs_capture"]==0 and set(d["arms"])=={"127",*ARMS}
        for item in (d["zero"],*d["arms"].values()):
            assert item["invalid"]==[0,0,0] and item["zeros"]>=0 and item["tiles"]>=0
            assert len(item["marks"])==6 and len(item["production_digest"])==64
        r=d["zero"]
        n=r["production_energy"]
        assert n>0
        ref.append(n)
        ids,_,e,err=series(gains,j-96,"flat",slice(7,None))
        z=CHECK.index(domain)
        for name in ARMS:
            record=d["arms"][name]
            total=record["production_error"]
            if words[name][j-96]==[0]*4:
                assert total==0 and record["production_digest"]==r["production_digest"]
            ratio=math.sqrt(total/n)
            take=[ids.index(w) for w in words[name][j-96]]
            sampled=math.sqrt(float(err[z,np.arange(4),take].sum())/float(e[z].sum()))
            assert 0<=total and math.isfinite(ratio)
            out[name].append([domain,j,sampled,ratio,record["tiles"]-r["tiles"],total])
    assert len(rows)==len(seen)==288
    result={}
    for k,arr in out.items():
        largest=max(arr,key=lambda x:x[3])
        sampled=max(arr,key=lambda x:x[2])
        alarms=[x for x in arr if max(x[2:4])>=.01]
        result[k]=dict(pooled=math.sqrt(sum(v[5] for v in arr)/sum(ref)),peak=largest[:4],
                       original=sampled[:4],over=sum(t[3]>=.01 for t in arr),
                       sparse=sum(t[2]>=.01 for t in arr),alerts=alarms,
                       diff=sum(q[4] for q in arr),changed=sum(q[4]!=0 for q in arr))
    return result


def page(q):
    out=["# 用完整层输出复核留出行上的警报","",
         "最初按物理行组抽检，共同历史表在双语第 151 个层块、两段分别择快的表在双语第 183 个层块超过 1%。先查这两份，再查其余 286 份，不按结果改表。三种文本是非计分的压力输入，与 384 个下游题目分开。","",
         "保留每份输入的 Q/K/V 整数或浮点操作数和尺度。三组状态原来由策略 21 采集，先让当前 K640 读取当时的控制表，恢复旧版修复规则并与采集的输出逐位比较。随后在同一输入上分别用现行、共同历史、严格择快和全浮点 PV，全组使用生产修复。开关表以外的操作相同。","",
         "每个配置检查 288 × 8,192 × 32 × 128 个 BF16 元素。表中 L2 是换 PV 合同引起的偏差，参照为同 K640、同 QK、同一份编码 V 的浮点 PV。抽检用未回退行和数值模拟，实机全量还包含保护和最终 BF16 写回。","",
         "| 配置 | 抽检 ≥1% | 全量 ≥1% | 合并 L2 | 最差层块 L2 | 最差位置 | 回退数发生变化的层块 |",
         "|---|---:|---:|---:|---:|---|---:|"]
    names=dict(current="现行",history="共同历史",union="严格择快")
    for key,v in q.items():
        d,i,_,peak=v["peak"]
        out.append(f"| {names[key]} | {v['sparse']}/288 | {v['over']}/288 | {v['pooled']:.4%} | {peak:.4%} | {d} {i} | {v['changed']}/288 |")
    out+=["","## 两类检查中至少一项达到 1% 的位置","",
          "| 配置 | 输入 | 层块序号 | 抽检 L2 | 全量 L2 | 多出修复块数 |",
          "|---|---|---:|---:|---:|---:|"]
    for k,v in q.items():
        for d,i,x,y,n,_ in v["alerts"]:
            out.append(f"| {names[k]} | {d} | {i} | {x:.4%} | {y:.4%} | {n:+d} |")
    out+=["","层块序号为整条 32K 请求中的零基索引。不同策略共享同一份输入，未传播各自前一层的输出。本项没有计时，也不主张在其他请求上保证误差。","",
          "[全量回放](held_replay.py) · [逐项核验](held_score.py) · [原始汇总](../evidence/consumer_held.json) · [同精度对拍](CONTROL.md)"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--runs",type=Path,nargs="+")
    args=a.parse_args()
    assert __debug__
    path=E/"consumer_held.json"
    rows=combine(args.runs) if args.runs else read(path)["raw"]
    ans=audit(rows)
    doc=dict(raw=rows,summary=ans)
    body=page(ans)
    if args.runs:
        save(path,doc)
        (C/"HELD.md").write_bytes(body.encode())
    else:
        assert doc==read(path) and body==(C/"HELD.md").read_text(encoding="utf8")
    print(body)
