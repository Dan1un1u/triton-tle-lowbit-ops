"""Verify raw write sets and the benefit of timing the two issue waves."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import math

import numpy as np

from consumer_waves import check,partition,label,NAMES,BINARY
from fit_clock import save
from region_bank import E,read

C=Path(__file__).resolve().parent
TITLES=("全浮点 PV","现行区域","共同历史一致","严格候选取快")


def summary(raw,*,cfg=None):
    if cfg is None:
        cfg=read(E/"prefix_live_local.json")["formal"]
    p=sha256((C/"common_plans.json").read_bytes()).hexdigest()
    sources=read(C/"region_inputs.json")["sources"]
    assert len(raw)==96
    keys=[label(a,b) for a in NAMES for b in NAMES]
    clock=np.empty((96,16,9))
    risk=np.empty((96,16))
    for i,d in enumerate(raw):
        assert d["board"]==cfg["board"] and d["binary"]==BINARY and d["plan"]==p and d["idx"]==i+96
        partition(i+96)
        row=d["record"]
        check(row)
        assert row["source"]==sources[i]
        for j,k in enumerate(keys):
            t=row["timing"][k]
            a=row["arms"].get(k,row["zero"])
            assert len(t["samples_ms"])==9 and t["ms"]==median(t["samples_ms"])
            assert len(a["consumer_receipt"])==2 and all(len(s)==64 for s in a["consumer_receipt"])
            clock[i,j]=t["samples_ms"]
            risk[i,j]=math.sqrt(a.get("production_error",0.)/row["zero"]["production_energy"])
    assert np.isfinite(clock).all() and (clock>0).all() and np.isfinite(risk).all()
    matrices=[]
    for x in (clock,clock[:,:,::2],clock[:,:,1::2]):
        y=np.median(x,axis=2)
        matrices.append(y[:,0:1]-y)
    obs=matrices[0]
    assert not obs[:,0].any()
    outcomes={k:dict(saved_ms=float(obs[:,j].sum()),worst=float(risk[:,j].max()),
                     failed=int((risk[:,j]>=.01).sum())) for j,k in enumerate(keys)}
    names=np.arange(16).reshape(4,4)
    metrics={}
    for name,choices in (("shared",np.diag(names)),("separate",names.ravel())):
        def choose(s,t):
            # Conditional oracle using all outputs of this input. Its
            # independent half only addresses timing winner's bias.
            valid=(risk[:,choices]<.01)
            assert valid[:,0].all()
            pick=choices[np.argmax(np.where(valid,s[:,choices],-np.inf),axis=1)]
            return float(t[np.arange(len(pick)),pick].sum())
        metrics[name]=dict(selected=choose(obs,obs),
                           first=choose(matrices[1],matrices[2]),second=choose(matrices[2],matrices[1]))
    return dict(outcomes=outcomes,free=metrics,zero_ms=float(np.median(clock[:,0],axis=1).sum()))


def report(z):
    lines=["# 同一面板在两波消费者中的边际贡献","",
        "单次长历史调用有 512 条逻辑任务。第一波发射 192 组双任务，第二波发射 32 组双任务和 64 组单任务。每个单任务的 512 行或每个双任务的 1,024 行共用一份片上 V 操作数。同一波内维持同一 KV 头的选择一致。每波使用预置的 12 个参数，前八个不变，仅在最后四个区间描述字上做交叉对照。","",
        "四种表组成 16 种交叉配置，覆盖 96 份实机输入，每个组合测九次。用已知任务映射把 512 条逻辑任务分成两个不相交的输出集合，分别逐位核对分子、分母和峰值。全量输出相对 L2 在各自的生产修复后计算。","",
        "| 第一波 ↓ / 第二波 → | "+" | ".join(TITLES)+" |","|---|---:|---:|---:|---:|"]
    for a,title in zip(NAMES,TITLES):
        rows=[z["outcomes"][label(a,b)] for b in NAMES]
        lines.append(f"| {title} | "+" | ".join(f"{r['saved_ms']:+.3f} / {r['failed']}" for r in rows)+" |")
    lines+=["",f"每格为相对同批次浮点 PV 的两波总节省（毫秒）和相对 L2 ≥1% 的层块数。浮点主核累计 {z['zero_ms']:.3f} ms。计时不含两个控制表的生成、修复和后续层。不把两波单独替换的差值相加作为总收益。","",
            "| 96 个层块分别择快 | 九轮选并测 | 奇数轮选、偶数轮测 | 偶数轮选、奇数轮测 |",
            "|---|---:|---:|---:|"]
    for k,t in (("shared","两波用同一选择"),("separate","允许两波独立")):
        v=z["free"][k]
        lines.append(f"| {t} | {v['selected']:.3f} | {v['first']:.3f} | {v['second']:.3f} |")
    lines+=["","后表使用本次回放的完整实机输出剔除不合格的层块选项，再从剩下的计时记录里选最快。它允许预先知道测试输入的误差，只作上限诊断，不生成上线表。","",
            "[矩阵入口和逐波检查](consumer_waves.py) · [原始计时与控制证据](../evidence/consumer_waves.json) · [整请求对照](ENGINE.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--runs",type=Path)
    args=ap.parse_args()
    assert __debug__
    path=E/"consumer_waves.json"
    raw=[read(args.runs/f"wave-{i}.json") for i in range(96,192)] if args.runs else read(path)["raw"]
    v=summary(raw)
    y=dict(raw=raw,summary=v)
    text=report(v)
    if args.runs:
        save(path,y)
        (C/"WAVES.md").write_bytes(text.encode())
    else:
        assert read(path)==y and (C/"WAVES.md").read_text(encoding="utf8")==text
    print(text)
