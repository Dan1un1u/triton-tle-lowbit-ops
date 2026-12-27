"""Validate a four-arm table crossover and estimate matched net savings.

Bootstrap contiguous groups of four paired requests. This retains all four
execution positions in the Latin square. This is a sensitivity analysis for
the observed run, not a hardware independent confidence guarantee.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np

from common_engine import ARMS,KEY,read_plans,stamp,sequence,pair_sequence,exclude
from fit_clock import save
from region_bank import E,read

C=Path(__file__).resolve().parent
NAMES=("hotpot","squad","lookup")
COLUMNS=("prefill_s","decode_s","wall_s")
LABELS=dict(off="全浮点 PV",current="现行混合 PV",history="共同历史一致",union="严格候选取快")


def validate(d,natural,plans,qa,fixed=None,*,parent=None):
    if fixed is None:
        fixed=read(E/"prefix_live_local.json")["formal"]
    setup=d["build"]
    assert d["done"] and d["mode"]=="FULL_DECODE_ONLY" and d["arm"]=="portable"
    assert setup["board"]==fixed["board"] and setup["k640"]==KEY
    assert setup["sampler"]==fixed["sampler_sha"] and setup["short"]==fixed["early_sha"]
    assert setup["decode"]==fixed["live_decode"]
    assert setup["files"]["consumer_plans.json"]==sha256((C/"common_plans.json").read_bytes()).hexdigest()
    if parent is None:
        assert setup["panel"]==(96 if natural else 0)
    else:
        assert natural and setup["panel"]==384 and setup["exclude"]==exclude(parent)
        assert setup["parent"]==stamp(parent) and d["prompt"]==parent["prompt"]
        for key in ("board","k640","short","decode","sampler"):
            assert setup[key]==parent["build"][key]
        for key in ("common_engine.py","consumer_plans.json","length_driver.py"):
            assert setup["files"][key]==parent["build"]["files"][key]
    assert d["tables"]=={k:stamp(v) for k,v in plans.items()}
    assert d["forced"]==bool(not natural)
    n=(96 if parent is None else 288) if natural else d["rounds"]
    assert d["rounds"]==1 if natural else n>=8 and n%4==0
    assert len(d["rows"])==n and len(d["warmups"])==4
    expected={r[4]:(r[1],j) for j,r in enumerate(qa["meta"]) if r[3]==32768}
    assert len(expected)==384
    out={k:[] for k in (ARMS if parent is None else ARMS[:2])}
    subjects={}
    matches=0
    baseline=[]
    for i,block in enumerate([d["warmups"],*d["rows"]],-1):
        order=list(ARMS) if i<0 else (sequence(i) if parent is None else list(pair_sequence(i)))
        assert [v["name"] for v in block]==order
        for row in block:
            name=row["name"]
            assert row["index"]==i and row["control"]==dict(calls=96,table=stamp(plans[name]))
            assert row["ctx"]==32768 and row["policy"]==29 and row["input_moves"]==[0,96,192]
            assert row["forced"]==(0 if natural else 128) and row["graphs"]==127 and row["request_ticks"]==131
            assert row["route"]=="candidate" and row["int8_qk"]==row["bounded"]==192
            assert row["calls"]=={"24576":96,"32768":96}
            assert row["binaries"]==dict.fromkeys(row["calls"],KEY)
            assert row["history"]==dict.fromkeys(row["calls"],"p800_history_640_depth3")
            assert row["early"]==row["direct_sample"]=={"8192":48,"16384":48}
            assert len(row["events_ms"])==5 and min(row["events_ms"])>0
            assert row["projection"]==dict.fromkeys(("qkv","o","qscale"),192)
            assert len(row["repairs"])==4 and min(row["repairs"])>=0 and max(row["repairs"])<=48
            assert row["wall_s"]>=row["prefill_s"]+row["decode_s"]>0
            if i<0:
                continue
            out[name].append(row)
            if natural:
                inp=row["input"]
                assert inp==block[0]["input"] and subjects.setdefault(inp,i)==i
                dom,j=expected[inp]
                assert dom==row["domain"] and type(row["score"]["correct"]) is bool
                if name=="current":
                    ref=qa["measure"]["prefix-live-local"]["samples"][j]
                    baseline.append(qa["measure"]["w8a8"]["samples"][j][0])
                    if row["output_hash"]==ref[3]:
                        assert ref[0]==int(row["score"]["correct"])
                        matches+=1
    if natural:
        assert len(subjects)==n and Counter(r["domain"] for r in out["off"])==dict(hotpot=n//2,squad=n//4,lookup=n//4)
        if parent is not None:
            assert set(subjects).isdisjoint(setup["exclude"])
            assert set(subjects)|set(setup["exclude"])==set(expected)
    else:
        assert len({r["output_hash"] for block in d["rows"] for r in block})==1
    return out,matches,baseline


def bootstrap(vals,anchor,n=10000):
    assert len(vals)==len(anchor) and len(vals)%4==0
    rng=np.random.default_rng(226703)
    r=len(vals)//4
    ids=rng.integers(0,r,size=(n,r))
    def draw(v):
        return v.reshape(r,4).mean(1)[ids].mean(1)
    raw=draw(vals)
    rel=raw/draw(anchor)
    return dict(ci_ms=np.quantile(raw,[.025,.975]).tolist(),ci_ratio=np.quantile(rel,[.025,.975]).tolist())


def summary(d,natural,fixed=None):
    qa=read(E/"prefix_qa.json")
    v,matches,w8=validate(d,natural,read_plans(C/"common_plans.json"),qa,fixed)
    n=len(v["off"])
    obs={k:1000*np.array([[row[c] for c in COLUMNS] for row in ra]) for k,ra in v.items()}
    assert all((m>0.).all() and np.isfinite(m).all() for m in obs.values())
    def panel(hit):
        score={}
        for dom in NAMES:
            mask=np.array([r["domain"]==dom for r in v["off"]])
            score[dom]=dict(hit=int(hit[mask].sum()),total=int(mask.sum()))
        return dict(arms=score,macro=float(np.mean([z["hit"]/z["total"] for z in score.values()])),
                    hits=int(hit.sum()))
    stats={}
    keys={}
    for k,x in obs.items():
        stats[k]=dict(mean_ms=x.mean(0).tolist(),median_ms=np.median(x,axis=0).tolist(),
                      mean_events_ms=np.mean([r["events_ms"] for r in v[k]],axis=0).tolist(),
                      repairs=np.sum([r["repairs"] for r in v[k]],axis=0).tolist())
        if natural:
            keys[k]=np.array([int(r["score"]["correct"]) for r in v[k]])
            stats[k]["score"]=panel(keys[k])
    contrasts={}
    for ref in ("off","current"):
        deltas={}
        for cand in ARMS[1:]:
            if cand==ref:
                continue
            paired=obs[ref]-obs[cand]
            gains=paired[:,2]
            base=obs[ref][:,2]
            events=np.subtract(stats[ref]["mean_events_ms"],stats[cand]["mean_events_ms"])
            cell=dict(net_ms=paired.mean(0).tolist(),events_ms=events.tolist(),median_ms=np.median(paired,axis=0).tolist(),
                      late_ms=float(events[2:4].sum()),wins=int((gains>0).sum()),line_ms=float(base.mean()*.01),
                      fraction=float(gains.sum()/base.sum()),**bootstrap(gains,base))
            if natural:
                change=keys[cand]-keys[ref]
                cell.update(output_match=sum(u["output_hash"]==w["output_hash"] for u,w in zip(v[cand],v[ref])),
                            gained=int((change>0).sum()),lost=int((change<0).sum()))
            deltas[cand]=cell
        contrasts[ref]=deltas
    return dict(n=n,wall_elapsed=d["elapsed"],stats=stats,comparisons=contrasts,
                repeat=matches,w8=panel(np.array(w8)) if natural else None)


def document(data):
    out=["# 同一进程内只更换整数区域","",
         "单张 P800，Qwen3-30B-A3B-Instruct-2507。每条请求输入 32,768，四个 8,192 分块，生成 128 个 token，Decode 图重放 127 次。四组共用权重、排程、图和矩阵接口，均为 INT8 QK。每轮在同一进程内轮换四组。只更换 48 × 4 的区间表，浮点 PV 组也执行同样的表读取。","",
         "共同历史与严格择快两组只用来测量绑定约束和选区收益。三类留出材料中的逐层偏差需另外对照[完整输出复核](HELD.md)。任一层达到 1% 的组合仅保留为对照，不进入默认路径。","",
         "每次请求前准备指向表的引用，完成后检查设备表内容摘要、两段各 96 次长历史发射和 96 次区间表读取。切换和收据校验均在请求计时外。未在评测请求上拟合区间。",""]
    for phase,x in data.items():
        nat=phase=="natural"
        out+=["## "+("自然生成" if nat else "固定轨迹"),"",
              f"每组 {x['n']} 条。下表为算术平均。整请求由单独的墙钟计时，包含阶段间空隙。","",
              "| 表 | Prefill ms | Decode ms | 整请求 ms |"+(" 命中 | 三任务等权得分 |" if nat else ""),
              "|---|---:|---:|---:|"+("---:|---:|" if nat else "")]
        for arm,y in x["stats"].items():
            p,d,w=y["mean_ms"]
            line=f"| {LABELS[arm]} | {p:.2f} | {d:.2f} | {w:.2f} |"
            if nat:
                line+=f" {y['score']['hits']}/{x['n']} | {y['score']['macro']:.2%} |"
            out.append(line)
        out+=["","| 参照 | 候选 | Prefill 节省 ms | Decode 节省 ms | 净省 ms | 区间 ms | 占比 | 快于参照 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for ref,choices in x["comparisons"].items():
            for tag,row in choices.items():
                p,d,w=row["net_ms"]
                a,b=row["ci_ms"]
                out.append(f"| {LABELS[ref]} | {LABELS[tag]} | {p:+.2f} | {d:+.2f} | {w:+.2f} | [{a:+.2f}, {b:+.2f}] | {row['fraction']:+.3%} | {row['wins']}/{x['n']} |")
        out+=["","两条 1% 内部判断线分别为"+"、".join(
            f"{LABELS[k]} 的 {v['mean_ms'][2]*.01:.2f} ms" for k,v in list(x["stats"].items())[:2])+"。"]
        if nat:
            out+=["",f"同一批题，原生 W8A8 已有自然输出命中 {x['w8']['hits']}/{x['n']}，三任务等权 {x['w8']['macro']:.2%}。现行表本次与 384 题档案逐题输出摘要相同的有 {x['repeat']}/{x['n']} 条。96 题是 384 题的子集，只用来观察候选是否有明显问题，不能证明等效。"]
        out+=[""]
    out+=["## 统计边界","",
          "按四轮拉丁方为一组，保留每个请求的四种配置共同重采样，10,000 次，给出每对耗时差的 2.5% 和 97.5% 分位数。固定轨迹仅检验计时重复性。自然生成的实际 token 可不同，连带改变路由、回退和 Decode 的时间。两组都按原始执行顺序保留全部计时，正值表示节省。","",
          "[区间表](common_plans.json) · [交替运行](common_engine.py) · [校验与统计](engine_stats.py) · [配对读数](../evidence/consumer_engine.json)"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--pair",type=Path,nargs=2)
    args=ap.parse_args()
    assert __debug__
    path=E/"consumer_engine.json"
    raw=dict(zip(("fixed","natural"),map(read,args.pair))) if args.pair else read(path)["raw"]
    assert raw["fixed"]["prompt"]==raw["natural"]["prompt"]
    results={key:summary(d,key=="natural") for key,d in raw.items()}
    doc=dict(raw=raw,summary=results)
    body=document(results)
    if args.pair:
        save(path,doc)
        (C/"ENGINE.md").write_bytes(body.encode())
    else:
        assert read(path)==doc and (C/"ENGINE.md").read_text(encoding="utf8")==body
    print(body)
