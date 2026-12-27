"""Fill the remaining 288 PV-only pairs, without retuning or repeating the 96."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from engine_stats import validate,C,NAMES,COLUMNS
from region_bank import E,read
from common_engine import read_plans
from fit_clock import save


def clustered(subjects,groups,n=10000):
    """Stratified bootstrap over source clusters, separately within each task."""
    rng=np.random.default_rng(23816)
    draws=np.zeros((n,3))
    used=set()
    for task in NAMES:
        cells=[]
        for links in groups[task]:
            assert used.isdisjoint(links)
            used.update(links)
            assert all(subjects[h][0]==task for h in links)
            cells.append([len(links),*np.array([subjects[h][1:] for h in links]).sum(axis=0)])
        cell=np.asarray(cells)
        for j in range(0,n,256):
            who=rng.integers(len(cell),size=(min(256,n-j),len(cell)))
            totals=cell[who].sum(1)
            draws[j:j+len(who)]+=totals[:,1:]/totals[:,:1]/len(NAMES)
    assert used==set(subjects)
    # columns: current, off, official W8A8
    return {key:np.quantile(draws[:,a]-draws[:,b],[.025,.975]).tolist()
            for key,a,b in (("pv",0,1),("model",0,2),("fp",1,2))}


def paired(a,b,n=10000):
    """Bootstrap complete four-round blocks in each of the two tests."""
    rng=np.random.default_rng(143183)
    both=[]
    for i,(x,y) in enumerate(zip(a,b)):
        assert x.shape==y.shape and x.ndim==1 and len(x)%4==0 and min(x.min(),y.min())>0
        size=len(x)//4
        keys=rng.integers(size,size=(n,size))
        block=np.stack([x-y,x],axis=1).reshape(size,4,2).sum(1)
        both.append(block[keys].sum(axis=1))
    t=sum(both)
    return dict(ci_ms=np.quantile(t[:,0]/sum(map(len,a)),[.025,.975]).tolist(),
                ci_fraction=np.quantile(t[:,0]/t[:,1],[.025,.975]).tolist())


def devices(rows):
    """Secondary checks. Never subset the headline estimate by outcome."""
    assert len(rows)>0
    obs=np.asarray([[[*v["events_ms"],*(1000*v[k] for k in COLUMNS)] for v in t] for t in rows])
    assert obs.shape==(len(rows),2,8) and np.isfinite(obs).all()
    a=obs[:,0]-obs[:,1]
    matched=np.array([x["output_hash"]==y["output_hash"] for x,y in rows])
    unchanged=np.array([x["repairs"]==y["repairs"] for x,y in rows])
    assert all(x["repairs"][:2]==y["repairs"][:2] for x,y in rows)
    groups={}
    for key,mask in (("total",np.ones(len(a),bool)),("match",matched),("change",~matched),
                     ("stable",unchanged),("unstable",~unchanged)):
        if not mask.any():
            continue
        selected=a[mask]
        groups[key]=dict(n=len(selected),mean_ms=selected.mean(0).tolist(),
                         p_ms=np.quantile(selected[:,-1],[.05,.50,.95]).tolist())
    return groups


def combine(first,last,fixed=None):
    qa=read(E/"prefix_qa.json")
    plans=read_plans(C/"common_plans.json")
    tests=[validate(first,True,plans,qa,fixed),validate(last,True,plans,qa,fixed,parent=first)]
    catalog={v[4]:(v[1],v[2],i) for i,v in enumerate(qa["meta"]) if v[3]==32768}
    assert len(catalog)==384
    rows=[r for a,b,c in tests for r in zip(a["off"],a["current"])]
    assert len(rows)==384 and {r[0]["input"] for r in rows}==set(catalog)
    data={}
    up=down=eq=0
    for off,cur in rows:
        d,h,i=catalog[off["input"]]
        assert h not in data and cur["domain"]==off["domain"]==d
        x,y=(int(k["score"]["correct"]) for k in (cur,off))
        data[h]=(d,x,y,int(qa["measure"]["w8a8"]["samples"][i][0]))
        eq+=int(cur["output_hash"]==off["output_hash"])
        up+=int(x>y)
        down+=int(y>x)
    results=dict(n=len(rows),matched=eq,best=up,lost=down,stable=sum(t[1] for t in tests))
    parts={}
    for i,tag in enumerate(("current","off","w8a8"),1):
        totals=[]
        for d in NAMES:
            points=[r[i] for r in data.values() if r[0]==d]
            totals.append([sum(points),len(points)])
        parts[tag]=dict(by_task=totals,hits=sum(h for h,n in totals),macro=float(np.mean([h/n for h,n in totals])))
    results.update(scores=parts,ci_score=clustered(data,read(E/"prefix_ci.json")["groups"]["bundles"]))
    phases=[]
    refs=[]
    candidates=[]
    for subset in (rows[:96],rows[96:],rows):
        t=1000*np.array([[[v[key] for key in COLUMNS] for v in r] for r in subset])
        x,y=t[:,0,:],t[:,1,:]
        savings=x-y
        assert len(subset)==len(t)
        if len(subset)<384:
            refs.append(x[:,2])
            candidates.append(y[:,2])
        phases.append(dict(n=len(t),ms_off=x.mean(0).tolist(),ms_cur=y.mean(0).tolist(),
                           mean=savings.mean(0).tolist(),median=np.median(savings,axis=0).tolist(),
                           hits=int((savings[:,2]>0).sum()),fraction=float(savings[:,2].sum()/x[:,2].sum()),
                           requirement=float(.01*x[:,2].mean())))
    results.update(speed=phases,**paired(refs,candidates),devices=devices(rows))
    return results


def table(v):
    t=["# 384 道题只切换 PV 的复核","",
       "每次都保持同一张 P800、同一份 K640、INT8 QK、相同 KV 和同一专家派发。单并发，32K 输入、8K 分块，生成 128 个 token，图重放 127 次。每个请求都校验设备区间表。参考组全程用 FP16 PV，实验组只改为现行 P127 混合区域。正值表示开 P127 更快。","",
       "前 96 题来自四组交错，补齐其余 288 题时只运行这两组，按四题轮换先后。两批用不同的进程，每一题的两组始终在同一个进程。以输入摘要核对，去重后正好覆盖天垓 384 题。两批之间没有调整区域。","",
       "| 题数 | 浮点 PV 整请求 ms | 混合 PV 整请求 ms | Prefill 省 ms | Decode 省 ms | 整请求省 ms | 占浮点 PV 整请求 | 1% 所需 ms |",
       "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in v["speed"]:
        f,g=x["ms_off"][2],x["ms_cur"][2]
        p,d,u=x["mean"]
        t.append(f"| {x['n']} | {f:.2f} | {g:.2f} | {p:+.2f} | {d:+.2f} | {u:+.2f} | {x['fraction']:+.3%} | {x['requirement']:.2f} |")
    a,b=v["ci_ms"]
    l,r=v["ci_fraction"]
    x=v["speed"][-1]
    t+=["",f"按两批各自四题一组进行 10,000 次配对重抽。整请求均值差的 95% 区间为 [{a:+.2f}, {b:+.2f}] ms，比例区间 [{l:+.3%}, {r:+.3%}]。"
        f"混合版本用时更短的有 {x['hits']}/384 题。每题差值的中位数 {x['median'][2]:+.2f} ms。所有请求均保留，未按延迟删除长尾。","",
        "## 节省出现在哪个阶段","",
        "对每题先用浮点 PV 的设备事件间隔减去混合 PV 的事件间隔，再取平均。头两块没有开启整数 PV。"
        "输出相同按完整 128 个 token 的摘要判断，回退计数按四个块的层数向量比较。下面各小组交叉，未用于剔除任何请求。","",
        "| 样本 | 条数 | 8K | 16K | 24K | 32K | Decode | 整请求墙钟 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,label in (("total","所有配对"),("match","输出相同"),("change","输出不同"),
                      ("stable","回退计数相同"),("unstable","回退计数不同")):
        if key in v["devices"]:
            sub=v["devices"][key]
            time=sub["mean_ms"]
            t.append(f"| {label} | {sub['n']} | "+" | ".join(f"{m:+.3f}" for m in time[:5]+time[-1:])+" |")
    t+=["","时间单位为毫秒。设备事件覆盖整个 Prefill 块的模型执行和相邻调度间隔，不能当作独立的 Attention 耗时。"
        "阶段事件和整请求墙钟分别计量。按输出或回退分组是事后观察，不能当成干预实验。","",
        "## 任务表现","",
        "| 配置 | Hotpot | SQuAD | 检索 | 总命中 | 三项等权 |",
        "|---|---:|---:|---:|---:|---:|"]
    for k,title in (("w8a8","原生 W8A8，同题归档"),("off","只用浮点 PV"),("current","现行混合 PV")):
        z=v["scores"][k]
        t.append("| "+title+" | "+" | ".join(f"{a}/{b}" for a,b in z["by_task"])+f" | {z['hits']}/384 | {z['macro']:.2%} |")
    t+=["",f"两种 PV 的 128 个输出 token 摘要相同 {v['matched']}/384。打开 P127 后 {v['best']} 题由错转对，{v['lost']} 题由对转错。"
        f"现行混合与前一次四种长度评测中同一 32K 输入的摘要相同 {v['stable']}/384。每道题计分至首个 EOS。",""]
    for key,title,i,j in (("pv","混合 PV 相对浮点 PV","current","off"),("model","混合 PV 相对原生 W8A8","current","w8a8"),
                           ("fp","浮点 PV 相对原生 W8A8","off","w8a8")):
        a,b=v["ci_score"][key]
        gap=v["scores"][i]["macro"]-v["scores"][j]["macro"]
        t.append(f"- {title}，等权命中率差 {100*gap:+.2f} 个百分点，95% 区间 [{100*a:+.2f}, {100*b:+.2f}]。")
    t+=["","各任务内按原 379 组来源和共享前缀聚类，10,000 次重抽，以上区间按每一对独立报告，未做多重比较校正。题集已在项目中多次使用，不能视为新盲测或精度等效证明。原生 W8A8 仅引用同题表现，不混入配对计时。","",
        "[首批 96 题](ENGINE.md) · [补充 288 题](../evidence/consumer_pair384.json) · [配对与核验](paired_panel.py)"]
    return "\n".join(t)+"\n"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--extra",type=Path)
    a=p.parse_args()
    assert __debug__
    path=E/"consumer_pair384.json"
    first=read(E/"consumer_engine.json")["raw"]["natural"]
    final=read(a.extra) if a.extra else read(path)["extra"]
    v=combine(first,final)
    record=dict(extra=final,summary=v)
    t=table(v)
    if a.extra:
        save(path,record)
        (C/"PAIRED.md").write_bytes(t.encode())
    else:
        assert record==read(path) and t==(C/"PAIRED.md").read_text(encoding="utf8")
    print(t)
