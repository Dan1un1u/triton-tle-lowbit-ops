"""Hold the binary fixed. Remeasure preselected plans and check EVERY output.

The final two engine candidates are fixed ahead of measurement. Never use a
test prompt to retune individual layers. A failed safety check disqualifies
the entire plan. The 1% layer-only relaxation is a diagnostic, never served.
"""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import median

from region_bank import E,BINARY,read
from time_bank import control_words
from fit_clock import save
from common_engine import pack,ARMS
from gain_score import load,evaluate

C=Path(__file__).resolve().parent
ORDER=("same","history","lone","union")
ALL=("current",*ORDER,"limit")
LABEL=dict(current="当前 P127",same="所有位置一致",history="完整历史一致",
           lone="各块独立",union="严格候选取快",limit="仅留逐层 1% 约束")


def selection():
    fixed=read(E/"consumer_pick.json")["tables"]
    trials={k:fixed[k] for k in ORDER}
    trials["limit"]=read(E/"consumer_ceiling.json")["methods"]["flat"]["only_layer"]["tables"]
    return trials


def inspect(choices,packet,*,fixed=None):
    if fixed is None:
        fixed=read(E/"prefix_live_local.json")["formal"]
    banks=read(C/"region_inputs.json")
    assert fixed["k640"]==BINARY==packet["binary"] and packet["board"]==fixed["board"]
    assert sha256((C/"plans.json").read_bytes()).hexdigest()==packet["plans"]
    assert list(packet["rows"])==list(map(str,range(96,192)))
    active=banks["active"]
    words=pack(active)
    tables={"current":active,**choices}
    series={name:dict(ms=[],sse=[],legacy=[],changed=0,repair=0,wins=0,halves=[[],[]]) for name in ALL}
    energy=[]
    ms=[]
    repairs=0
    zeros=0
    for i,r in enumerate(packet["rows"].values()):
        assert r["before_after"] and r["source"]==banks["sources"][i] and r["arms"]["127"]["vs_capture"]==0
        assert set(r["arms"])=={"127",*choices} and set(r["controls"])==set(choices)
        assert set(r["timing"])=={"zero",*r["arms"]}
        for t in r["timing"].values():
            assert 0<t["ms"]<100 and t["ms"]==median(t["samples_ms"]) and len(t["samples_ms"])==9
        baseline=r["zero"]
        power=baseline["production_energy"]
        energy.append(power)
        assert power>0 and r["power"]>0
        ref=r["timing"]["zero"]
        ms.append(ref["ms"])
        repairs+=baseline["tiles"]
        zeros+=baseline["zeros"]
        state={}
        for col in ("zero",*ALL):
            if col=="zero":
                value=baseline
                entry=[0]*4
            else:
                slot="127" if col=="current" else col
                entry=tables[col][i]
                if col!="current":
                    inp=[[0]*4,entry] if any(entry) else [entry]
                    assert r["controls"][col]==control_words(inp,words[i%48],i+96)[-1]
                value=r["arms"][slot]
                a=series[col]
                t=r["timing"][slot]
                a["ms"].append(ref["ms"]-t["ms"])
                a["sse"].append(value["production_error"])
                a["legacy"].append(math.sqrt(value["error"]/r["power"]))
                a["changed"]+=int(value["production_digest"]!=baseline["production_digest"])
                a["repair"]+=value["tiles"]
                a["wins"]+=int(t["ms"]<ref["ms"])
                for index in range(2):
                    a["halves"][index].append(median(ref["samples_ms"][index::2])-median(t["samples_ms"][index::2]))
            assert len(value["marks"])==6 and all(len(v)==64 for v in value["marks"])
            assert len(value["production_digest"])==64 and value["invalid"]==[0,0,0]
            assert value["zeros"]>=0 and value["tiles"]>=0
            signature=(value["marks"],value["production_digest"],value["tiles"])
            assert state.setdefault(tuple(entry),signature)==signature
    results={}
    gains=load(E/"consumer_gain_cost.npz")
    for name,row in series.items():
        errors=[math.sqrt(x/p) for x,p in zip(row["sse"],energy)]
        assert all(math.isfinite(x) for x in errors)
        samples=evaluate(gains,"flat",tables[name])
        obs=row["ms"]
        results[name]=dict(saved_ms=sum(obs),by_chunk=[sum(obs[:48]),sum(obs[48:])],
                           splits=[sum(h) for h in row["halves"]],
                           combined=math.sqrt(sum(row["sse"])/sum(energy)),
                           worst=max(errors),worst_slot=96+errors.index(max(errors)),
                           over=[j+96 for j,x in enumerate(errors) if x>=.01],
                           legacy_worst=max(row["legacy"]),samples=samples,
                           changed=row["changed"],repairs=row["repair"],wins=row["wins"])
    return dict(zero_ms=sum(ms),repairs=repairs,zeros=zeros,shape=[96,8192,32,128],
                board=packet["board"],binary=BINARY,choices=results)


def cleared(summary):
    """Admit to research crossover only. Require a separate held-out audit
    for any production use. The controls are never installed as defaults.
    """
    rules=read(E/"consumer_pick.json")["tables"]
    for k in ARMS[1:]:
        row=summary["choices"][k]
        assert not row["over"] and row["samples"]["train"]["worst"]<.01,(k,row["over"])
    return {k:rules[k] for k in ARMS}


def report(results):
    text=["# 独立复测选区和完整层输出","",
          "排好候选后重新计时，未把挑选时的最短记录当作复测。每个层块轮换顺序，各 9 轮。表中的毫秒是同批次关闭 PV 量化的两波 K640 中位数减去各候选的两波中位数，再跨层块求和。这里没有计入主核以外的修复与后续层传播。","",
          f"浮点 PV 主核合计 {results['zero_ms']:.3f} ms，触发 {results['repairs']} 个修复块。两条路径都保留 INT8 QK。全量比较在生产修复后进行，参考为同输入、同调度、同编码 KV 的浮点 PV。覆盖 96 × 8,192 × 32 × 128 个 BF16 输出元素。","",
          "| 选区 | 24K 节省 ms | 32K 节省 ms | 合计 ms | 全量相对 L2 | 最大层块相对 L2 | 超限层块 | 留出三类输入抽检超限 | 修复块 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,v in results["choices"].items():
        a,b=v["by_chunk"]
        q=v["samples"]["hold"]
        text.append(f"| {LABEL[key]} | {a:.3f} | {b:.3f} | {v['saved_ms']:.3f} | {v['combined']:.4%} | {v['worst']:.4%} | {len(v['over'])}/96 | {q['bad']}/{q['n']} | {v['repairs']} |")
    text+=["","上述 L2 是 PV 算法偏差。实现验收另用同精度、相同舍入与修复的 PyTorch 对照。这里使用历史 SF29 同一请求的各层输入，候选会带来后续层分布变化，因此这批数据只适合做独立层回放。留出输入的超限数来自抽样行，不能当作完整输出的超限率。","",
           "保留原始捕获所用的修复顺序以逐元素核对旧样本，同时使用当前生产修复顺序复算误差。两次审计夹住计时，检查分子、分母、峰值、未写入哨兵、全量结果及相同选区的一致性。","",
           "[复核脚本](confirmation.py) · [原始读数及摘要](../evidence/consumer_confirmation.json) · [候选选择](TIME.md)"]
    return "\n".join(text)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--emit",action="store_true")
    ap.add_argument("--from-device",type=Path)
    args=ap.parse_args()
    assert __debug__
    src=C/"plans.json"
    target=E/"consumer_confirmation.json"
    plans=selection()
    if args.emit:
        assert not args.from_device
        save(src,plans)
        print("plans",sha256(src.read_bytes()).hexdigest())
    else:
        assert plans==read(src)
        raw=read(args.from_device) if args.from_device else read(target)["raw"]
        scores=inspect(plans,raw)
        doc=report(scores)
        packet=dict(raw=raw,summary=scores)
        if args.from_device:
            save(target,packet)
            (C/"CONFIRM.md").write_bytes(doc.encode())
            save(C/"common_plans.json",cleared(scores))
        else:
            assert read(target)==packet and (C/"CONFIRM.md").read_text(encoding="utf8")==doc
            assert read(C/"common_plans.json")==cleared(scores)
        print(doc)
