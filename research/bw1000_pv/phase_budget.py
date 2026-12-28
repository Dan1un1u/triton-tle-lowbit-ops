"""Report the two phase timelines, with separate untimed cross-checks.

Only serialized capture evidence with negligible overlap is drawable as a
partition. Keep graph gaps and the work outside model launches visible.
"""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import statistics

import next_check

PREFILL = (
    ("Attention 主核", ("attention",)),
    ("分页准备和补算", ("stage","other_attention","rescue")),
    ("投影与 QKV、O 编码", ("qkv_projection","other_projection","qkv_producer","encode_o")),
    ("Gate、Up 与 SwiGLU", ("gate_up_swiglu","encode")),
    ("Down", ("down",)),
    ("专家归并与归一化", ("mix","cross_norm","rmsnorm")),
    ("其他设备工作", ("other_experts","other")),
    ("未覆盖时间", ()),
)
DECODE = (
    ("分页 Attention", ("::page_pair","_packet_plus_one")),
    ("QKV、O 与独立归一化", ("_decode_gemv","_o_direct","_hidden_linear","_rmsnorm")),
    ("QKV 和 O 编码", ("_produce","_o_rows")),
    ("路由、TopK 与 Gate/Up", ("::rank_wave_mv","_route_norm","Cijk_Alik_Bljk_BBH_MT32x16x4_")),
    ("SwiGLU 与 Down 归并", ("_decode_down","_swiglu_int8","::tail_wave_mv")),
    ("其他图内工作", ("void at::",)),
    ("图外设备工作", ()),
    ("未覆盖时间", ()),
)
# Decode RMSNorm includes post-Attention normalization when not fused.
COLORS = ("#143D5C","#237B83","#629E85","#CA8243","#A95439","#725776","#647485","#E0E5EB")


def read(folder, name):
    return json.loads((folder/(name+".json")).read_bytes())


def profile(folder):
    next_check.check(folder)
    m=read(folder,"manifest")
    a=read(folder,"activity")
    g=read(folder,"spans")
    solo=read(folder,"solo")
    assert a["graph"]==g["summary"] and a["nodes"]==g["nodes"]
    assert a["layout"]==g["layout"] and a["replays"]==127
    assert [c["keys"] for c in a["chunks"]]==[8192,16384,24576,32768]
    assert len(solo["samples"])==16 and all(
        r["audit"]["graph_replays"]==127 for r in solo["samples"])
    row={"source":m["source"],"board":m["board"],"nodes":g["nodes"],
         "binary":solo["binary"],"policy":solo["refinement"],
         "plain_ms":{k:statistics.median(float(v[k+"_s"]) for v in solo["samples"])*1000
                     for k in ("prefill","decode","wall")}}
    for phase in ("prefill","decode"):
        t=a["phases"][phase]
        busy=t["busy_ms"]
        wall=t["wall_ms"]
        if not -.001<=t["overlap_ms"]<=.05:
            raise ValueError("Cannot partition concurrent streams")
        assert abs(busy+t["uncovered_ms"]-wall)<1.e-4
        if phase=="prefill":
            groups=PREFILL
            raw=Counter()
            for step in a["chunks"]:
                raw.update(step["ms"])
            assert set(raw)<=set().union(*(set(keys) for _,keys in groups))
            x=[sum(raw[k] for k in keys) for _,keys in groups]
            x[-2]+=busy-sum(x)
            assert abs(sum(raw.values())-busy)<1.
            row["prefill_components"]=dict(raw)
        else:
            groups=DECODE
            x=[0.]*len(groups)
            for rec in g["kernels"]:
                hit=[i for i,(_,keys) in enumerate(groups) if any(
                    (k in rec["symbol"] if k.startswith("::") else rec["symbol"].startswith(k))
                    for k in keys)]
                if len(hit)!=1:
                    raise ValueError(f"Ambiguous kernel {rec['symbol'][:70]}")
                x[hit[0]]+=rec["ms"]
            graph=g["summary"]["device_union_ms"]
            assert abs(sum(x)-graph)<.05
            x[-3]+=graph-sum(x)
            x[-2]=busy-graph
            row["graph_ms"]=graph
        x[-1]=t["uncovered_ms"]
        assert min(x)>=0 and abs(sum(x)-wall)<1.e-4
        row[phase]=dict(zip((k for k,_ in groups),x,strict=True))
    return row


def compare(first,second):
    a,b=profile(first),profile(second)
    assert all(a[k]==b[k] for k in ("board","source","binary","policy"))
    return a,b


def table(rows, labels):
    a,b=rows
    print("| 范围 | "+labels[0]+" ms | "+labels[1]+" ms | 净省 ms |")
    print("|---|---:|---:|---:|")
    def line(key,x,y):
        print(f"| {key} | {x:.2f} | {y:.2f} | {x-y:+.2f} |")
    for key in ("prefill","decode","wall"):
        line("无跟踪 "+key,a["plain_ms"][key],b["plain_ms"][key])
    for phase in ("prefill","decode"):
        for k,x in a[phase].items():
            line(phase+" · "+k,x,b[phase][k])
        line(phase+" · 标注区间",sum(a[phase].values()),sum(b[phase].values()))
    line("图内设备并集",a["graph_ms"],b["graph_ms"])
    print("\n每步图内节点从",a["nodes"],"变为",b["nodes"],"。每次请求重放 127 次。",sep="")


def svg(rows, labels):
    """Horizontal lengths use one scale per phase. Shares refer to that row."""
    if any(len(s)>15 for s in labels):
        raise ValueError("Use concise arm labels")
    h=1060
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="{h}" viewBox="0 0 1360 {h}" role="img">',
         '<title>BW1000 单卡固定轨迹的分阶段时延构成</title>',
         '<rect width="1360" height="1060" fill="#F7F8FA"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162D45">']
    def txt(x,y,s,size=19,weight=400,fill="#162D45",anchor="start"):
        out.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{fill}">{html.escape(s)}</text>')
    txt(50,53,"BW1000   /   Qwen3-30B-A3B   /   W8A8",19,700,"#236F75")
    txt(50,103,"固定轨迹下的 Prefill 和 Decode 耗时构成",35,700)
    txt(50,145,"32,768 输入   ·   每块 8,192   ·   128 输出   ·   TP=1   ·   并发 1   ·   每请求重放 127 次 Decode 图",20)
    for i,phase in enumerate(("prefill","decode")):
        y=175+386*i
        out.append(f'<rect x="30" y="{y}" width="1300" height="364" rx="14" fill="white"/>')
        wall=[sum(r[phase].values()) for r in rows]
        txt(55,y+44,["Prefill","Decode"][i],27,700)
        txt(1306,y+44,["四个分块共 192 个层块",f'图节点数 {rows[0]["nodes"]} → {rows[1]["nodes"]}'][i],
            19,500,"#465B71","end")
        for j,r in enumerate(rows):
            pos=208.
            base=y+70+74*j
            txt(56,base+35,labels[j],18,600)
            for (k,n),c in zip(r[phase].items(),COLORS,strict=True):
                width=940*n/max(wall)
                frac=f'{n/wall[j]:.1%}'
                out.append(f'<rect x="{pos:.3f}" y="{base}" width="{width:.3f}" height="55" fill="{c}">'
                           f'<title>{k} · {frac}</title></rect>')
                if width>=51:
                    color="#182E43" if c in ("#E0E5EB","#629E85","#CA8243") else "#FFFFFF"
                    txt(pos+width/2,base+34,frac,16 if width<76 else 19,700,color,"middle")
                pos+=width
            txt(1306,base+35,f"{wall[j]:,.1f} ms",21,600,anchor="end")
        for z,(name,c) in enumerate(zip(rows[0][phase],COLORS,strict=True)):
            x=56+316*(z%4)
            t=y+242+63*(z//4)
            out.append(f'<rect x="{x}" y="{t-14}" width="14" height="14" fill="{c}"/>')
            txt(x+23,t,name,17,600)
            txt(x+23,t+24,"  →  ".join(f'{r[phase][name]/s:.2%}' for r,s in zip(rows,wall)),16,400,"#445970")
    txt(50,983,"每阶段按同一毫秒比例绘制，百分比以各行标注区间的墙钟时间为分母。未覆盖时间包含调度和等待。",18)
    txt(50,1018,"图中为额外一次带跟踪请求。正式速度采用关闭跟踪的自然生成。融合后的工作按实际执行的核归类。",18)
    out.append("</g></svg>")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline",type=Path)
    ap.add_argument("updated",type=Path)
    ap.add_argument("--labels",nargs=2,default=["对照","候选"])
    ap.add_argument("--svg",type=Path)
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    data=compare(args.baseline,args.updated)
    table(data,args.labels)
    if args.svg:
        with args.svg.open("x",encoding="utf-8",newline="\n") as f:
            f.write(svg(data,args.labels))
