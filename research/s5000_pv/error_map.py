"""Peak layer errors for 48 real prompts, with precision and coverage shown explicitly."""
from argparse import ArgumentParser
from pathlib import Path
from html import escape
from one_compare import compare

INK="#172D44"
MUTED="#465F74"
PALETTE=["#DEE3EB","#AAE0D9","#59BDAF","#157668","#F7BD5F","#CA4937"]
LABELS=["FP16 保护","<0.25%","0.25–0.5%","0.5–0.75%","0.75–1%","≥1%"]
GRID="#F2F6F8"


def band(peak):
    return 0 if not peak["fp8"] else 1+sum(peak["l2"]>=v for v in (.0025,.005,.0075,.01))


def render(base):
    facts,points=compare(base)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 872" width="1440" height="872" role="img" aria-labelledby="title desc">',
           '<title id="title">S5000 各层 Attention 算法偏差</title>',
           '<desc id="desc">每个格子为同一层同一上下文在四十八条实际任务输入上观测的最大相对 L2。灰色使用浮点保护。红色代表达到或超过百分之一。</desc>',
           '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
    def label(x,y,s,size=18,color=INK,weight=400,align="start"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{align}" font-weight="{weight}">{escape(str(s))}</text>')
    def rect(x,y,w,h,color,r=0,tip=""):
        title="<title>"+escape(tip)+"</title>" if tip else ""
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}">{title}</rect>')
    rect(0,0,1440,872,GRID)
    rect(0,0,1440,124,INK)
    label(42,52,"S5000   /   混合 PV 在哪些层偏差较大",33,"white",700)
    label(42,94,"Qwen3-30B-A3B-Instruct-2507   ·   48 条真实任务提示   ·   48 层   ·   4 个 8K 分块   ·   每套策略 9,216 个完整输出",19,"#DFEAF2")
    label(1395,57,"相对冻结 FP16 PV",21,"#9DE8DA",600,"end")
    label(1395,91,"算法偏差  /  相对 L2",18,"#DFEAF2",400,"end")
    label(44,164,"按层取 48 条输入中的最大值",20,INK,600)
    for j,txt in enumerate(LABELS):
        x=441+j*163
        rect(x,146,20,20,PALETTE[j],3)
        label(x+29,163,txt,16)
    for arm,name in enumerate(("pv","guarded")):
        summary=facts[name]
        high=summary["all"]["peak"]
        y=191+arm*290
        rect(29,y,1382,273,"white",12)
        label(50,y+37,"保护 "+str(len(summary["protected"]))+" 层",23,INK,700)
        label(282,y+36,f'合并 L2   {summary["all"]["global_l2"]:.3%}',18,MUTED,600)
        label(527,y+36,f'最大值   {high["l2"]:.3%}   ·   第 {high["layer"]} 层，{high["context"]//1024}K',18,MUTED,500)
        n=summary["all"]["at_least_one_percent"]
        label(1381,y+36,f'偏差 ≥1%    {n} / 9,216',19,"#AD3B27" if n else "#006457",700,"end")
        data=points[name]
        cells={}
        for r in data:
            cells.setdefault((r["context"],r["layer"]),[]).append(r)
        assert len(cells)==192 and all(len(s)==48 for s in cells.values())
        label(54,y+73,"层序号",15,MUTED)
        for k in range(48):
            x=123+26*k+4*(k//8)
            label(x+12,y+73,str(k),14,MUTED,600 if k%8==0 else 400,"middle")
            for j,ctx in enumerate((8192,16384,24576,32768)):
                tile=cells[ctx,k]
                peak=max(tile,key=lambda row:row["l2"])
                assert len({t["fp8"] for t in tile})==1
                top=y+84+44*j
                if not k:
                    label(54,top+26,str(ctx//1024)+"K",17,MUTED,500)
                info=("混合 PV" if peak["fp8"] else "FP16 PV")
                tip=f'第 {k} 层，{ctx//1024}K，{info}，最大 {peak["l2"]:.4%}，样本 {peak["index"]}'
                rect(x,top,24,40,PALETTE[band(peak)],3,tip)
                if peak["l2"]>=.01:
                    label(x+12,top+27,"!",18,"white",700,"middle")
    label(43,805,"横轴为层序号，纵轴为当前块结束时的总 KV 长度。同一前向中共享各层的 QKV，比较全部 8,192 × 32 × 128 个输出值。",17,MUTED)
    label(43,838,"HotpotQA 24 条，SQuAD 12 条，多字段检索 12 条。此图衡量算法变化，PyTorch 同合同实现误差与下游分数另行报告。",17,MUTED)
    return "\n".join(parts+["</svg>",""])


if __name__=="__main__":
    p=ArgumentParser()
    for arg in ("base","out"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    args.out.write_bytes(render(args.base).encode())
