"""Rebuild the standalone 1440x998 SVG from the pinned benchmark summaries."""
from pathlib import Path
import argparse
from html import escape
from report44 import ARM,load,ci

ROOT=Path(__file__).resolve().parent
INK="#142B42"
MUTED="#43596E"
GRID="#DAE4EC"
ACCENT="#006050"
BLUE="#2559A0"
TEAL="#087366"


def draw():
    d=load("stage44-summary")
    same=load("same52-summary")
    assert d["n"]==same["n"]==384
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="998" viewBox="0 0 1440 998" role="img" aria-labelledby="title desc">',
       '<title id="title">S5000 长序列 Attention 的 FP8 PV 实测</title>',
       '<desc id="desc">主卡 384 条，每次 32K 输入、8K 分块、128 输出。第二张卡控制写页器和调度，拆分量化与三缓冲的增量。</desc>',
       '<rect x="0" y="0" width="1440" height="998" fill="#FCFDFE"/>',
       '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#142B42">']
    def box(x,y,w,h,c,r=0):
        s.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{c}"/>')
    def label(x,y,v,size=20,color=INK,weight=400,anchor="start"):
        s.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{color}">{escape(str(v))}</text>')
    def rule(x1,y1,x2,y2,c=GRID,width=1):
        s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"/>')
    label(55,49,"S5000   /   Qwen3-30B-A3B-Instruct-2507",20,ACCENT,650)
    label(55,104,"FP8 PV 对 32K 整请求的贡献",40,INK,700)
    label(55,146,"单卡 TP=1   ·   8K 分块   ·   128 输出   ·   并发 1   ·   自然生成   ·   关闭前缀复用   ·   Decode 图重放 127 次",19,MUTED)
    speed=d["comparisons"]["candidate vs bf16"]["speedup"]
    label(1380,87,f'{speed["mean"][2]:.3f}×',54,ACCENT,700,"end")
    label(1380,121,"主卡相对官方 BF16",19,ACCENT,500,"end")
    rule(54,172,1384,172,GRID,2)
    label(55,217,"同卡整模对照",27,INK,700)
    label(255,216,"5 号卡 · 384 条 · 平均时延",19,MUTED)
    for x,c,txt in [(755,BLUE,"Prefill"),(883,TEAL,"Decode"),(1026,"#CEDAE2","框架其余开销")]:
        box(x,199,18,17,c,3)
        label(x+27,214,txt,18,MUTED)
    label(1242,216,"单位为 ms",18,MUTED)
    label(55,266,"配置",17,MUTED)
    x0=295
    for x in range(6):
        left=x0+x*121
        rule(left,280,left,610)
        label(left,266,str(x*1000),16,MUTED,400,"middle")
    label(1072,266,"整请求",17,MUTED,400,"end")
    label(1375,266,"加速比  [95% 区间]",17,MUTED,400,"end")
    for i,key in enumerate(("bf16","frozen","previous","matched","candidate")):
        y=291+65*i
        active=key=="candidate"
        t=d["arms"][key]["ms"]
        pre,dec,total=[t[k]["mean"] for k in ("prefill","decode","wall")]
        c=ACCENT if active else INK
        label(55,y+28,ARM[key],21,c,700 if active else 500)
        x=x0
        for a,col in ((pre,BLUE),(dec,TEAL),(total-pre-dec,"#CEDAE2")):
            w=.121*a
            box(x,y,w,42,col)
            if w>54:
                label(x+w/2,y+28,f"{a/total:.1%}",19,"white",650,"middle")
            x+=w
        label(1072,y+28,f"{total:,.1f}",21,c,700 if active else 500,"end")
        text="1.000×" if i==0 else ci(d["comparisons"][key+" vs bf16"]["speedup"],2,4)
        label(1375,y+28,text,18,c,700 if active else 450,"end")
    label(55,644,"R30 和 R44 均保留 4、14、45 层浮点保护。上图的 FP16 双缓冲已采用新写页器与配对预取。",18,MUTED)
    rule(54,672,1384,672,GRID,2)
    label(55,719,"把量化与缓冲级数分开测",27,INK,700)
    label(405,717,"2 号卡 · 384 组三路交替 · 相同写页器、QK 和 Decode",19,MUTED)
    for i,key in enumerate(("matched","double","candidate")):
        x=55+454*i
        box(x,748,418,135,"#EFF4F9" if i==0 else "#E7F4F1",12)
        label(x+22,779,ARM[key],20,INK,650)
        t=same["arms"][key]["ms"]["wall"]
        label(x+22,827,f'{t["mean"]:,.2f} ms',33,ACCENT if i else INK,700)
        if i:
            pair="double vs matched" if i==1 else "candidate vs double"
            r=same["comparisons"][pair]["saved_ms"]
            content=f'省 {ci(r,2,2)} ms'
        else:
            content="相同双缓冲下的浮点对照"
        label(x+22,863,content,18,MUTED)
    label(55,922,"下排按从左到右的相邻方案报告整请求净节省。区间按提示配对重抽样 20,000 次。不同板卡间不直接相减。",18,MUTED)
    label(55,958,"两批数据均为独立的单卡运行。方括号表示 95% 区间。每个色块的数字为该段占整请求的百分比。",18,MUTED)
    s+=["</g>","</svg>"]
    return "\n".join(s)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    path=ROOT/"overview44.svg"
    data=draw()
    if a.check:
        assert path.read_text(encoding="utf8")==data
    else:
        path.write_bytes(data.encode())
    print(path)
