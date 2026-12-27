"""Plot paired score differences without pooling trials or treating fields as iid."""
from pathlib import Path
import argparse
import math
from html import escape
from report44 import load
from overview44 import INK, MUTED, GRID, BLUE, TEAL

ROOT=Path(__file__).resolve().parent


def records():
    blocks=[[],[],[]]
    cols=[("hotpot_token_F1","HotpotQA",0),("squad_token_F1","SQuAD",0),
          ("lookup_field_hit","检索",1),("lookup_EM","检索",2)]
    for k,name in [("stage44","主批"),("extra44","留出")]:
        s=load(k+"-summary")
        for metric,domain,i in cols:
            n=s["groups"][metric.split("_")[0]]
            scores=[s["arms"][arm]["quality"][metric]["mean"] for arm in ("frozen","candidate")]
            diff=s["comparisons"]["candidate vs frozen"]["quality_delta_pp"][metric]
            blocks[i].append((domain+" · "+name,n,*scores,diff))
    fresh=load("fresh57")["stats"]["fresh"]
    assert fresh["n"]==768
    for i,k in [(1,"field"),(2,"exact")]:
        scores=[fresh["arms"][arm][k]["mean"] for arm in ("frozen","candidate")]
        blocks[i].append(("检索 · 新题",fresh["n"],*scores,fresh["delta_pp"]["candidate vs frozen"][k]))
    return blocks


def draw(blocks):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="998" viewBox="0 0 1440 998" role="img" aria-labelledby="title desc">',
         '<title id="title">S5000 32K 生成质量，R44 与冻结自研 W8A8</title>',
         '<desc id="desc">问答按 F1，检索分别按字段和每题八个字段全对计分。同一问题成对抽样，不跨批次合并。</desc>',
         '<rect width="1440" height="998" fill="#FCFDFE"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,t,size=20,c=INK,w=400,a="start"):
        svg.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{a}" fill="{c}" font-size="{size}" font-weight="{w}">{escape(t)}</text>')
    def line(x,y,X,Y,c=GRID,w=1):
        svg.append(f'<line x1="{x:.2f}" y1="{y}" x2="{X:.2f}" y2="{Y}" stroke="{c}" stroke-width="{w}"/>')
    text(55,47,"S5000 / Qwen3-30B-A3B-Instruct-2507",20,TEAL,600)
    text(55,105,"FP8 PV 的下游表现",41,INK,700)
    text(55,148,"对照为冻结自研 W8A8，使用浮点 PV。各批次独立汇报，差值为 R44 减对照，正值更好。",21,MUTED)
    line(55,172,1385,172)
    text(55,211,"任务与批次",18,MUTED)
    for x,v in [(350,"题数"),(495,"冻结 %"),(614,"R44 %"),(1384,"差值 [95% 区间]")]:
        text(x,211,v,18,MUTED,a="end")
    text(856,211,"配对差值，百分点",18,MUTED,a="middle")
    categories=["问答 F1","检索 · 按顺序命中的字段比例","检索 · 每题八个字段全部正确"]
    for start,rows,name in zip((254,501,704),blocks,categories,strict=True):
        span=max(5*math.ceil(max(max(abs(r[-1][k])for k in ("lo","hi")) for r in rows)/5),5)
        def xpos(z):
            return 856+192*z/span
        text(55,start,name,23,INK,650)
        for z in (-span,0,span):
            x=xpos(z)
            text(x,start,str(z) if z<=0 else "+"+str(z),16,MUTED,400,"middle")
            line(x,start+13,x,start+len(rows)*46+18,GRID if z else "#7E95AA",1 if z else 2)
        for i,(tag,n,base,test,d) in enumerate(rows):
            y=start+42+46*i
            a,b,c=[d[k] for k in ("lo","mean","hi")]
            assert abs(test-base-b)<1e-7
            color="#A04421" if c<0 else TEAL if a>0 else BLUE
            text(55,y,tag,19)
            for x,t in ((350,str(n)),(495,f"{base:.2f}"),(614,f"{test:.2f}")):
                text(x,y,t,20,a="end")
            line(xpos(a),y-7,xpos(c),y-7,color,3)
            for v in (a,c):
                line(xpos(v),y-13,xpos(v),y-1,color,2)
            svg.append(f'<circle cx="{xpos(b):.2f}" cy="{y-7}" r="6.5" fill="{color}"/>')
            text(1384,y,f"{b:+.2f}  [{a:+.2f}, {c:+.2f}]",20,color,600,"end")
    line(55,880,1385,880)
    text(55,918,"主批 384 题，留出批 832 题。另以 768 道独立种子检索题复核。横轴刻度因指标而异。",18,MUTED)
    text(55,955,"点为平均差值，横线为 20,000 次配对重抽样的 95% 区间。同一题的八个字段一起抽取。区间跨零不代表等效。",18,MUTED)
    return "\n".join([*svg,"</g>","</svg>"])+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    path=ROOT/"quality44.svg"
    data=draw(records())
    if a.check:
        assert path.read_text(encoding="utf8")==data
    else:
        path.write_bytes(data.encode())
    print(path)
