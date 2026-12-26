"""Build a self-contained SVG summary from stats.py and vendor_routes.py."""
from pathlib import Path
import argparse
from html import escape
import json

INK="#132A40"
MUTED="#506579"
ACC="#036958"
BLUE="#255490"
GRAY="#E3EBF2"


def draw(summary, routes, primary="pv"):
    timing=summary["timing"]
    assert primary in timing
    names={"bf16":"官方 BF16","frozen":"冻结 W8A8","matched":"新调度 FP16 PV","pv":"FP8 PV · 保护 7 层","guarded":"FP8 PV · 保护 22 层"}
    rows=[(k,v) for k,v in names.items() if k in timing]
    result="7 层保护" if primary=="pv" else "22 层保护"
    extra=(len(rows)-3)*63
    perf=summary["paired"][primary+"_vs_bf16"]["speed"]
    qual=summary["quality"]
    compare=summary["paired"][primary+"_vs_frozen"]["quality"]
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 {872+extra}" width="1440" height="{872+extra}" role="img" aria-labelledby="title desc">',
           '<title id="title">摩尔线程 S5000 长序列推理实测</title>',
           '<desc id="desc">上图展示三种方案的每请求平均时间。下方分别展示厂商和自研算子的完整边界时延、混合方案与冻结版的下游任务分数。</desc>',
           '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
    def label(x,y,s,size=18,color=INK,weight=400,anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')
    def rect(x,y,w,h,fill,r=0):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{fill}"/>')
    rect(0,0,1440,872+extra,"#F3F7FA")
    rect(0,0,1440,122,INK)
    label(42,51,"摩尔线程 S5000   /   32K 长序列推理",34,"white",700)
    label(44,91,"Qwen3-30B-A3B-Instruct-2507    ·    单卡    ·    并发 1    ·    8K 分块    ·    128 输出    ·    384 条自然生成",19,"#D6E2F0")
    label(1397,61,f'{perf["wall_s"]["ratio"]:.3f}×',48,"#90E9D7",700,"end")
    label(1397,94,result+" · 整请求相对 BF16",18,"#E0EBF6",400,"end")
    rect(28,140,1384,306+extra,"white",12)
    label(52,180,"每条请求平均耗时",24,INK,700)
    label(287,180,"单位为秒，色块内标整请求占比",17,MUTED)
    for j,(txt,color) in enumerate([("Prefill",BLUE),("Decode",ACC)]):
        rect(830+j*128,162,16,16,color,3)
        label(854+j*128,177,txt,17)
    label(1165,179,"整请求",17,MUTED,400,"end")
    label(1380,179,"相对 BF16",17,MUTED,400,"end")
    ref=timing["bf16"]["wall_s"]["mean"]
    for j,(arm,name) in enumerate(rows):
        m=timing[arm]
        y=203+63*j
        wall=m["wall_s"]["mean"]
        label(52,y+29,name,18,ACC if arm==primary else INK,700 if arm==primary else 500)
        x=267
        for k,color in (("prefill_s",BLUE),("decode_s",ACC)):
            val=m[k]["mean"]
            w=789*val/ref
            rect(x,y,w,44,color)
            label(x+w/2,y+29,f"{val/wall:.1%}",18,"white",600,"middle")
            x+=w
        label(1165,y+30,f"{wall:.3f}",22,INK,600,"end")
        label(1380,y+30,f"{ref/wall:.3f}×",22,ACC if arm==primary else INK,700,"end")
    parts.append(f'<g transform="translate(0,{extra})">')
    left=ref/1.5-timing[primary]["wall_s"]["mean"]
    label(52,424,f"{result}方案距 1.5× 时间上限的余量为 {left*1000:.1f} ms。整请求含引擎调用开销，两个阶段的占比之和可能略低于 100%。",17,MUTED)
    rect(28,463,621,332,"white",12)
    rect(667,463,745,332,"white",12)
    label(51,505,"Attention 尾块",23,INK,700)
    label(622,505,"8K 新查询 / 32K 总 KV",17,MUTED,400,"end")
    med=routes["median_ms"]
    for j,(key,name) in enumerate([("fp16_paged","厂商分页 FP16"),("bf16_paged","厂商分页 BF16"),("fp16_gather","收集后连续 FP16"),("pv","混合 FP8 PV")]):
        y=536+j*48
        v=med[key]
        label(51,y+20,name,17,INK,600 if j==3 else 400)
        rect(209,y,262*v/med["fp16_paged"],27,ACC if j==3 else "#92A7C1",3)
        label(622,y+21,f"{v:.3f} ms",18,INK,600,"end")
    label(51,750,"同一组真实 QKV，含当前块写页和各自准备开销。",16,MUTED)
    label(51,775,"连续 FP16 包含 K/V 页收集，计时中关闭 profiler。",16,MUTED)
    label(692,505,"下游任务 · "+result,23,INK,700)
    label(1384,505,"得分 %，差值与 95% 区间为百分点",17,MUTED,400,"end")
    for x,txt in [(946,"BF16"),(1040,"冻结版"),(1139,"混合版"),(1385,"混合版 − 冻结版")]:
        label(x,544,txt,16,MUTED,500,"end")
    tests=[("hotpot","token_f1","HotpotQA F1"),("squad","token_f1","SQuAD F1"),("lookup","fields","字段命中率"),("all","em","整体 EM"),("macro","em","宏平均 EM")]
    for j,(dom,key,name) in enumerate(tests):
        y=580+j*42
        rect(691,y-26,691,1,GRAY)
        label(692,y,name,17)
        for x,k in [(946,"bf16"),(1040,"frozen"),(1139,primary)]:
            score=qual[k]["macro_em"] if dom=="macro" else qual[k][dom][key]
            label(x,y,f"{100*score:.2f}",17,ACC if k==primary else INK,600 if k==primary else 400,"end")
        pair=compare["macro_em"] if dom=="macro" else compare[dom]
        if key!="em":
            pair=pair[key]
        lo,hi=pair["ci"]
        label(1385,y,f'{100*pair["delta"]:+.2f}  [{100*lo:+.2f}, {100*hi:+.2f}]',16,INK,400,"end")
    label(38,827,"整模各组在同一张 S5000 上测试。自研模型均为 W8A8。混合版在历史段使用 E4M3，敏感层、首页和因果尾段保留 FP16 PV。",17,MUTED)
    label(38,853,"vLLM-MUSA 0.28.0    ·    关闭前缀复用    ·    Decode 图重放 127 次    ·    按任务与分片配对重采样 20,000 次",16,MUTED)
    return "\n".join(parts+["</g>","</svg>",""])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stats",type=Path)
    p.add_argument("routes",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--primary",default="pv",choices=("pv","guarded"))
    args=p.parse_args()
    args.dest.write_bytes(draw(json.loads(args.stats.read_bytes()),json.loads(args.routes.read_bytes()),args.primary).encode())
