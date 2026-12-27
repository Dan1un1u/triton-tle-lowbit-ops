"""Schematic of the R44 history pipeline and an independent timing trace."""
import argparse
from pathlib import Path
from html import escape

from report44 import load
from overview44 import INK, MUTED, BLUE, ACCENT, TEAL, GRID


def times(source):
    trace=load(source)
    assert trace["diagnostic_only"]
    values=[]
    for length in ("8192","16384","24576","32768"):
        chunk=trace["per_chunk"][length]
        def group(key):
            return sum(chunk[key+"_"+arm]["total_ms"] for arm in ("matched","pv"))
        for key in ("history","tail","pack"):
            assert sum(chunk[key+"_"+arm]["count"] for arm in ("matched","pv"))==48
        cost=sum(z["total_ms"] for name,z in chunk.items() if name.startswith("calibrate_"))
        assert (cost>0)==(source=="trace50fp8" and length=="16384")
        values.append((group("history"),group("tail"),group("pack")+cost,chunk["write"]["total_ms"]))
    return values


def draw():
    left,right=[times("trace50"+suffix) for suffix in ("fp16","fp8")]
    diff=[sum(a)-sum(b) for a,b in zip(zip(*left),zip(*right))]
    pressure=load("rate54")["cases"][0]
    assert (pressure["context"],pressure["layer"])==(32768,47)
    t=pressure["median_ms"]
    marginal=(t["fp16.3"]-t["fp16.2"])/(t["fp8.3"]-t["fp8.2"])
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="998" viewBox="0 0 1440 998" role="img" aria-labelledby="title desc">',
       '<title id="title">S5000 历史核中的 FP8 矩阵乘与在线 Softmax</title>',
       '<desc id="desc">按消费时间配对预取。上半部分为计算依赖示意。下方为同卡一次完整模型追踪的四个分块与相应开销。</desc>',
       '<rect width="1440" height="998" fill="#FCFDFE"/>',
       '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#142B42">']
    def box(x,y,w,h,c,r=0):
        s.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{c}"/>')
    def label(x,y,v,size=19,color=INK,weight=400,anchor="start"):
        s.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{color}">{escape(str(v))}</text>')
    def rule(x1,y1,x2,y2,c=GRID,width=1):
        s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"/>')
    def arrow(x,y):
        rule(x,y,x+20,y,MUTED,2)
        s.append(f'<path d="M {x+14} {y-5} l8 5 -8 5" fill="{MUTED}"/>')
    label(55,48,"S5000   /   Qwen3-30B-A3B-Instruct-2507     ·     R44",20,ACCENT,650)
    label(55,103,"FP8 PV 如何加速长上下文 Attention",39,INK,700)
    label(55,141,"INT8 物理 KV 页与 Decode 保持不变。首块、敏感层、逻辑首页和因果尾段保留 FP16 PV。",20,MUTED)
    rule(55,166,1385,166,GRID,2)
    label(55,208,"配对预取与计算依赖",25,INK,680)
    label(1385,207,"历史段的稳态迭代  ·  示意宽度不表示耗时",18,MUTED,400,"end")
    items=[
        ("01   同时取数","当前 K  ·  INT8","前一块 V  ·  E4M3","一次等齐两组 TME 搬运",BLUE,"#E9F1FD"),
        ("02   连续提交矩阵乘","当前 QK  →  INT32","上轮 P × V  →  FP32","先等当前 QK 完成",BLUE,"#E9F1FD"),
        ("03   与 PV 重叠","应用 Q、K 尺度","计算当前块的 FP32 指数","保留未舍入的指数权重",ACCENT,"#DFF3EC"),
        ("04   更新在线状态","等上轮 PV 完成","更新 FP32 部分和与分母","打包 FP8 权重供下轮使用",ACCENT,"#DFF3EC")]
    for i,(title,a,b,c,fg,bg) in enumerate(items):
        x=55+342*i
        box(x,228,304,160,bg,11)
        label(x+19,265,title,22,fg,680)
        for j,line in enumerate((a,b,c)):
            label(x+19,301+31*j,line,19,INK)
        if i<3:
            arrow(x+311,308)
    label(55,427,"V 暂存",19,ACCENT,650)
    label(157,427,"恢复逐 token 尺度，用首块估计的逐通道中心和步长重编码。第二块标定一次，后续两块复用。",19)
    label(55,461,"最终输出",19,ACCENT,650)
    label(157,461,"浮点尾核归并历史状态，用浮点分母归一化，恢复 V 的步长和中心，写出 BF16。",19)
    rule(55,488,1385,488,GRID,2)
    label(55,531,"历史核累计时延",25,INK,680)
    for x,c,v in [(368,BLUE,"FP16 双缓冲"),(572,TEAL,"FP8 三缓冲，含保护层")]:
        box(x,514,18,16,c,2)
        label(x+27,529,v,18,MUTED)
    label(55,568,"每块固定 8K 新 query，按总 KV 长度分组。每项为 48 层累计，单位 ms。",17,MUTED)
    start=144
    factor=1.26
    for z in range(6):
        x=start+factor*100*z
        rule(x,588,x,867,GRID)
        label(x,891,str(z*100),16,MUTED,400,"middle")
    for i,(orig,pv) in enumerate(zip(left,right)):
        y=592+i*70
        label(55,y+32,str((i+1)*8)+"K",20,INK,600)
        for j,(d,c) in enumerate(((orig,BLUE),(pv,TEAL))):
            v=d[0]
            box(start,y+j*26,v*factor,19,c,2)
            label(start+v*factor+10,y+j*26+16,f"{v:.2f}",17,c,650)
    rule(866,511,866,894,GRID,2)
    label(900,531,"四块累计净节省",25,INK,680)
    label(900,568,"FP16 用时减去 R44 用时，单位 ms。负值代表新增开销。",17,MUTED)
    for i,(title,delta) in enumerate(zip(("历史核","浮点尾核与恢复","暂存与标定","写页"),diff)):
        y=617+46*i
        label(900,y,title,20)
        label(1374,y,f"{delta:+.2f}",22,TEAL if delta>=0 else "#A24429",650,"end")
        rule(900,y+13,1378,y+13)
    box(895,792,490,105,"#F0F4F8",9)
    label(913,823,"另测第 47 层 32K 历史核，固定双缓冲",18,INK,600)
    label(913,853,f'额外 PV 矩阵乘的边际吞吐约 {marginal:.2f}×。',18)
    label(913,882,f'完整历史核的实际加速约 {t["fp16.1"]/t["fp8.1"]:.3f}×。',18)
    rule(55,920,1385,920,GRID,2)
    label(55,952,"7 号卡同题追踪，左图和右侧净节省含调度与格式变化。下方框内单独用矩阵压力实验对照两种精度。",17,MUTED)
    label(55,979,"追踪仅用于解释设备耗时。各项不包括模型其他计算与主机等待，不能相加代替无插桩的端到端墙钟。",17,MUTED)
    return "\n".join(s+["</g></svg>",""])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    arg=p.parse_args()
    path=Path(__file__).with_suffix(".svg")
    image=draw().encode("utf-8")
    if arg.check:
        assert path.read_bytes()==image
    else:
        path.write_bytes(image)
