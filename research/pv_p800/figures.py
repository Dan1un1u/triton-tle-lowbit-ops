"""Render the P800 measurement figures from de-identified JSON only.

Requires Pillow and an installed CJK sans font. Use P800_FONT and
P800_BOLD to select custom TTF, OTF or TTC files when necessary.
"""
from functools import lru_cache
from pathlib import Path
import json
import os
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
ROOT=HERE/"evidence"
ART=HERE/"figures"
INK="#122c46"
MUTED="#4c6477"
TEAL="#007d72"
BLUE="#3569bb"
ORANGE="#b34923"
GOLD="#c98a10"
GRAY="#808c99"
PALE="#edf2f6"
LINE="#dae6ec"
S=2
W=1720


def evidence(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


@lru_cache(maxsize=48)
def font(size, bold):
    path=os.getenv("P800_BOLD" if bold else "P800_FONT")
    if not path:
        stem="msyhbd.ttc" if bold else "msyh.ttc"
        path=next((str(p) for p in [
            Path("C:/Windows/Fonts")/stem,
            Path("/usr/share/fonts/opentype/noto")/("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")
        ] if p.is_file()),None)
    if not path:
        raise FileNotFoundError("Set P800_FONT and P800_BOLD")
    return ImageFont.truetype(path,size*S)


class Figure:
    def __init__(self,h):
        self.h=h
        self.im=Image.new("RGB",(S*W,S*h),"#f2f6f9")
        self.draw=ImageDraw.Draw(self.im)

    def save(self,name):
        ART.mkdir(exist_ok=True)
        self.im.resize((W,self.h),Image.Resampling.LANCZOS).save(ART/(name+".png"),optimize=True)

    def text(self,x,y,t,size=23,color=INK,b=False,anchor="lm",limit=None):
        f=font(size,b)
        box=self.draw.textbbox((round(S*x),round(S*y)),t,font=f,anchor=anchor)
        assert box[0]>=0 and box[2]<=W*S and box[1]>=0 and box[3]<=self.h*S,(box,t)
        if limit is not None:
            assert box[2]-box[0]<=limit*S,(t,(box[2]-box[0])/S,limit)
        self.draw.text((round(S*x),round(S*y)),t,font=f,fill=color,anchor=anchor)

    def rect(self,x,y,w,h,c,r=0):
        self.draw.rounded_rectangle(tuple(round(S*v) for v in (x,y,x+w,y+h)),radius=int(r*S),fill=c)

    def line(self,x1,y1,x2,y2,c=LINE,width=1):
        self.draw.line(tuple(round(S*v) for v in (x1,y1,x2,y2)),fill=c,width=S*width)

    def point(self,x,y,c,r=6):
        self.draw.ellipse((S*(x-r),S*(y-r),S*(x+r),S*(y+r)),fill=c)

    def tag(self,x,y,title):
        self.text(x,y,title,29,INK,True,limit=745)

    def header(self,k,title,desc):
        self.rect(0,0,W,162,INK)
        self.text(49,34,k,19,"#9ee1d4",True)
        self.text(48,87,title,39,"white",True,limit=W-100)
        self.text(50,136,desc,20,"#c8d7e6",limit=W-100)

    def legend(self,x,y,c,label):
        self.rect(x,y-7,21,14,c,3)
        self.text(x+31,y,label,21,MUTED)


def mechanism():
    f=Figure(1236)
    f.header("P800    /    01    /    Qwen3-30B-A3B-Instruct-2507",
             "整数 PV 的加速取决于向量处理能否藏进矩阵计算时间",
             "K640 生产历史核  ·  8,192 新查询 / 32,768 总 KV  ·  A 为放宽精度的上限实验，B–D 分别来自独立的受控实验")
    for x in (34,874):
        for y in (184,683):
            f.rect(x,y,812,480,"white",16)
    f.tag(62,224,"A   相同的整数替换会带来相反的结果")
    f.text(62,268,"144 号实机输入，主核中位数（ms），只改变插值与整数区间",20,MUTED)
    f.legend(112,310,ORANGE,"FP32 插值")
    f.legend(320,310,TEAL,"FP16 插值")
    f.text(809,310,"两个版本均用 FP32 累加",19,MUTED,anchor="rm")
    arms=evidence("interaction")["cross"]["rows"]["144"]["arms"]
    yy=lambda v:355+(18-v)*36
    xx=[148,321,494,667]
    for v in (12,14,16,18):
        f.line(116,yy(v),793,yy(v))
        f.text(100,yy(v),str(v),18,MUTED,anchor="rm")
    for x,s in zip(xx,("浮点 PV","4 块整数","24 块整数","全历史内段")):
        f.text(x,604,s,20,MUTED,anchor="mm")
    for prefix,color,dy in (("e2_",ORANGE,-23),("e1_",TEAL,25)):
        ys=[arms[prefix+s]["ms"] for s in ("fp","int4pan","int24","interior")]
        for i in range(1,len(ys)):
            f.line(xx[i-1],yy(ys[i-1]),xx[i],yy(ys[i]),color,4)
        for x,y in zip(xx,ys):
            f.point(x,yy(y),color)
            f.text(x,yy(y)+dy,f"{y:.3f}",20,color,True,"mm")
        f.text(813,yy(ys[-1]),f"{ys[-1]-ys[0]:+.3f}",23,color,True,"rm")
    f.text(62,641,"保护首块、尾部和因果区间。主核时间不含修复和最终归一化。",19,MUTED)
    f.tag(904,224,"B   哪些活动时间发生了重叠")
    f.text(904,268,"191 号输入，方案 26，单元 0 配对任务一波（µs），12 次中位数",20,MUTED)
    w=evidence("waves26")["captures"]["191"]["paired"]["unit0_us"]["medians"]
    for i,(k,label) in enumerate([("wall_us","波内跨度"),("mac","矩阵 MAC"),
            ("ds","布局 DS"),("ew","向量 EW"),("dmai","读入 DMAI"),("dmao","写出 DMAO")]):
        y=320+44*i
        val=w[k]
        f.text(905,y,label,20,INK)
        f.rect(1054,y-10,465,20,PALE,3)
        f.rect(1054,y-10,465*val/w["wall_us"],20,[INK,BLUE,TEAL,TEAL,GRAY,GRAY][i],3)
        f.text(1637,y,f"{val:.1f}",21,INK,True,"rm")
    f.text(904,597,f"MAC 和 EW 同时活跃 {w['mac_ew_overlap']:.1f} µs，MAC 与 DS 同时活跃 {w['mac_ds_overlap']:.1f} µs。",21,TEAL,True)
    f.text(904,639,"横条是按引擎统计的区间并集，起点仅表示零刻度，时间不可相加。",19,MUTED)
    f.tag(62,725,"C   V 预打包减少了读取，却几乎没缩短主核")
    f.text(62,771,"方案 29，96 个层次，同一份运算数据，比较主核时先排除打包成本",20,MUTED)
    p=evidence("prepack")["results"]
    for x,label in zip((65,385,580,805),("总 KV","少读的 V（GB）","原耗时（ms）","减少（ms）")):
        f.text(x,833,label,19,MUTED,True,"lm" if x<100 else "rm")
    f.line(65,861,804,861)
    for i,(k,t) in enumerate(p.items()):
        y=905+i*61
        f.text(65,y,str(int(k)//1024)+"K",24,INK,True)
        for x,v in zip((385,580,805),(t["requested_bytes_saved"]/1e9,t["pinned_ms"],t["saved_ms"])):
            f.text(x,y,f"{v:.4f}",23,INK,False,"rm")
    f.line(65,1002,804,1002)
    saved=sum(t["saved_ms"] for t in p.values())
    mb=sum(t["requested_bytes_saved"] for t in p.values())/1e9
    f.text(65,1049,f"名义少读 {mb:.2f} GB，主核合计仅省 {saved:.3f} ms",28,TEAL,True)
    f.text(65,1096,"分子、分母、峰值、标志和保护前输出均逐位一致。",20,MUTED)
    f.text(65,1131,"读取量按源码请求字节计算，含重复地址，实际 HBM 流量未知。",19,MUTED)
    f.tag(904,725,"D   只改恢复倍率也有误差下限")
    f.text(904,771,"相同 24 个历史面板与码值，抽样合并相对 L2（%）",20,MUTED)
    f.legend(907,820,BLUE,"实际恢复")
    f.legend(1111,820,GRAY,"理想统一倍率")
    f.legend(1361,820,ORANGE,"逐行倍率下界")
    g=evidence("geometry")
    for i,(key,label) in enumerate((("base","校准"),("repeat","重复"),("tables","表格"))):
        y=884+77*i
        f.text(906,y,label,21)
        for j,(name,c) in enumerate((("l2",BLUE),("best_uniform",GRAY),("hull_lower",ORANGE))):
            val=g[key]["pooled"]["24"][name]*100
            height=y-20+j*21
            f.rect(1004,height-6,val*69,12,c,2)
            f.text(1013+val*69,height,f"{val:.2f}",17,c,True)
    f.text(904,1097,"即使每行知道浮点答案，非负重加权也只能在已有方向间组合。",20,ORANGE,True)
    f.text(904,1131,"适用范围限于原码值和同码分母。重做编码会改变可达集合。",19,MUTED)
    f.text(46,1200,"数据来源    research/pv_p800/evidence    /    interaction.json    ·    waves26.json    ·    prepack.json    ·    geometry.json",19,MUTED)
    f.save("mechanism")


def pressure():
    data=evidence("pressure")
    arms=data["rows"]["147"]
    ew=evidence("ew_budget")["by_context"]
    ref=evidence("cache")["rows"]["147"]
    f=Figure(1114)
    f.header("P800    /    02    /    K640    +    XProfiler",
             "相同的低比特矩阵乘，为什么有时更快、有时更慢",
             "8,192 个新查询   ·   总 KV 24K 和 32K   ·   同卡对照   ·   计时与追踪分开运行   ·   正值表示节省")
    for x in (36,870):
        f.rect(x,186,812,422,"white",20)
        f.rect(x,630,812,410,"white",20)
    f.tag(67,230,"A   改变指数路径，PV 收益反转")
    f.text(68,275,"同一请求的两段各 48 层，含归一化与保护重算，单位 ms",20,MUTED,limit=736)
    zero=418
    f.line(zero,309,zero,459,INK,2)
    for j,(label,key) in enumerate((("原 FP32 插值","ew32"),("半精度查表","ew16"))):
        y=344+j*84
        d=sum(v["timing"]["repaired"]["pv_saved_ms"][key] for v in ew.values())
        c=TEAL if d>=0 else ORANGE
        f.text(69,y,label,22,INK,True)
        end=zero+21*d
        f.rect(min(zero,end),y-17,abs(end-zero),34,c,4)
        f.text(end+(12 if d>0 else -12),y,f"{d:+.2f}",24,c,True,"lm" if d>0 else "rm")
    f.line(67,484,815,484)
    f.text(68,525,"只切换浮点 PV 和保护性混合 PV，保留 INT8 QK。",21)
    f.text(68,565,"这是设备端分层重放之和，整模请求另计。",20,MUTED)
    f.tag(901,230,"B   真实少读 11.35%，主核只快 0.023%")
    f.text(902,275,"32K 第 147 号输入   ·   只计消费者   ·   对数值逐位核对",20,MUTED,limit=742)
    f.text(925,321,"V 布局",19,MUTED)
    f.text(1410,321,"HBM 读量",19,MUTED,anchor="rm")
    f.text(1646,321,"主核时延",19,MUTED,anchor="rm")
    from statistics import median
    for j,(name,key,c) in enumerate([("核内编码","pinned",BLUE),("预先打包","packed",TEAL)]):
        a=ref["arms"][key]
        y=370+j*72
        val=median(a["Rd"])/1e9
        f.rect(901,y-28,748,57,PALE,6)
        f.text(925,y,name,22,INK,True)
        f.rect(1063,y-10,val*56,20,c,3)
        f.text(1410,y,f"{val:.3f} GB",22,c,True,"rm")
        f.text(1629,y,f'{a["ms"]:.5f} ms',22,INK,True,"rm")
    f.text(902,525,"外存计数由同板已知拷贝校准，另用读写探针复核。",20)
    f.text(902,565,"预打包成本未计入，属于偏向预打包方案的对照。",20,MUTED)
    f.tag(67,674,"C   增加 V 读取量，寻找流水开始变慢的位置")
    f.text(68,715,"同一输入改变面板重复读取次数，保留原来的锁和同步",19,MUTED)
    left=153
    right=797
    def sx(x):
        return left+(x-2)/14*(right-left)
    def sy(y):
        return 938-(y-12.6)*143
    for num in (12.6,13,13.4,13.8):
        y=sy(num)
        f.line(left,y,right,y,LINE,2)
        f.text(135,y,f"{num:.1f}",17,MUTED,anchor="rm")
    f.text(111,746,"ms",17,MUTED,anchor="rm")
    last=None
    for j,k in enumerate(("pinned","V2","V3","V5")):
        r=arms[k]
        x=sx(r["read_MB"]/1e3)
        y=sy(r["ms"])
        if last:
            f.line(*last,x,y,BLUE,4)
        last=x,y
        f.point(x,y,ORANGE if j==3 else BLUE,7)
        f.text(x,y-23,f'{r["ms"]:.3f}',19,INK,True,"mm")
        f.text(x,960,f'{r["read_MB"]/1e3:.2f}',18,MUTED,anchor="mm")
    f.text(471,1002,"每次发射的 HBM 读取量（GB）",19,MUTED,anchor="mm")
    f.tag(901,674,"D   相同加压，单任务时延增幅更大")
    f.text(902,715,"SDNN 0 独立重放，每种任务的时延中位数（µs）",19,MUTED)
    for j,(s,labels) in enumerate((("paired","成对任务"),("single","单任务"))):
        y=792+114*j
        f.text(904,y+17,labels,22,INK,True)
        for i,(key,c) in enumerate((("pinned",BLUE),("V5",ORANGE))):
            x=1078
            value=data["waves"][key][s]["wall_us"]
            f.rect(x,y+36*i-11,.713*value,23,c,3)
            f.text(x+.713*value+12,y+36*i,f"{value:.1f}",20,c,True)
    f.legend(1068,994,BLUE,"原始读量")
    f.legend(1300,994,ORANGE,"每个 V 面板读 5 次")
    f.text(46,1077,"B–D 中的 GB 为十进制。引擎区间允许重叠，压力实验同时增加了 DMA 及同步负担。局部波次时延不能直接推算硬件峰值。",19,MUTED,limit=1620)
    f.save("overlap")


def recovery():
    v=evidence("targeted")
    f=Figure(1050)
    f.header("P800    /    03    /    32K    ·    8K 尾块    ·    48 层",
             "只重算越界行，减少保护机制放大的计算量",
             "三组独立合成请求的实际模型激活   ·   保留每行风险判据   ·   针对性重算属于新合同   ·   不等同于单次请求加速比")
    domains=[v["domains"][x] for x in ("memo","bilingual","citations")]
    count=sum(d["signal"]["unique"] for d in domains)
    naive=sum(d["signal"]["materialized"] for d in domains)
    for j,(lab,metric,desc) in enumerate((
        ("实际越界行",f"{count:,}","相同分母和峰值规则"),
        ("按 128 行重算",f"{naive:,}","同组正常行一起计算"),
        ("原保护路径计算行数",f"{naive/count:.2f}×","相对实际越界行数"))):
        x=36+j*553
        f.rect(x,187,534,160,"white",16)
        f.text(x+30,219,lab,21,MUTED,True)
        f.text(x+30,275,metric,44,[TEAL,ORANGE,INK][j],True)
        f.text(x+30,320,desc,19,MUTED)
    for x in (36,870):
        f.rect(x,371,812,581,"white",19)
    f.tag(68,415,"A   包含筛选和重排成本后的保护时延")
    f.text(68,458,"达到 8 个保护块的层次逐层配对，各取九轮中位数再求和",19,MUTED)
    f.legend(70,505,BLUE,"整块重算")
    f.legend(270,505,TEAL,"按风险行重算")
    f.text(813,505,"ms",20,MUTED,anchor="rm")
    for i,(d,n) in enumerate(zip(domains,("备忘录","双语","引文"))):
        r=d["replay"]
        y=573+111*i
        f.text(72,y+14,n,23,INK,True)
        for j,(k,c) in enumerate((("full",BLUE),("targeted",TEAL))):
            t=r[k+"_host_ms"]
            f.rect(186,y-14+36*j,t*2.14,26,c,3)
            f.text(199+t*2.14,y+36*j,f"{t:.2f}",21,c,True)
    f.line(69,869,815,869)
    f.text(69,909,"44 次满足条件，43 次采用紧排，保留 1 次整块重算。",19,MUTED)
    f.tag(902,415,"B   同一组 624 行，成本还会花在哪里")
    f.text(902,458,"第 171 号输入   ·   按 KV 头打包为 8 组   ·   设备图重放（ms）",19,MUTED)
    sample=v["components"]["171"]
    f.legend(903,505,ORANGE,"通用索引读写")
    f.legend(1196,505,TEAL,"TLE 原生读写")
    for j,(lab,op) in enumerate((("收集与掩码","pack"),("QK、Softmax、PV","qkpv"),("写回","write"))):
        y=573+j*111
        f.text(902,y+16,lab,19,INK,True)
        for i,(key,c) in enumerate((("generic",ORANGE),("raw",TEAL))):
            a=sample[key][op]
            f.rect(1112,y-14+i*36,max(2.,a*79.),26,c,2)
            f.text(1124+a*79.,y+i*36,f"{a:.3f}",20,c,True)
    f.line(901,869,1651,869)
    f.text(902,909,"相同紧排任务从 8.19 降到 1.51 ms。两版都含部分和归并。",19,MUTED)
    f.text(45,989,"A 包含主机整理、设备调度和同步，排除两边共同的初始保护标志读取。B 只看设备，通用读写对照已准备掩码，原生版含掩码生成。",19,MUTED,limit=1632)
    f.text(45,1022,"两处均为保护段局部测量。与整块保护输出相比，改动后的逐层最大全量 L2 为 0.132%，单独的同实现核验另见技术报告。",19,MUTED,limit=1632)
    f.save("recovery")


def granularity():
    import math
    f=Figure(1238)
    f.header("P800    /    04    /    K640    ·    P127",
             "P 的共享尺度越细，误差越小，整数矩阵的发射次数越多",
             "A 是真实操作数上的数值模拟，B 是单独测得的矩阵服务时间。C 限定每层每 KV 头的一段连续整数区间。")
    r=evidence("frontier")
    widths=(64,32,16,8,4,2,1)
    for x in (36,874):
        f.rect(x,185,810,550,"#ffffff",20)
    f.tag(62,226,"A   同一面板内共享尺度的行数")
    f.text(62,266,"24 个连续整数面板，能量汇总的相对 L2，越低越好",20,MUTED)
    f.legend(72,308,BLUE,"预热")
    f.legend(217,308,TEAL,"重复文本")
    f.legend(406,308,ORANGE,"表格")
    xp=[151+102*i for i in range(7)]
    ya=lambda z:628-z*33.8
    for a in (0,2,4,6,8):
        f.line(121,ya(a),802,ya(a))
        f.text(107,ya(a),str(a)+"%",17,MUTED,anchor="rm")
    for i in range(112,799,14):
        f.line(i,ya(1),i+8,ya(1),GOLD,2)
    f.text(106,ya(1),"1%",17,GOLD,True,"rm")
    for h,c in (("tables",ORANGE),("base",BLUE),("repeat",TEAL)):
        series=[100*r["numerical"][h]["levels"][f"w{w}_b127_p0"]["pooled"][-1] for w in widths]
        for i in range(1,7):
            f.line(xp[i-1],ya(series[i-1]),xp[i],ya(series[i]),c,3)
        for x,v in zip(xp,series):
            f.point(x,ya(v),c,6)
        f.text(161,ya(series[0])+(-22 if h!="repeat" else 22),f"{series[0]:.2f}%",18,c,True)
    for x,w in zip(xp,widths):
        f.text(x,656,str(w),19,MUTED,anchor="mm")
    f.text(68,700,"逐行定标后，三组汇总误差在 0.56% 至 0.87%，仍有单层超限。",19,INK,limit=746)

    f.tag(901,226,"B   完成 64 行等量矩阵发射的周期数")
    f.text(901,266,"191 号 32K 尾块，预编码同一组输入，九次中位数，对数轴",20,MUTED)
    f.legend(902,308,BLUE,"每个分组切换 INT8 恢复倍率")
    f.legend(1280,308,GOLD,"FP16 处理完整 64 行")
    times=r["service"]["results"]["191"]
    fp=times["64_0"]["cycles"]
    xb=[1013+99*i for i in range(7)]
    yb=lambda n:628-((math.log2(n)-8)*45.)
    for n in (256,512,1024,2048,4096,8192,16384):
        f.line(977,yb(n),1643,yb(n))
        f.text(962,yb(n),f"{n:,}",16,MUTED,anchor="rm")
    for x,w in zip(xb,widths):
        v=times[str(w)+"_2"]["cycles"]
        f.rect(x-24,yb(v),48,yb(256)-yb(v),BLUE,3)
        f.text(x,yb(v)-15,f"{v:,.0f}",18,INK,True,"mm")
        f.text(x,656,str(w),19,MUTED,anchor="mm")
    f.line(977,yb(fp),1643,yb(fp),GOLD,2)
    f.rect(1234,yb(fp)-15,186,29,"#fff5d9",5)
    f.text(1327,yb(fp),f"FP16   {fp:.1f} 周期",17,"#806015",True,"mm")
    f.text(902,700,"32 行时已只剩约 7 周期余量。继续细分，发射成本超过浮点。",19,INK,limit=749)

    f.rect(36,756,1648,356,"#ffffff",20)
    f.tag(62,802,"C   既定行组、编码和误差约束下的覆盖上限")
    f.text(62,844,"七类独立校准输入共用一张策略表。抽样层 L2 ≤ 0.40%，每个 KV 头组 ≤ 0.60%。分母为因果可见的查询键对。",21,MUTED)
    z=evidence("oracle")
    f.legend(241,891,TEAL,"现用混合 PV")
    f.legend(492,891,BLUE,"精确枚举上限")
    for j,t in enumerate(("24576","32768")):
        y=954+j*88
        f.text(69,y,("24K","32K")[j],24,INK,True)
        for i,(ctrl,col) in enumerate(((z["production"]["exposure"],TEAL),(z["constrained"],BLUE))):
            v=ctrl[t]["coverage"]
            yy=y+i*32-16
            f.rect(221,yy-11,10055*v,22,col,2)
            f.text(233+10055*v,yy,f"{100*v:.2f}%",19,col,True)
    f.line(1198,882,1198,1078)
    n=sum(u["panels"] for u in z["production"]["exposure"].values())
    m=sum(u["panels"] for u in z["constrained"].values())
    f.text(1246,919,f"{n:,} / {m:,}",41,TEAL,True)
    f.text(1247,970,f"达到所测最高数量的 {100*n/m:.2f}%",21,INK,True)
    f.text(1247,1012,"继续扩大覆盖需要改变区间集合、",20,MUTED)
    f.text(1247,1044,"量化方法或对输入的适配方式。",20,MUTED)
    f.text(45,1158,"A 固定 QK 和 V 量化，改变同一 640 键面板上 P 的共享范围。B 重复发射前 h 行，免去采集、定标和补齐，不代表完整 Attention 的时延。",19,MUTED,limit=1632)
    f.text(45,1195,"C 的上限按样本和候选位置计算，未约束切换次数的代价，未扣事后保护重算。它不等于芯片的速度上限，也不保证新请求满足误差阈值。",19,MUTED,limit=1632)
    f.save("granularity")

if __name__=="__main__":
    mechanism()
    pressure()
    recovery()
    granularity()
