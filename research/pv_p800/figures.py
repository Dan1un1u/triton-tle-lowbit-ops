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

def break_even():
    c=evidence("columns")
    d=evidence("prior")
    f=Figure(1210)
    f.header("P800    /    05    /    K640    ·    共享 V 的代价",
             "扩大整数 PV 的覆盖范围，收益能否抵消补算和重排的代价？",
             "同一块 V 会被多个 64 行查询组读取。少量大概率需要浮点保护时，选列、重排与交接也要占用时延预算。")
    for left in (42,875):
        f.rect(left,193,803,548,"white",18)
    f.tag(72,240,"A   补偿 2.5% 的元素，需要多少列？")
    f.text(72,287,"每个 64 × 640 的 P 面板最多补 1,024 个元素",21,MUTED)
    f.legend(72,332,BLUE,"单个查询组")
    f.legend(320,332,ORANGE,"16 组共用 V 后的键并集")
    for i,(name,label) in enumerate([("base","基础"),("repeat","重复"),("tables","表格")]):
        field=c["domains"][name]["exception_union"]["1024"]
        yy=407+i*101
        f.text(74,yy+3,label,22,INK,True)
        for a,col,slot in ((-17,BLUE,"1"),(20,ORANGE,"16")):
            width=field[slot]["mean"]
            f.rect(159,yy+a-12,567,24,PALE,2)
            f.rect(159,yy+a-12,567*width/640,24,col,2)
            f.text(747,yy+a,f"{width:.0f}",21,col,True)
    f.text(72,692,"各条满刻度为 640 个键。表格输入的并集占约 84%。",20,MUTED,limit=733)

    f.tag(905,240,"B   将整列交给浮点 PV 的成本")
    f.text(905,287,"提前准备好矩阵输入，固定每组发射两次，单位为周期",21,MUTED,limit=734)
    s=c["timing"]["split"]["summary"]["191"]["2"]
    f.legend(905,332,TEAL,"每个键只乘一次")
    f.legend(1203,332,ORANGE,"全浮点参考")
    def x(col):
        return 1004+col
    def y(cost):
        return 632-(cost-300)*.49
    for k in (400,600,800):
        f.line(x(0),y(k),x(576),y(k))
        f.text(977,y(k),str(k),18,MUTED,anchor="rm")
    for k in (0,128,256,384,512):
        f.text(x(k),663,str(k),18,MUTED,anchor="mm")
    f.line(x(0),y(s["fp"]),x(576),y(s["fp"]),ORANGE,2)
    f.text(1593,y(s["fp"]),f"{s['fp']:.0f}",20,ORANGE,True)
    points=[(0,s["integer"]),*zip(s["columns"],s["grouped"])]
    for (a,v),(b,w) in zip(points,points[1:]):
        f.line(x(a),y(v),x(b),y(w),TEAL,3)
    for n,v in points:
        f.point(x(n),y(v),TEAL,6)
        if n in (0,128,384):
            f.text(x(n)+(49 if not n else 0),y(v)+(34 if n==128 else (-13 if not n else -27)),f"{v:.0f}",21,TEAL,True,anchor="mm")
    f.text(904,704,"横轴为每 640 键的浮点列数。保护 384 列时已慢于全浮点。",20,MUTED,limit=739)

    f.rect(42,768,1636,330,"white",18)
    f.tag(72,818,"C   改成整块量化，排序还能花多少时间？")
    f.text(72,862,"用上一块查询预测顺序，比较当前 32K 尾块与已部署整数窗口。",21,MUTED)
    for x0 in (1004,1258):
        f.line(x0,903,x0,1051)
    for pos,label in ((77,"每查询头抽样数"),(398,"主核净省，共 48 层"),(782,"胜出层数"),(1050,"每层可用预算"),(1296,"实测排序及展开增量")):
        f.text(pos,921,label,20,MUTED,True)
    cost=[v["joined"]["sort1"]-v["joined"]["stock"] for v in d["page_checks"].values()]
    for i,(mode,rate) in enumerate((("previous_mean",16),("previous_dense",128))):
        rec=d["estimates"][mode]
        budget=rec["max_extra_us_mean"]
        yy=971+i*64
        f.text(77,yy,f"{rate} 个位置",23,INK,True)
        f.text(398,yy,f"{48*budget/1000:.3f} ms",25,TEAL,True)
        f.text(782,yy,f"{rec['main_wins']} / 48",23,INK,True)
        f.text(1050,yy,f"{budget:.1f} µs",25,TEAL,True)
        f.text(1296,yy,f"{min(cost):.1f}–{max(cost):.1f} µs",25,ORANGE,True)
    f.text(48,1140,"A 为三组非计分输入的仿真。B 为第 191 份输入的片上矩阵微基准，未算选列成本。C 的主核时间来自 48 层九轮图重放中位数之和。",19,MUTED,limit=1622)
    f.text(48,1177,"C 的额外成本在另两份真实页快照上独立测量，输入分数已就绪。两种排序使用相同的键数和排序逻辑，不能相加推算整模时延。",19,MUTED,limit=1622)
    f.save("break_even")


def drain():
    d=evidence("drain")
    f=Figure(1160)
    f.header("P800    /    06    /    Qwen3-30B-A3B-Instruct-2507",
             "最后一个 V 分块搬入 L1D 后，原暂存区可以交给输出写回",
             "K640 生产核  ·  8,192 新查询  ·  配对任务  ·  数值合同不变  ·  对照组只换暂存地址，实验组再调整输出时机")
    f.rect(34,185,1652,434,"white",16)
    f.tag(66,227,"A   8 份输出各自何时完成")
    f.text(1652,227,"第 191 份输入，224 个配对任务的中位数，单位为计数周期",20,MUTED,anchor="rm")
    x=lambda n:305+int(1315*n/30000)
    for z in range(0,30001,5000):
        f.line(x(z),275,x(z),508,LINE)
        f.text(x(z),535,f"{z:,}",19,MUTED,anchor="mm")
    for mode,y,label in (("ordinary",315,"全部算完再写"),("stream",447,"逐份写回")):
        c=d["probe"][mode]["layers"]["191"]["cycles"]
        f.text(65,y-27,label,24,INK,True)
        f.text(65,y+21,f'{c["first_to_exit"]["median"]:,.0f} 周期',22,MUTED)
        for key,dy,color in (("issued",-22,BLUE),("store_finish",23,TEAL)):
            arr=[x(p["median"])for p in c[key]]
            f.line(arr[0],y+dy,arr[-1],y+dy,color,4)
            for i,xx in enumerate(arr):
                f.point(xx,y+dy,color,15)
                f.text(xx,y+dy,str(i+1),17,"white",True,anchor="mm")
    f.legend(68,580,BLUE,"PV 角色发出完成通知")
    f.legend(436,580,TEAL,"写回角色完成转置和写出")
    f.text(1650,580,"每行数字为输出编号。左侧总时长按写回角色从首份就绪到收尾计。",18,MUTED,anchor="rm")
    for left in (34,874):
        f.rect(left,640,812,408,"white",16)
    f.tag(66,690,"B   写回工作量基本不变，等待缩短")
    for i,(mode,label) in enumerate((("ordinary","原调度"),("alias","只换地址"),("stream","逐份写回"))):
        y=768+69*i
        q=d["probe"][mode]["layers"]["191"]["cycles"]
        f.text(65,y,label,21,INK,True)
        last=196
        for key,color in (("store_cycles",TEAL),("wait_and_join",GOLD)):
            n=q[key]["mean"]
            w=n/30000*580
            f.rect(last,y-20,w,40,color,3)
            f.text(last+w/2 if w>90 else last+w+38,y,f"{n:,.0f}",19,
                   "white" if w>90 else INK,True,anchor="mm")
            last+=w
    f.legend(69,971,TEAL,"转置和写出")
    f.legend(285,971,GOLD,"等待及收尾")
    f.text(69,1016,"写回角色内互斥区间的均值，单位为计数周期。",20,MUTED)
    f.tag(906,690,"C   每次长段调用都更快")
    rec=d["base"]["records"]
    x=lambda j:1005+j*6.5
    y=lambda delta:951-delta*1.12
    for delta in (0,50,100,150):
        f.line(990,y(delta),1647,y(delta),LINE)
        f.text(978,y(delta),f"{delta}",18,MUTED,anchor="rm")
    for i,r in enumerate(rec):
        for key,color in (("stream",TEAL),("alias",GRAY)):
            m=r["ms"]
            f.point(x(i),y((m["ordinary"]-m[key])*1000),color,3)
    f.line(x(47.5),748,x(47.5),955,LINE,2)
    f.text(905,734,"相对原调度每层净省（µs）",19,MUTED)
    for j,label in ((24,"24K 段   48 层"),(72,"32K 段   48 层")):
        f.text(x(j),892,label,20,INK,True,anchor="mm")
    f.legend(906,1002,GRAY,"只换地址")
    f.legend(1088,1002,TEAL,"逐份写回")
    gain=d["base"]["summary"]["all"]["stream"]["saved_ms"]
    f.text(1652,1002,f"合计省 {gain:.2f} ms",24,TEAL,True,anchor="rm")
    f.text(48,1093,"A 和 B 为独立插桩。PV 角色以第一次发送为零点，写回角色以第一次收到通知为零点，两条轨迹不能用于推算跨角色通信耗时。",19,MUTED,limit=1622)
    f.text(48,1131,"C 关闭 XProfiler，逐层取九轮图重放中位数。计时只包括 K640。分子、分母、峰值、风险位和修复前输出在计时前后均逐位一致。",19,MUTED,limit=1622)
    f.save("drain")


def saturation():
    data=evidence("saturation")
    levels=data["all"]["levels"]
    f=Figure(1152)
    f.header("P800    /    07    /    K640    ·    三条真实请求的后两个分块",
             "把一部分 INT8 码值让给小概率，误差能降多少？",
             "固定同一输入、混合区间和修复规则   ·   乘数为 g / 面板峰值   ·   所有码都截在 0 到 127   ·   两种路径均输出 BF16")
    f.rect(42,195,790,768,"white",18)
    f.rect(856,195,822,768,"white",18)
    f.tag(76,243,"A   单层误差，低于斜线表示改善")
    f.text(78,290,"纵轴为 g = 192 的相对 L2（%）",21,MUTED)
    f.text(785,918,"横轴为 g = 127 的相对 L2（%）",21,MUTED,anchor="rm")
    x0,y0,scale=177,858,536/.007
    for i in range(8):
        x=x0+scale*i/1000
        y=y0-scale*i/1000
        f.line(x0,y,x0+536,y)
        f.line(x,y0,x,y0-536)
        f.text(x,y0+25,f"{i/10:.1f}",19,MUTED,anchor="mm")
        f.text(x0-15,y,f"{i/10:.1f}",19,MUTED,anchor="rm")
    f.line(x0,y0,x0+536,y0-536,GRAY,2)
    from math import sqrt
    for d,rows in data["records"].items():
        for r in rows:
            x,y=[sqrt(r["arms"][a]["error"]/r["power"])*scale for a in ("127","192")]
            if x==y:
                continue
            f.point(x0+x,y0-y,TEAL if y<x else ORANGE,5)
    entry=levels["192"]
    for j,(label,z,c) in enumerate((("减少",entry["better"],TEAL),("增加",entry["worse"],ORANGE),
                    ("不变",data["all"]["layers"]-entry["better"]-entry["worse"],GRAY))):
        f.point(x0+33,373+40*j,c,6)
        f.text(x0+53,373+40*j,f"{label}   {z}",22,c,True)
    f.tag(891,243,"B   合并误差与最差层的选择不同")
    f.text(893,290,"同一浮点 PV 参照，各倍率独立计算",21,MUTED)
    for x,label in zip((920,1110,1253,1405,1571),("g","转换前","设备输出","最坏层","主核总 ms")):
        f.text(x,357,label,21,MUTED,True,"mm")
    f.line(894,386,1641,386)
    for i,(key,entry) in enumerate(levels.items()):
        y=431+i*82
        row=(key,'%.3f%%'%(entry["cpu_f32"]*100),'%.3f%%'%(entry["l2"]*100),
             '%.3f%%'%(entry["peak"]*100),'%.2f'%data["all"]["k640_ms"][key])
        if i==2:
            f.rect(884,y-34,764,68,"#e2f5ef",9)
        for j,(x,val) in enumerate(zip((920,1110,1253,1405,1571),row)):
            c=TEAL if (i==2 and j<3) or (i==1 and j==3) else ORANGE if j==3 and i==3 else INK
            f.text(x,y,val,24,c,c!=INK,"mm",140)
    f.line(895,730,1640,730)
    v=levels["192"]
    frac=100*(v["rounding_energy"]+v["interaction"])/v["cpu_bf16"]**2
    f.text(895,779,"在 BF16 写回前后做成对比较",25,INK,True)
    f.text(895,823,f"倍率 192 时，两路舍入差及其交叉项约占输出差平方和的 {frac:.1f}%。",21,MUTED,limit=745)
    f.text(895,862,"这部分误差随 P 和 V 的量化偏差共同变化，不能将两种相对 L2 相加。",20,MUTED,limit=747)
    f.text(895,914,"转换前用 CPU 同构复算，设备输出由 P800 回放取得。",20,MUTED)
    f.text(48,1014,"每点对应一层的完整 8K 查询。每条请求各 48 层 × 2 块，含关闭整数区间的层。相对误差以同输入、同 QK 与浮点 PV 输出为基准。",20,MUTED,limit=1620)
    f.text(48,1057,"主核列累加 288 组各自九次图重放的中位数，不含外部归并和重算。数值检查包含归并、重算与最终写回。",20,MUTED,limit=1620)
    f.text(48,1100,"该对照研究数值机制。算法精度预算需在完整的 384 题上逐层检验，不能由这三条请求直接决定部署倍率。",20,MUTED,limit=1620)
    f.save("saturation")


def overview(arm="early-flags"):
    stage=evidence("stage")
    times=evidence("stage_fixed")
    if arm not in stage["arms"]:
        arm="safe"
    rows=(("bf16","官方 BF16"),("w8a8","原生 W8A8"),("frozen","冻结自研 †"),(arm,"混合 PV · 提前回传" if arm=="early-flags" else "混合 PV · "+arm))
    f=Figure(1224)
    ratio=stage["paired"][arm+"_vs_bf16"]["wall_s"]
    f.header("P800    /    08    /    单卡  ·  Qwen3-30B-A3B-Instruct-2507",
             "整请求相对 BF16 的实测加速，固定轨迹 %.3f×，自然生成 %.3f×"%(
                times["summary"][arm]["vs_bf16"]["wall_s"],ratio["mean_ratio"]),
             "输入 32,768   /   输出 128   /   8,192 分块   /   并发 1   /   vLLM FULL_DECODE_ONLY   /   每次请求 127 次 Decode 图重放")
    f.legend(48,210,TEAL,"Prefill")
    f.legend(200,210,BLUE,"Decode")
    f.text(393,210,"块内占比按阶段时间除以整请求时间。总计含框架开销。",21,MUTED)
    f.text(1661,210,"同一物理设备，关闭 XProfiler",20,MUTED,anchor="rm")
    for j in range(2):
        y0=253+j*413
        f.rect(40,y0,1640,387,"white",19)
        f.tag(74,y0+48,("A   固定轨迹，九轮中位数","B   384 条自然生成，算术平均")[j])
        axis=8 if not j else 14
        for x,t in ((1156,"Prefill / s"),(1293,"Decode / s"),(1416,"总计 / s"),
                    (1526,"加速比"),(1622,"答对" if j else "轨迹")):
            f.text(x,y0+48,t,19,MUTED,True,"mm")
        for ix,(tag,lab) in enumerate(rows):
            m=stage["arms"][tag] if j else times["summary"][tag]
            duration=m["means"] if j else [m["seconds"][k] for k in stage["columns"]]
            speed=stage["arms"]["bf16"]["means"][2]/duration[2] if j else m["vs_bf16"]["wall_s"]
            y=y0+111+ix*62
            color=TEAL if tag==arm else ORANGE if tag=="frozen" else INK
            f.text(76,y,lab,23,color,True,limit=220)
            x=306
            for v,c in zip(duration[:2],(TEAL,BLUE)):
                w=v*765/axis
                assert w>=70
                f.rect(x,y-19,w,38,c)
                f.text(x+w/2,y,f"{100*v/duration[2]:.0f}%",18,"white",True,"mm")
                x+=w
            for z,a in zip((1156,1293,1416),duration):
                f.text(z,y,f"{a:.3f}",22,INK if z<1416 else color,z==1416,"mm")
            f.text(1526,y,f"{speed:.3f}×",21,color,True,"mm")
            f.text(1622,y,str(m["exact"]) if j else "固定",20,color,False,"mm")
        f.line(306,y0+332,1071,y0+332)
        for step in range(0,axis+1,2):
            x=306+step*765/axis
            f.line(x,y0+332,x,y0+338)
            f.text(x,y0+355,"%d s"%step,16,MUTED,anchor="mm")
        if j:
            lo,hi=ratio["ci95"]
            f.text(1641,y0+352,"自然生成加速比 95%% 区间   %.3f–%.3f×"%(lo,hi),19,MUTED,anchor="rm")
    f.text(47,1116,"† 冻结路径加载专家权重时出现尺度共用问题。自然生成分两次完成，0 / 384。该行仅用于诊断。",20,ORANGE,limit=1620)
    f.text(47,1164,"自然生成保留首次编译的长尾。两图横轴量程不同。整模收益同时包括尺度修正、向量计算、写回和保护改进，整数 PV 的净收益另作配对测量。",20,MUTED,limit=1620)
    f.save("overview")


def head_groups():
    import numpy as np
    d=evidence("head_risk_targeted")
    q=d["records"]
    t=d["summary"]
    fail=np.array([q["inputs"][task]["alg"] for task in ("hotpot","squad","lookup")])>=.01
    base=np.array(q["counts"])>0
    hits=fail.sum(0)
    f=Figure(1200)
    f.header("P800    /    09    /    共享尺度与风险的粒度",
       "若把误差门槛从整层改成单头，哪些整数计算要退回浮点？",
       "指令与数值合同均固定   /   targeted 的三条 32K 实机输入   /   P127   /   对照同层同输入的浮点 PV   /   仅离线分析")
    f.rect(38,186,810,880,"white",19)
    f.rect(867,186,815,880,"white",19)
    f.tag(73,236,"A   同一层、同一查询头在几条输入上超限")
    f.tag(903,236,"B   必须关闭的整数计算量占原计划的比例")
    f.text(73,280,"每格一层中的一个查询头。超限指相对 L2 ≥ 1%。",21,MUTED)
    f.text(903,280,"整组只能保留或关闭原区间。已知所有超限位置。",21,MUTED)
    inactive="#eef2f5"
    dots=["#bad9db","#e4ad44","#e07841","#992c42"]
    for i,(c,msg) in enumerate(zip([inactive]+dots,["未启用","未超限","1 条","2 条","3 条"])):
        f.legend((71,230,389,522,655)[i],328,c,msg)
    for m in range(2):
        y=398+329*m
        f.text(73,y-30,("24K 历史段","32K 历史段")[m],21,INK,True)
        f.text(806,y-30,"Transformer 层号  →",19,MUTED,anchor="rm")
        x0=137
        for i in range(48):
            for h in range(32):
                pos=48*m+i
                f.rect(x0+14*i,y+h*8,13,7,dots[hits[pos,h]] if base[pos,h] else inactive)
            if i%8==0 or i==47:
                f.text(x0+i*14+6,y+273,str(i),17,MUTED,anchor="mm")
        for h in (0,8,16,24,31):
            f.text(119,y+8*h+4,"Q"+str(h),16,MUTED,anchor="rm")
    f.legend(903,328,TEAL,"当前头序，连续成组")
    f.legend(1272,328,BLUE,"允许组内任意调序")
    x0=1081
    for i in range(5):
        x=x0+131*i
        f.line(x,400,x,846)
        f.text(x,374,f"{20*i}%",18,MUTED,anchor="mm")
    for i,k in enumerate(("1","2","4","8","32")):
        y=425+i*92
        data=t["oracle"][k]
        f.text(902,y+9,{"1":"1 个查询头","2":"2 头","4":"4 头","8":"8 头 · 共享 V","32":"全层 32 头"}[k],21,INK,True)
        for offset,label,c in ((-14,"adjacent",TEAL),(14,"ideal",BLUE)):
            v=data[label+"_fraction"]
            w=v*655
            f.rect(x0,y+offset,w,20,c,3)
            f.text(x0+w+9,y+offset+10,f"{v:.1%}",19,c,True)
    f.rect(900,878,744,153,"#f0f6f6",13)
    f.text(924,914,"用一条固定轨迹提前选保护组",23,INK,True)
    pred=t["predict"]["0.01"]["8"]
    f.text(924,958,"按 8 头共享 V 保护，需关掉 %.1f%% 的计划整数计算，"%(100*pred["dropped"]/t["head_panels"]),21,INK)
    f.text(924,996,"仍会漏掉 %d / %d 个在三题中超限的层头位置。"%(pred["missed"],t["unique_groups_over"]),21,INK)
    f.text(48,1111,"A 中共 %d 个层头位置至少一次超限，只有 %d 个位置三次都超限。每个整层输出的 PV 偏差都低于 1%%。"%(t["unique_groups_over"],t["all_three"]),22,INK,True)
    f.text(48,1157,"B 按查询头 × 640 键面板数加权，调序限于同一个 KV 头内。真实调序可能改变尺度和误差。比例只描述固定输入下的保护成本，不等于时延损失。",20,MUTED,limit=1632)
    f.save("head_groups")


def clipping_link():
    import math
    audit=evidence("p192_shadow")
    labs=evidence("p192_dev")["ledger"]["observations"]
    a,b=[audit["witnesses"][key] for key in ("bound","sat192")]
    assert a["identical_output_digests"]==b["identical_output_digests"]==384
    colors=(ORANGE, "#99b5ca",TEAL)
    rows=[]
    for x,y,r in zip(a["per_request"],b["per_request"],labs):
        delta=100*(math.sqrt(y["sse"]/y["power"])-math.sqrt(x["sse"]/x["power"]))
        marks=r["measurements"]
        rows.append((delta,y["max_l2"]*100,marks["sat192"]["correct"]-marks["bound"]["correct"]))
    assert min(r[0] for r in rows)>-.03 and max(r[0] for r in rows)<.01
    assert .4<min(r[1] for r in rows) and max(r[1] for r in rows)<1.2
    smaller=sum(i<0 for i,j,k in rows)
    f=Figure(1042)
    f.header("P800    /    10    /    量化误差与任务表现",
             f"{smaller} / 384 题的合并偏差下降，但检索仍净少答对 8 题",
             "同一张开发卡   /   同一保护与整数区间   /   将 P 的峰值目标从 127 提到 192，仍饱和到有符号 INT8   /   每题 96 个长段输出")
    f.rect(38,185,941,706,"white",19)
    f.rect(998,185,684,706,"white",19)
    f.tag(72,232,"A   每个点代表一个请求")
    f.legend(72,289,colors[1],"得分不变")
    f.legend(262,289,colors[2],"新增命中")
    f.legend(447,289,colors[0],"新增失分")
    f.text(74,350,"P192 的最坏层偏差（%）",20,MUTED)
    def sx(v):
        return 150+(v+.03)*19400
    def sy(v):
        return 773-(v-.4)*486
    for i in range(5):
        val=i*.2+.4
        y=sy(val)
        f.line(150,y,926,y,ORANGE if i==3 else LINE,2 if i==3 else 1)
        f.text(129,y,"%.1f"%val,19,ORANGE if i==3 else MUTED,i==3,"rm")
        u=(i-3)*.01
        x=sx(u)
        f.line(x,384,x,773,INK if i==3 else LINE,2 if i==3 else 1)
        f.text(x,801,f"{u:.2f}" if u else "0",19,MUTED,False,"mm")
    f.text(165,sy(1)-23,"1% 门槛",19,ORANGE,True)
    for delta,peak,hit in sorted(rows,key=lambda r:abs(r[2])):
        if hit:
            f.point(sx(delta),sy(peak),"white",10)
        f.point(sx(delta),sy(peak),colors[1+hit],8 if hit else 4)
    f.text(535,851,"每题合并偏差变化（P192 − P127，百分点）",21,MUTED,False,"mm")
    f.tag(1032,232,"B   严格命中数与单层超限次数")
    for x,lab in ((1285,"P127"),(1417,"P192"),(1570,"增 / 失")):
        f.text(x,305,lab,21,MUTED,True,"mm")
    f.line(1032,339,1645,339)
    for m,(task,name) in enumerate((("hotpot","Hotpot"),("squad","SQuAD"),("lookup","检索"),("all","总计"))):
        h=381+66*m
        pts=[y for y in labs if task=="all" or y["meta"]["domain"]==task]
        f.text(1030,h,name,23,INK,True)
        for x,key in zip((1285,1417),("bound","sat192")):
            n=sum(z["measurements"][key]["correct"] for z in pts)
            f.text(x,h,str(n),25,INK,m==3,"mm")
        col=audit["summary"][task]["cases"]
        win,loss=[sum(d[flag] for d in col.values()) for flag in ("won","lost")]
        f.text(1570,h,f"+{win} / −{loss}",22,ORANGE if loss>win else INK,True,"mm")
        f.line(1032,h+34,1645,h+34)
    f.text(1030,657,"PV 算法误差",21,MUTED,True)
    for i,(metric,label) in enumerate((("pooled_l2","能量合并"),("max_l2","最坏整层"),("over_budget","≥ 1% 次数"))):
        h=710+i*59
        f.text(1030,h,label,22,INK,True)
        for j,z in enumerate((a,b)):
            v=z["all"][metric]
            f.text(1285+j*132,h,str(v) if i==2 else f"{v:.3%}",22,ORANGE if j and i else INK,True,"mm")
    f.text(48,935,"每条路径都在自己的实际中间输入上额外计算浮点 PV。比较两条路径的误差大小，后续层的输入可能因前面层的量化而不同。",22,INK,True,limit=1620)
    f.text(48,988,"7 个超限请求都出现在 32K 段第 45 层。检索的 96 题均未超限。相关性不能确定是哪层改变了生成答案。",21,MUTED)
    f.save("clipping_link")


def windows():
    from math import sqrt
    data=evidence("window_pressure")
    model=evidence("window_model")["summary"]["all"]
    totals=data["summary"]["all"]
    assert abs(totals["127"]["saved_ms"]-model["observed_ms"])<1.e-8
    f=Figure(1134)
    f.header("P800    /    11    /    历史面板的精度与时间",
        "同样计算 1,100 个整数面板，超限次数从 0 到 20",
        "K640 同一二进制   /   同一条 32K 请求，后两块各 48 层   /   柱长显示主核净省时间，误差按各路径重算和 BF16 写回后测量")
    f.rect(40,190,1640,410,"white",18)
    f.tag(75,237,"A   能覆盖多少整数计算，能省多少时间")
    for x,t in [(142,"分配方案"),(342,"面板数"),(638,"主核缩短量 / ms"),(921,"节省 / ms"),(1061,"计算占比"),(1212,"合并 L2"),(1372,"最大层 L2"),(1545,"超限数 / 96")]:
        f.text(x,292,t,19,MUTED,True,"mm")
    labels=[("127","标定窗口",TEAL),("balanced","四头均分",BLUE),("concentrated","集中分配",BLUE),("all","放宽精度的长窗口",ORANGE)]
    for i,(k,name,c) in enumerate(labels):
        v=totals[k]
        y=348+i*55
        f.text(75,y,name,22,INK,True)
        f.text(385,y,format(v["panels"],","),21,MUTED,False,"rm")
        f.rect(419,y-14,438,28,PALE,3)
        f.rect(419,y-14,v["saved_ms"]*438/120,28,c,3)
        f.text(921,y,f'{v["saved_ms"]:.2f}',23,c,True,"mm")
        for x,field in [(1061,"coverage"),(1212,"pooled_l2"),(1372,"max_l2")]:
            pct=100*v[field]
            txt=f"{pct:.2f}%" if field=="coverage" else f"{pct:.3f}%"
            f.text(x,y,txt,22,ORANGE if field=="max_l2" and pct>=1 else INK,False,"mm")
        f.text(1545,y,str(v["fail"]),23,ORANGE if v["fail"] else TEAL,True,"mm")
    f.text(78,564,"计算占比按两块全部因果可见的查询与键配对计。首面板、尾块和因果区域仍有浮点计算。",19,MUTED)
    f.rect(40,626,1640,346,"white",18)
    f.tag(75,671,"B   三种等量安排在各层的 PV 误差")
    x0=288
    dx=13.9
    for block,ctx in enumerate(("24K","32K")):
        ox=x0+block*(48*dx+23)
        f.text(ox+24*dx,715,"总 KV "+ctx,21,MUTED,True,"mm")
        for idx in (0,8,16,24,32,40,47):
            f.text(ox+(idx+.5)*dx,876,str(idx),17,MUTED,False,"mm")
        for n,(tag,name,color) in enumerate(labels[:3]):
            y=748+n*39
            if not block:
                f.text(76,y+15,name,21,INK,True)
            for jj,r in enumerate(data["records"][48*block:48*(block+1)]):
                q=sqrt(r["sse"][tag]/r["power"])
                tone=ORANGE if q>=.01 else GOLD if q>=.005 else TEAL if q else PALE
                f.rect(ox+jj*dx,y,dx-2,31,tone,1)
    f.text(76,876,"层号",17,MUTED)
    for x,c,t in [(290,PALE,"误差为 0"),(576,TEAL,"0–0.5%（不含两端）"),(992,GOLD,"0.5% 至低于 1%"),(1365,ORANGE,"达到或超过 1%")]:
        f.legend(x,930,c,t)
    f.text(55,1021,"计时边界为两次长核发射，不含上游准备、回退、归一化和调度。各层九次图重放取中位数，再将 96 层次相加。",21,INK,True,limit=1600)
    f.text(55,1070,"以同输入的全浮点 PV 作数值参照。长窗口仅用于估算当前方案的提速空间，不能用于整模验收。",20,MUTED)
    f.save("windows")


def readback():
    exp=evidence("guard_toggle")
    stats=exp["summary"]
    records=exp["records"]
    assert stats["n"]==len(records)==96 and stats["runs"]==768
    keys=("prefill_s","decode_s","wall_s")
    data=[[sum((1-2*trial["early"])*trial["seconds"][j]*250.
           for trial in row["arms"]) for row in records] for j in range(3)]
    metrics=[stats["saved_ms"][k] for k in keys]
    assert all(abs(m["mean"]-sum(x)/len(x))<1.e-6 for x,m in zip(data,metrics))
    assert all(stats["equal"][k]==384 for k in ("first","tokens","repairs","correct"))
    f=Figure(1152)
    f.header("P800    /    12    /    保护标志与主机调度",
       "提前回传每层 2 KiB 风险标志，整请求平均省 %.2f ms"%metrics[2]["mean"],
       "32K 输入  ·  128 输出  ·  8K 分块    /    同一引擎   同一长核   同一批题    /    每题每种调度各四次    /    时间轴为各端点相对值的中位数，截去此前等待")
    f.rect(40,190,1640,366,"white",19)
    from statistics import median
    track=evidence("guard_intervals")
    f.text(1638,238,"A 用 XProfiler，两版各 192 次  /  B、C 关闭 XProfiler",21,MUTED,anchor="rm")
    f.text(74,238,"A    每层归一化开始后，主机何时决策",29,INK,True)
    loc=lambda us:360+us*2.35
    for v in range(0,401,100):
        xx=loc(v)
        f.line(xx,298,xx,535,LINE)
        f.text(xx,282,f"{v} µs",17,MUTED,anchor="mm")
    for j,arm in enumerate(("drain","early-flags")):
        y=331+j*125
        items=track["arms"][arm]["rows"]
        r=track["summary"][arm]["all"]
        cutoff=median(z["RANGE_FLAGS_READ"][1] for z in items)
        start,stop=[median(z["REPAIR_PLAN"][k] for z in items) for k in (0,1)]
        f.text(76,y+24,("常规","提前")[j],24,INK,True)
        f.text(190,y,"P800",20,MUTED)
        f.text(190,y+48,"CPU",20,MUTED)
        f.rect(loc(0),y-20,loc(r["median_us"])-loc(0),40,TEAL,5)
        f.text(loc(r["median_us"]/2),y,"输出归一化    %.1f µs"%r["median_us"],20,"white",True,"mm")
        f.rect(258,y+28,loc(cutoff)-258,40,BLUE,5)
        f.text((loc(cutoff)+258)/2,y+48,"等标志",18,"white",True,"mm")
        f.rect(loc(start),y+28,loc(stop)-loc(start),40,ORANGE,5)
        f.text(loc((start+stop)/2),y+48,"重算决策",18,"white",True,"mm")
        f.line(loc(r["median_us"]),y+21,loc(r["median_us"]),y+74,TEAL,2)
        f.text(1358,y,"%d / 192 次决策"%(r["plan_fully_during_norm"]),23,INK,True)
        f.text(1358,y+42,"完全位于归一化内",20,MUTED)
    f.rect(40,582,984,448,"white",19)
    f.tag(74,630,"B    每道题的平均净省时间")
    f.text(988,631,"单位 ms，正值表示更快",19,MUTED,anchor="rm")
    l,r,t,b=113,983,708,950
    xpos=lambda d:l+(d+20)*(r-l)/220
    ypos=lambda q:b-q*(b-t)
    for val in [0,.25,.5,.75,1]:
        y=ypos(val)
        f.text(l-13,y,f"{int(val*100)}%",17,MUTED,anchor="rm")
        f.line(l,y,r,y,LINE)
    for v in [-20,0,40,80,120,160,200]:
        x=xpos(v)
        f.line(x,t,x,b,MUTED if v==0 else LINE,2 if v==0 else 1)
        f.text(x,b+24,str(v),17,MUTED,anchor="mm")
    colors=(TEAL,BLUE,ORANGE)
    labels=("Prefill","Decode","整请求")
    for j,(values,c,lab) in enumerate(zip(data,colors,labels)):
        f.legend(110+j*205,675,c,lab)
        x0,y0=l,b
        for i,value in enumerate(sorted(values)):
            assert -20<=value<=200
            x,y=xpos(value),ypos((i+1)/96)
            f.line(x0,y0,x,y0,c,3)
            f.line(x,y0,x,y,c,3)
            x0,y0=x,y
        f.line(x0,y0,r,y0,c,3)
    f.text(114,1006,"纵轴为累计题目比例。每条曲线含 96 个同题配对均值。",18,MUTED)
    f.rect(1044,582,636,448,"white",19)
    f.tag(1074,630,"C    全部题目的平均净省")
    for x,lab in [(1075,"阶段"),(1250,"均值"),(1390,"95% 区间"),(1555,"变快题数")]:
        f.text(x,686,lab,19,MUTED,True)
    for j,(v,c,lab,m) in enumerate(zip(data,colors,labels,metrics)):
        y=739+62*j
        f.line(1075,y-30,1644,y-30)
        f.text(1075,y,lab,22,c,True)
        f.text(1250,y,"%.2f"%m["mean"],22,c,True)
        f.text(1390,y,"%.2f ~ %.2f"%tuple(m["ci95"]),18,INK)
        f.text(1560,y,"%d / 96"%sum(k>0 for k in v),20,INK)
    f.line(1075,895,1644,895)
    f.text(1075,936,"首 token、128 步输出与修复计数",21,INK)
    f.text(1075,986,"间隔四次访问的 %d 对均相同"%stats["equal"]["tokens"],24,TEAL,True)
    f.text(48,1070,"任务及分片内按题配对重采样 20,000 次。Decode 区间含零。整请求的净收益主要来自 Prefill。",21,MUTED,limit=1620)
    f.text(48,1113,"本实验只改动风险标志回传的调度，整数 PV 的区间与精度保持一致。独立启动的九对复跑另列。",21,MUTED,limit=1620)
    f.save("readback")


def omission():
    data=evidence("omission")
    rows=[r for sample in data["domains"].values() for r in sample["records"] if r["pairs"]]
    summary=data["summary"]["all"]
    counts=summary["methods"]
    small=summary["small_mass"]["0.01"]
    assert len(rows)==summary["active"]==207
    assert small["layers"]==191 and small["failures"]==62
    f=Figure(1152)
    f.header("P800    /    13    /    整数面板的反事实检验",
             "所选区域平均占注意力权重的 %.3f%%，直接删除有 %d 份整层输出超限"%(
                  100*summary["removed_mass"],counts["omit"]["failures"]),
             "三条任务输入   /   24K 和 32K 各 48 层   /   288 份完整输出   /   同一批 QK 分数和保护计划   /   PyTorch 离线复算，无时延结论")
    for j,(label,c) in enumerate((("A    删除所选面板，再归一化",ORANGE),("B    保留这些面板，采用 P127",TEAL))):
        x=40+828*j
        f.rect(x,189,812,538,"white",19)
        f.tag(x+32,231,label)
        f.text(x+34,276,"每个点是一份用到整数区间的层输出，纵轴是相对浮点 PV 的 L2。",18,MUTED,limit=735)
        lo=x+95
        l,r,t,b=lo,x+770,316,635
        for v in range(6):
            y=b-(b-t)*v/5
            f.line(l,y,r,y,ORANGE if v==1 else LINE,2 if v==1 else 1)
            f.text(l-10,y,"%d%%"%v,17,MUTED,anchor="rm")
        for v in (0,.5,1,1.5,2):
            xx=l+(r-l)*v/2
            f.line(xx,t,xx,b,MUTED if v==1 else LINE)
            f.text(xx,b+21,"%g%%"%v,17,MUTED,anchor="mm")
        f.text((l+r)/2,b+58,"所选区间的权重占比，按行取均值",20,MUTED,anchor="mm")
        for row in rows:
            xr=100*row["lost"]/(32*8192)
            yr=100*(row["gram"][1-j][1-j]/row["reference"])**.5
            assert 0<=xr<=2 and 0<=yr<=5
            f.point(round(l+(r-l)*xr/2),round(b-(b-t)*yr/5),c,4)
        f.text(r-10,t+20,("62 份权重 ≤1% 且误差 ≥1%","最坏层 %.3f%%"%(counts["integer"]["maximum"]*100))[j],
             21,c,True,"rm",limit=410)
    f.rect(40,748,1640,283,"white",19)
    f.tag(72,788,"C    同一份输入，改变待压缩区间的计算方式")
    labels=("P127 同码归一化","删掉区间","按面板均值估计","只恢复原分母","恢复分母并补偿均值")
    for j,(method,label) in enumerate(zip(data["basis"],labels)):
        v=counts[method]
        c=TEAL if j==0 else ORANGE if j in (1,2) else BLUE
        x=205+j*323
        if j:
            f.line(x-160,831,x-160,1004)
        f.text(x,851,label,21,INK,True,"mm")
        f.text(x,904,"%d / 288 超限"%v["failures"],27,c,True,"mm")
        f.text(x,950,"合并  %.3f%%"%(100*v["pooled"]),20,MUTED,anchor="mm")
        f.text(x,983,"最坏  %.3f%%"%(100*v["maximum"]),20,MUTED,anchor="mm")
    f.text(49,1070,"207 份包含整数区间。其余 81 份在五种方法下完全相同。两幅图坐标范围相同，1% 水平线为整层误差目标。",21,MUTED,limit=1620)
    f.text(49,1113,"横轴取该区间的浮点权重之和除以整行权重之和，再按所有查询行求均值。均值与分母方案假定可以免费获得相应统计量。",21,MUTED,limit=1620)
    f.save("omission")


def cycles():
    import math
    report=evidence("cycles")["domains"]
    data=[report[k]["summary"] for k in ("base","repeat","tables")]
    labels=("热身输入","重复文本","交替表格")
    colors=(BLUE,GOLD,TEAL)
    f=Figure(1136)
    f.header("P800    /    14    /    查询行与键面板的联合尺度",
             "即使允许免费调整行倍率，也不能保住所有正权重段",
             "每组 64 行 × 24 个历史面板，每面板 640 个键。只问该行在一个面板中能否至少保留一个非零码，禁止正码超过 127。")
    f.rect(32,188,824,778,"white",16)
    f.rect(876,188,812,778,"white",16)
    f.tag(62,233,"A    必然丢失至少一段的行组占比")
    f.text(62,279,"只要求保住占整行概率达到阈值的正段，阈值越高约束越少。",20,MUTED,limit=760)
    f.tag(902,233,"B    用解出的倍率做 PV，输出误差还剩多少")
    f.text(902,279,"96 个长段层次的合并相对 L2，给倍率恢复和先验信息零成本。",20,MUTED,limit=760)
    for i,label in enumerate(labels):
        f.legend(84+247*i,336,colors[i],label)
    for j in (0,5,10,15,20,25):
        y=836-j*17.
        f.line(142,y,797,y)
        f.text(126,y,f"{j}%",18,MUTED,anchor="rm")
    for k,lab in enumerate(("全部","0.00001%","0.001%","0.01%","0.1%","1%")):
        f.text(158+k*124,873,lab,17,MUTED,anchor="mm")
    for i,d in enumerate(data):
        prev=None
        for k,g in enumerate(d["conditions"]):
            x=158+124*k
            pct=100*g["impossible"]/d["banks"]
            y=836-pct*17.
            if prev:
                f.line(*prev,x,y,colors[i],4)
            f.point(x,y,colors[i],6)
            if k in (0,3) and (i!=1 or k==0):
                tx=x+9 if k==0 else x+(42 if i==2 else -6)
                f.text(tx,y-24,f"{pct:.2f}%",20,colors[i],True,"mm")
            prev=x,y
    f.text(445,928,"行段概率阈值",20,MUTED,anchor="mm")
    f.legend(909,337,GRAY,"逐面板")
    f.legend(1092,337,BLUE,"要求全部正段")
    f.legend(1350,337,TEAL,"要求概率 ≥ 0.01%")
    x=1096
    for k in (0,2,4,6,8):
        x0=x+55*k
        f.line(x0,395,x0,863)
        f.text(x0,900,f"{k}%",18,MUTED,anchor="mm")
    f.line(x+55,395,x+55,870,ORANGE,2)
    f.text(x+55,928,"1% 参考线",18,ORANGE,anchor="mm")
    for j,d in enumerate(data):
        y=408+j*160
        f.text(908,y+56,labels[j],23,INK,True)
        f.text(908,y+93,f'{d["banks"]:,} 组',18,MUTED)
        for i,(k,c) in enumerate(zip(("normal","minimax","focus"),(GRAY,BLUE,TEAL))):
            pct=d["numerical"][k]["energy_l2"]*100.
            f.rect(x,y+42*i,55*pct,28,c,4)
            f.text(x+55*pct+9,y+42*i+14,f"{pct:.3f}%",19,c,True)
    f.text(50,1017,"不同目标需要分开看。A 核验给定行与面板共享规则时的可表示性。B 恢复原 V 码、舍入和同码分母，评估输出。",22,MUTED,limit=1610)
    f.text(50,1065,f"最小所需跨度由最大环均值给出，无截峰的 P127 可用跨度小于 {math.log2(254):.5f} 位。B 中的数值不构成 L2 的理论下界。",22,MUTED,limit=1610)
    f.save("cycles")


def timeline():
    x=evidence("timeline")["early-flags"]["report"]
    f=Figure(1260)
    f.header("P800    /    15    /    XProfiler  ·  early-flags",
             "长段主核决定 Prefill，Decode 的 QK、PV 与中间转换都占时间",
             "单板   /   32K 输入，8K 分块，128 输出   /   同一次固定请求，四段 Prefill 和 127 次 Decode   /   追踪开启，仅用于归因")
    f.rect(32,188,1656,357,"white",16)
    f.tag(64,231,"A    模型阶段内的设备活动")
    scheme=(("Attention",TEAL),("QKV / O 与 QK Norm、RoPE",BLUE),("MoE","#9c5b29"),("层归一化","#85669e"),
            ("末端 FC","#317f9a"),("其他","#adbac7"),("未覆盖","#e2e9ee"))
    for j,(k,c) in enumerate(scheme):
        f.legend((66,300,768,916,1146,1342,1490)[j],285,c,k)
    for i,k in enumerate(("P","D")):
        y=326+i*99
        s=x[k]
        v=s["parts_ms"]
        vlist=(s["attention_ms"],sum(v[t] for t in ("qkv","o_encode","o_proj","qk_rope")),
               sum(v[t] for t in ("gate","activation","down","route","combine")),v["norm"],
               v["last_fc"],v["other"],s["gap_ms"])
        assert abs(sum(vlist)-s["marked_ms"])<1.e-4
        f.text(64,y+17,("Prefill","Decode")[i],24,INK,True)
        f.text(64,y+53,"%0.2f ms"%s["marked_ms"],19,MUTED)
        pos=278
        for j,(val,(label,c)) in enumerate(zip(vlist,scheme)):
            r=val/s["marked_ms"]
            w=1360*r
            if w>0:
                f.rect(pos,y,w,68,c)
            if w>49:
                f.text(pos+w/2,y+34,"%0.1f%%"%(100*r),20 if w>71 else 16,"white" if j<5 else INK,True,"mm")
            pos+=w
    f.rect(32,576,871,551,"white",16)
    f.rect(925,576,763,551,"white",16)
    f.tag(62,622,"B    Prefill 每个分块的 Attention")
    f.tag(952,622,"C    Decode 的 Attention 拆分")
    f.text(62,670,"单块 48 层。柱内占比用该块 Attention 的设备活动作分母。",19,MUTED,limit=801)
    f.text(952,670,"127 次重放 × 48 层。合计 %.2f ms。"%x["D"]["attention_ms"],19,MUTED,limit=686)
    for pos,name,c in ((62,"定标、分页、准备",BLUE),(389,"融合主核",TEAL),(626,"保护、归一化",GOLD)):
        f.legend(pos,723,c,name)
    for i in range(4):
        d=x["P"+str(i+1)]
        parts=d["parts_ms"]
        y=771+i*82
        f.text(65,y+26,str(8*(1+i))+"K",22,INK,True)
        pos=142.
        for val,c in ((sum(parts[t] for t in ("pack","guard","page","prepare")),BLUE),
                      (parts["long"]+parts["short"],TEAL),
                      (parts["flags"]+parts["normalize"]+parts["repair"],GOLD)):
            w=val*605./x["P4"]["attention_ms"]
            f.rect(pos,y,w,52,c)
            if w>=60:
                f.text(pos+w/2,y+26,"%.1f%%"%(val*100./d["attention_ms"]),19,"white",True,"mm")
            pos+=w
        f.text(pos+15,y+26,"%.1f ms"%d["attention_ms"],20,INK,True)
    dm=x["D"]["parts_ms"]
    items=(("KV 写页","pack_decode_native"),("QK","qk_reuse_query_staged"),("分数转换与页内权重","bridge"),
           ("跨页权重","page_weights_shared"),("PV","pv_one_launch"),("归并与 O 编码","merge_encode_o"))
    for j,(name,k) in enumerate(items):
        y=732+63*j
        f.text(952,y+17,name,20,INK,limit=193)
        span=306*dm[k]/max(dm[s] for t,s in items)
        f.rect(1171,y,span,37,TEAL if j in (1,4) else BLUE,3)
        f.text(1561,y+18,"%.1f%%"%(100.*dm[k]/x["D"]["attention_ms"]),19,INK,True,"rm")
        f.text(1656,y+18,"%.2f"%dm[k],18,MUTED,anchor="rm")
    f.text(49,1173,"A 的分母是对应阶段的标记时长。未覆盖表示没有记录到设备活动，不能全部归因给 CPU。小块省略标签。C 最右列为毫秒。",20,MUTED,limit=1620)
    f.text(49,1216,"Prefill 的 O 输入编码独立列入投影。Decode 归并与 O 编码融合，计在 Attention 内。两种阶段均未把同时发生的主机等待再加进来。",20,MUTED,limit=1620)
    f.save("timeline")


def joint():
    data=evidence("joint_cross")
    assert data["arm_order"]==["late_fp","late_int","early_fp","early_int"]
    x=data["summary"]
    assert x["samples"]==384
    effects=x["effects"]
    basis=x["means_ms"]
    f=Figure(1080)
    f.header("P800    /    16    /    32K 自然生成   ·   同一引擎   ·   每题轮换四种设置",
             "提前回传与混合 PV 联合节省 %.2f ms，整数 PV 在新调度下节省 %.2f ms"%(
                 effects["both"]["wall_s"]["mean_ms"],effects["pv_after_early"]["wall_s"]["mean_ms"]),
             "384 题 × 4 次   /   使用同一份分批写回 K640   /   固定 INT8 QK 和保护规则   /   整请求统计含 Decode 和框架开销")
    f.rect(40,187,1640,237,"white",17)
    for i,label in enumerate(["归一化后读 · 浮点 PV","归一化后读 · 混合 PV","提前回传 · 浮点 PV","提前回传 · 混合 PV"]):
        a=82+i*406
        if i:
            f.line(a-26,216,a-26,397)
        f.text(a,232,label,24,MUTED,True)
        f.text(a,296,"%.2f ms"%basis[i][2],39,TEAL if i==3 else INK,True)
        f.text(a,352,"Prefill %.2f    Decode %.2f"%(basis[i][0],basis[i][1]),20,INK)
        f.text(a,390,"答对 %d / 384"%x["hits"][i],19,MUTED)
    f.rect(40,448,1640,475,"white",18)
    f.tag(79,494,"固定一个条件，改变另一个条件")
    f.text(1634,494,"线段为配对 95% 区间，单位 ms。正数表示更快。",20,MUTED,anchor="rm")
    def pos(v):
        return 560+11*v
    for t in range(-10,61,10):
        u=pos(t)
        f.text(u,550,str(t),18,MUTED,anchor="mm")
        f.line(u,576,u,886,MUTED if not t else LINE,2 if not t else 1)
    f.text(81,550,"整请求的平均节省",19,MUTED)
    f.text(1435,550,"节省与区间",19,MUTED,anchor="mm")
    f.text(1614,550,"更快题数",19,MUTED,anchor="mm")
    for i,(role,title,col) in enumerate([("pv","原回传 · 启用混合 PV",BLUE),
                 ("pv_after_early","提前回传 · 启用混合 PV",BLUE),
                 ("early","浮点 PV · 提前回传",TEAL),
                 ("early_after_pv","混合 PV · 提前回传",TEAL),
                 ("both","两项同时开启",INK),("interaction","联合节省减去两项单独节省之和",GRAY)]):
        y=598+i*53
        m=effects[role]["wall_s"]
        v=m["mean_ms"]
        lo,hi=m["mean_ci95_ms"]
        f.text(81,y,title,23,col,True)
        f.line(pos(lo),y,pos(hi),y,col,4)
        for b in (lo,hi):
            f.line(pos(b),y-8,pos(b),y+8,col,2)
        f.point(pos(v),y,col,8)
        f.text(1277,y,"%.2f"%v,23,col,True)
        f.text(1542,y,"[%.2f, %.2f]"%(lo,hi),21,MUTED,anchor="rm")
        f.text(1614,y,str(m["wins"]) if i<5 else "—",22,INK,True,"mm")
    f.text(49,966,"每题执行四次，按分片内的四题组重采样。最后一行的区间跨过零，没有充分证据说明两项改动相互增强或抵消。",20,MUTED)
    f.text(49,1016,"此处保留运行时切换与计数检查，用于比较净增量。正式速度来自各配置独立进程的固定轨迹和自然生成。",20,MUTED)
    f.save("joint")


def softmax():
    import math
    data=evidence("softmax")["summary"]["all"]
    stages=[("store","分数写回"),("scale16","乘尺度"),("ew16","指数与归一化"),
            ("pv","混合 PV"),("output","BF16 输出")]
    variants=[("pieces","只改变这一步",TEAL),("partial","累计至这一步",BLUE)]
    limit=max(data[k][s]["maximum"]*100 for s,_ in stages for k,_,_ in variants)
    top=max(1.5,math.ceil(limit*2.0+.06)/2)
    f=Figure(937)
    f.header("P800    /    17    /    相同 INT32 点积与 V    ·    三条实际请求的 288 份长段输出",
             "整数 PV 之前的误差有多大？",
             "基准为相同整数 QK 和存量尺度下的稳定 FP32 Softmax 与浮点 PV。固定该基准的输出范数，比较五次连续替换。")
    for j,(key,title,col) in enumerate(variants):
        x=39+832*j
        f.rect(x,190,809,578,"white",16)
        f.tag(x+25,230,title)
        f.text(x+786,232,"完整层相对 L2  /  %",20,MUTED,anchor="rm")
        f.legend(x+26,282,col,"合并误差")
        f.point(x+198,282,INK)
        f.text(x+214,282,"最大单层误差",21,MUTED)
        f.text(x+638,282,"合并 / 最大",20,MUTED,anchor="mm")
        f.text(x+760,282,"≥ 1%",20,MUTED,anchor="mm")
        left=x+178
        span=351
        xp=lambda v: left+v/top*span
        for t in range(int(2*top)+1):
            pos=xp(t/2)
            f.line(pos,320,pos,695,ORANGE if t==2 else LINE,2 if t==2 else 1)
            f.text(pos,719,"%.1f"%(t/2),18,ORANGE if t==2 else MUTED,anchor="mm")
        for i,(name,label) in enumerate(stages):
            row=data[key][name]
            y=355+i*76
            value=row["pooled"]*100
            peak=row["maximum"]*100
            n=row["failures"]
            f.text(x+23,y,label,21,INK,True,limit=153)
            f.line(xp(value),y,xp(peak),y,GRAY,2)
            f.rect(left,y-10,xp(value)-left,20,col,3)
            f.point(xp(peak),y,INK,6)
            f.text(x+631,y,"%.3f / %.3f"%(value,peak),21,INK,True,"mm",limit=174)
            f.text(x+760,y,str(n),23,ORANGE if n else MUTED,True,"mm")
    f.text(50,812,"左图比较相邻两步的输出差值，右图比较每一步与起点的差值。误差可能同向或抵消，不能把左图的百分比直接相加。",22,INK,True)
    f.text(50,865,"此图衡量算法近似，与设备对拍分开。橙线用于观察相对 FP32 参考的偏差，未改变同精度、同实现的 PyTorch 验收口径。",20,MUTED)
    f.save("softmax")


def serial():
    current=evidence("serial")["comparison"]["arms"]
    past=evidence("stage_fixed")["evidence"]
    configs=[("bf16","官方 BF16"),("w8a8","原生 W8A8"),("frozen","冻结自研 †"),
             ("drain","分批写回，混合 PV"),("early-flags","提前回传，混合 PV"),
             ("early-flags0","提前回传，浮点 PV")]
    f=Figure(968)
    f.header("P800    /    18    /    同卡 32K 固定轨迹   ·   12 个独立进程   ·   关闭 XProfiler",
             "切换运行顺序后，三个阶段的加速比是否保持？",
             "每轮只与该轮 BF16 比。图右数字按两次复跑的中位时延等权求均值后取比，首次测量仅供观察波动。")
    f.rect(40,190,1640,593,"white",17)
    for x,c,t in [(72,GRAY,"首次"),(204,TEAL,"正序"),(340,BLUE,"逆序")]:
        f.point(x,232,c,8)
        f.text(x+17,232,t,21,MUTED)
    f.text(1648,232,"橙线分别标出历史 Decode 1.825× 和整请求目标 1.5×",21,MUTED,anchor="rm")
    for idx,(k,name) in enumerate(configs):
        y=360+idx*66
        if k=="early-flags":
            f.rect(53,y-31,1614,62,"#eaf7f4",8)
        f.text(69,y,name,22,TEAL if k=="early-flags" else INK,True,limit=238)
    for j,(field,label,target) in enumerate([("prefill_s","Prefill",None),
                                              ("decode_s","Decode",1.825),("wall_s","整请求",1.5)]):
        x=330+448*j
        f.text(x+144,292,label,24,INK,True,"mm")
        f.text(x+376,292,"合并",20,MUTED,True,"mm")
        xof=lambda value:x+(value-.95)*293
        for v in (1,1.2,1.4,1.6,1.8,2):
            xx=xof(v)
            f.line(xx,324,xx,724,LINE)
            f.text(xx,750,"%.1f×"%v,17,MUTED,anchor="mm")
        if target:
            f.line(xof(target),323,xof(target),725,ORANGE,2)
        for i,(key,_) in enumerate(configs):
            y=360+66*i
            first=past["bf16"]["formal"]["medians"][field]/past[key]["formal"]["medians"][field]
            a,b=[current["bf16"][phase][field]/current[key][phase][field] for phase in ("forward","reverse")]
            assert all(.95<=v<=2.03 for v in (first,a,b))
            f.line(xof(a),y,xof(b),y+13,MUTED,1)
            for val,c,dy in ((first,GRAY,-13),(a,TEAL,0),(b,BLUE,13)):
                f.point(xof(val),y+dy,c,6)
            f.text(x+376,y,"%.3f×"%current[key]["vs_bf16"][field],21,
                   TEAL if key=="early-flags" else INK,True,"mm")
    f.text(48,829,"每个官方配置取九轮中位数。自研配置取九对专家路由试验中候选路由的中位数，Attention 方案之间重新启动。",21,INK,True)
    f.text(48,877,"† 冻结版使用强制 token，仅保留其历史计时。每个点对应一次独立启动，正逆序的跨度无法解释为置信区间。",20,MUTED)
    f.text(48,921,"同一张卡、相同请求与图配置，四个 Prefill 块和 127 次 Decode 图重放。附表保留两个顺序的绝对时延。",20,MUTED)
    f.save("serial")


if __name__=="__main__":
    mechanism()
    pressure()
    recovery()
    granularity()
    break_even()
    drain()
    saturation()
    overview()
    head_groups()
    clipping_link()
    windows()
    readback()
    omission()
    cycles()
    timeline()
    joint()
    softmax()
    serial()
