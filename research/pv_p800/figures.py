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


if __name__=="__main__":
    mechanism()
