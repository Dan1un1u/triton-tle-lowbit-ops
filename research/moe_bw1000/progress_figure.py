"""Single page for the M183, M235 and M243 milestones. Offline, no raw prompts."""
import argparse
import json
from pathlib import Path

from development_limits import ENDPOINT, HERE, METRICS, snapshot
from research_check import check


def render(folder,path,face,bold):
    from reportlab.pdfbase.pdfmetrics import registerFont,stringWidth
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor as color
    for name,font in (("Body",face),("Bold",bold)):
        registerFont(TTFont(name,str(font)))
    x=snapshot(folder)
    formal=check(folder,prefix="m183r")
    rep=formal["independent"]
    primary=formal["primary"]
    raw=json.loads((folder/"m183rx-aggregate.json").read_bytes())
    rows=raw["summary"]["arms"]
    assert raw["replays"]==127 and rep["same_outputs"]==primary["same_outputs"]==384
    assert raw["bf16"]["aiter_prefill"]==192
    W,H=680,928
    p=Canvas(str(path),pagesize=(W,H),invariant=True)
    p.setTitle("BW1000   |   MoE 的整模成绩与后续开发对照")
    p.setAuthor("FlagOS   /   BW1000 MoE")
    ink="#122C40"
    grey="#475F74"
    rule="#D6E2E6"
    light="#EAF5F2"
    accent="#006B5B"
    navy="#253F61"
    copper="#9E4C1C"

    def line(x,y,x2,stroke=rule,lw=.65):
        p.setLineWidth(lw)
        p.setStrokeColor(color(stroke))
        p.line(x,H-y,x2,H-y)

    def box(x,y,w,h,fill):
        assert x>=0 and y>=0 and x+w<=W and y+h<=H
        p.setFillColor(color(fill))
        p.rect(x,H-y-h,w,h,fill=1,stroke=0)

    def label(x,y,string,size=10,fill=ink,b=False,right=False,limit=610):
        font="Bold" if b else "Body"
        w=stringWidth(string,font,size)
        if right:x-=w
        assert 0<=x and w<=limit and x+w<=W-23 and size<=y<H,(string,w,x,y)
        p.setFillColor(color(fill))
        p.setFont(font,size)
        p.drawString(x,H-y,string)

    def title(y,i,s):
        label(34,y,"0"+str(i),11,accent,True)
        label(59,y,s,14,ink,True)

    def table(y,heads,offsets,records,highlight,dy):
        for i,(k,h) in enumerate(zip(offsets,heads)):
            label(k,y,h,9,grey,True,i>0)
        line(34,y+7,646)
        for n,fields in enumerate(records):
            at=y+dy*(n+1)
            if n==highlight:box(34,at-dy+8,612,dy,light)
            for i,(k,s) in enumerate(zip(offsets,fields,strict=True)):
                special=n==highlight
                label(k,at,s,10.5,accent if special else ink,special,i>0,
                      offsets[i]-offsets[i-1]-4 if i>1 else 165)
            if n!=highlight:line(34,at+7,646)

    box(34,23,27,3,accent)
    label(34,42,"FLAGOS   /   HYGON BW1000     +     MoE / MLP",9.5,accent,True)
    label(645,42,"Qwen3-30B-A3B-Instruct-2507    ·    W8A8",9.5,grey,False,True)
    label(34,78,"BW1000 的 MoE 优化让整模达到 %.3f×"%rep["ratio"],24,ink,True)
    label(34,100,"单卡  TP=1   /   并发 1   /   输入 32,768   /   输出 128   /   每块 8,192   /   禁前缀缓存   /   每请求重放 127 次 Decode 图",10,grey)
    line(34,115,646,ink,.9)
    title(142,1,"正式评测   M183 与交接版 S296 的自然生成输出逐题相同")
    label(34,161,"独立 384 题，时延为毫秒。官方 BF16 命中 AITER，S296 与 M183 在同一进程按题交替。",10,grey)
    data=[]
    for key,n in (("bf16","官方 BF16"),("native","原生 W8A8"),("s296","交接版 S296"),("p_top8+cross","研究版 M183")):
        t=rows[key]
        triplet=[t["times"][k]["mean"]*1000 for k in METRICS]
        gain=rows["bf16"]["times"]["wall_s"]["mean"]*1000/triplet[2]
        data.append([n,*["%.2f"%v for v in triplet],"%.3f×"%gain,"%d / 384"%t["tasks"]["all"]["hits"]])
    table(184,("整模配置","Prefill","Decode","整请求","相对 BF16","答对题数"),(41,227,316,423,532,637),data,3,21.5)
    label(34,296,"独立组整请求比 S296 省 %.2f ms，按连续 16 题重采样的 95%% 加速区间为 %.4f 至 %.4f×。"%(rep["saved_ms"],*rep["block_ci95"]),10,ink)
    label(34,313,"原题 384 题达到 %.3f×。两组共 768 个输出序列与 S296 完全一致。独立组问题未用于调参，部分段落复用。"%primary["ratio"],9.5,grey)
    line(34,329,646)
    title(355,2,"开发对照   三项改动中，Gate/Up 调度节省的时间最多")
    label(34,373,"各行都是 16 条自然生成、同一张 Decode 图上的单变量对照。横条为 Prefill 净省时延，横线为配对 95% 区间。",9.8,grey)
    label(34,398,"单独改动",9,grey,True)
    label(196,398,"每请求净省，ms",9,grey,True)
    label(524,398,"Prefill",9,grey,True,True)
    label(637,398,"整请求",9,grey,True,True)
    for i in (0,2,4,6,8):
        xx=195+i*32
        box(xx,407,.6,80,rule)
        label(xx+2,501,str(i),8,grey,False,True)
    for idx,((key,v),title_) in enumerate(zip(x["individual_contrasts"].items(),
                            ("Gate/Up 发射顺序","Down 五槽预取","整行定标与舍入"),strict=True)):
        y=422+27*idx
        pre=v["paired"]["prefill"]
        label(39,y,key.upper()+"   "+title_,10,ink,False,False,149)
        box(195,y-10,32*pre["saved_ms"],11,accent)
        left,right=[195+32*t for t in pre["ci"]]
        line(left,y-5,right,ink,1.3)
        for xx in (left,right):box(xx-.6,y-9,1.2,8,ink)
        label(524,y,"%.2f"%pre["saved_ms"],10,accent,True,True)
        label(637,y,"%.2f"%v["paired"]["wall"]["saved_ms"],10,navy,True,True)
    label(34,522,"三组起点不同，增量分别报告。下方是 S296 和 M235 的 16 轮固定轨迹均值，单位 ms。逐位检查另行执行。",9.5,grey)
    fixed=x["fixed"]["fixed16_ms"]
    a,b=fixed["s296"],fixed[ENDPOINT]
    box(34,535,612,37,"#EEF3F8")
    for k,(field,xx) in enumerate((("Prefill",44),("Decode",261),("整请求",447))):
        label(xx,558,"%s    %.2f  →  %.2f"%(field,a[k],b[k]),10.5,navy,True)
    title(602,3,"单算子   M243 从路由到归并，相对厂商 FP16 加速 %.3f×"%x["subgraph"]["operator_only"]["routed"]["ratio"])
    label(34,620,"四处真实路由输入，图重放中位数的等权均值，单位 µs。投影单独物化输出，完整区间使用融合实现。",9.8,grey)
    detail=x["subgraph"]["operator_only"]
    sw=x["separate_swiglu"]
    r=[]
    for name,k in (("独立 Gate/Up","gate"),("独立 SwiGLU，恢复 FP16","sw"),("独立 Down","down"),
                   ("给定 TopK 至归并","moe"),("Router 投影至归并","routed")):
        v=sw if k=="sw" else detail[k]
        r.append([name,"%.2f"%v["fp16_us"],"%.2f"%v["actual_us"],"%.3f×"%v["ratio"]])
    table(645,("计时区间","厂商 FP16","自研","加速比"),(41,377,506,637),r,4,21.5)
    label(34,781,"内部归并最坏同合同相对 L2 为 %.5f%%。从外部 FP16 输入起算，含选路的最坏同合同相对 L2 为 %.5f%%。"%
          tuple(x["subgraph"]["relative_l2"][k]*100 for k in ("internal","routed")),10,ink)
    label(34,798,"独立 SwiGLU 来自 M244，仍低于 1.2×。整模 Gate/Up 已融合激活，不能把这项独立用时加进整模。",9.6,grey)
    box(34,819,612,48,"#FBF3EA")
    label(45,839,"待核验    M243 的子图成绩不能作为新的整模成绩。",11,copper,True)
    label(45,857,"下一步核对自然生成和实际调用，再比较归并、归一化和编码的并发度。第五组题只供锁定后验收。",9.6,ink)
    line(34,885,646)
    label(34,904,"数据    research/moe_bw1000/evidence    /    M183r、M197、M224、M235、M243、M244",8.7,grey)
    label(646,904,"BW1000     /     01",9,grey,True,True)
    p.showPage()
    p.save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--font",required=True,type=Path)
    parser.add_argument("--bold",required=True,type=Path)
    parser.add_argument("--evidence",default=HERE,type=Path)
    a=parser.parse_args()
    render(a.evidence,a.out,a.font,a.bold)
