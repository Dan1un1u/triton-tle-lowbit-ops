"""Trace attribution in the top three panels, scheduler timestamps in the last."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from figures import Figure,INK,LINE,MUTED,BLUE,TEAL,ORANGE,evidence

NATIVE="w8a8"
COLORS=(TEAL,BLUE,"#625797","#bccbd6")
NAMES=("Attention","O 投影","其他设备事件","未覆盖时间")


def parts(doc):
    totals=doc["events"]
    v=(totals["attention"],totals["out"],doc["covered"]-totals["attention"]-totals["out"],doc["uncovered"])
    assert min(v)>=0. and abs(sum(v)-doc["wall"])<1.e-5
    return v


def stacks(f,study,x,role,title,arm):
    f.rect(x,182,812,393,"white",16)
    f.tag(x+29,223,title)
    for offset,col,label in zip((29,218,376,595),COLORS,NAMES):
        f.legend(x+offset,266,col,label)
    vals=[parts(study[k]["ms"][role]) for k in (NATIVE,arm)]
    scale=508/max(map(sum,vals))
    for j,v in enumerate(vals):
        start=x+160
        y=326+j*66
        f.text(x+29,y,("原生 W8A8","自研")[j],20,INK,True)
        for i,(a,c) in enumerate(zip(v,COLORS)):
            width=a*scale
            f.rect(start,y-17,width,34,c)
            if width>42:
                f.text(start+width/2,y,f"{a/sum(v):.0%}",17,INK if i==3 else "white",True,"mm")
            start+=width
        f.text(x+783,y,f"{sum(v):,.1f} ms",21,INK,True,"rm")
    f.line(x+30,445,x+782,445)
    gain=[u-v for u,v in zip(*vals)]
    for j,(label,v) in enumerate(zip(("Attention","O 投影","其余设备","未覆盖","整个阶段"),gain+[sum(gain)])):
        mid=x+89+j*157
        f.text(mid,479,label,18,MUTED,False,"mm",147)
        f.text(mid,519,f"{v:+.1f}",25,TEAL if v>0 else ORANGE,True,"mm",147)
    return gain


def blocks(f,study,arm):
    f.rect(34,598,812,475,"white",16)
    f.tag(63,640,"C    32K 请求内，每次进入 8K 新查询")
    f.text(63,684,"按 48 层累计。正值为自研省时，负值为自研多用时。",20,MUTED)
    for x,label in ((117,"截至块尾"),(298,"Attention"),(503,"其他与间隙"),(721,"整块净省")):
        f.text(x,745,label,20,MUTED,True,"mm")
    for j in range(4):
        a,b=[study[k]["by_block"]["P"+str(j+1)] for k in (NATIVE,arm)]
        diff=a["wall_ms"]-b["wall_ms"]
        saving=a["attention_ms"]-b["attention_ms"]
        y=803+60*j
        f.line(65,y-29,808,y-29,LINE,1)
        f.text(117,y,f"{8*(j+1)}K",21,INK,True,"mm")
        for x,g in zip((298,503,721),(saving,diff-saving,diff)):
            f.text(x,y,f"{g:+.1f} ms",23,TEAL if g>0 else ORANGE,True,"mm",195)


def trajectory(f,curves):
    q=curves["summary"]["8192"]["relative"][NATIVE]
    f.rect(874,598,812,475,"white",16)
    f.tag(904,640,"D    独立 8K 请求，从调度到生成第 n 个 token")
    title=("第 "+str(q["median"])+" 个 token 起，中位数持续领先原生 W8A8。" if q["median"]
           else "截至第 128 个 token，中位数未能持续领先原生 W8A8。")
    f.text(904,684,title,20,MUTED,limit=739)
    heights=q["low_ms"]+q["high_ms"]
    spacing=50*max(1,math.ceil((max(heights)-min(heights))/350))
    ylim=(min(-spacing,spacing*math.floor(min(heights)/spacing)),
          max(spacing,spacing*math.ceil(max(heights)/spacing)))
    sx=lambda i:979+(i-1)*656/127
    sy=lambda y:986-(y-ylim[0])*245/(ylim[1]-ylim[0])
    for y in range(ylim[0],ylim[1]+spacing,spacing):
        f.text(958,sy(y),f"{y:+d}" if y else "0",17,MUTED,False,"rm")
        f.line(977,sy(y),1639,sy(y),LINE if y else "#7792a6",2 if not y else 1)
    for x in (1,32,64,96,128):
        f.text(sx(x),1016,str(x),18,MUTED,False,"mm")
    for i,(a,b) in enumerate(zip(q["low_ms"],q["high_ms"]),1):
        f.line(sx(i),sy(a),sx(i),sy(b),"#c3dce5",4)
    for i in range(1,128):
        a,b=q["gain_ms"][i-1:i+1]
        f.line(sx(i),sy(a),sx(i+1),sy(b),TEAL if b>0 else ORANGE,4)
    if q["median"]:
        v=q["median"]
        f.point(sx(v),sy(q["gain_ms"][v-1]),INK,5)
    f.text(1271,1050,"纵轴为省时（ms），浅蓝色为九轮跨组差值范围。",17,MUTED,False,"mm")


def make(short,full,curve):
    f=Figure(1180)
    f.header("P800   /   Qwen3-30B-A3B-Instruct-2507    ·    单卡，8K chunk，128 输出",
             "首块 Attention 提速后，整段 Prefill 还要看哪些开销",
             "上排比较独立 8K 请求。条内为时间占比，下方数字为自研相对原生 W8A8 节省的毫秒数。两幅图的横轴分别缩放。")
    assert all(x["ctx"]==8192 for x in short.values()) and all(x["ctx"]==32768 for x in full.values())
    assert len({x["board"] for r in (short,full,curve["raw"]) for x in r.values()})==1
    arm,=set(curve["raw"])-{"bf16",NATIVE}
    assert all(arm in s and s[arm]["k640"]==curve["raw"][arm]["k640"] for s in (short,full))
    stacks(f,short,34,"P","A    8K Prefill",arm)
    stacks(f,short,874,"D","B    随后的 127 步 Decode",arm)
    blocks(f,full,arm)
    trajectory(f,curve)
    f.text(50,1108,"A–C 使用 XProfiler 单次轨迹，分别统计无交叠的设备事件和未覆盖时间。Decode 的 Attention 含 O 输入编码，Prefill 将其计入 O 投影。",19,MUTED,limit=1600)
    f.text(50,1142,"D 使用另一轮无 XProfiler 的固定轨迹。每条请求均生成 128 个 token。调度时间戳不包含提前结束和返回结果的开销。",19,MUTED,limit=1600)
    return f


if __name__=="__main__":
    curve=evidence("prefix_curve")
    p=evidence("prefix_profile_live")
    q=evidence("prefix_profile_full")
    if "prefix-live-local" in curve["raw"]:
        p.update(evidence("prefix_profile_local"))
        q.update(evidence("prefix_profile_local_full"))
    elif "prefix-live-io" in curve["raw"]:
        p.update(evidence("prefix_profile_io"))
        q.update(evidence("prefix_profile_io_full"))
    make(p,q,curve).save("prefix_paths")
