"""P800 request times and question-level differences from public summaries."""
from pathlib import Path
import argparse
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from figures import Figure,INK,LINE,MUTED,BLUE,TEAL,PALE,ORANGE,W,evidence
from length_tables import LABELS
from length_driver import CONTEXTS


def row_shapes(p,x,y):
    for j,(s,k) in enumerate((("BF16","#485d73"),("原生 W8A8","#485d73"),("自研",TEAL))):
        p.text(x,y+32*j,s,18,k,j==2,limit=115)


def make(qa,audit,arm):
    assert arm in qa["measure"] and arm in LABELS
    results=qa["results"]
    series=results[arm]
    ref=results["w8a8"]
    ci=audit["analysis"]["by_arm"][arm]["paired"]
    assert len(qa["meta"])==1536 and audit["analysis"]["draws"]==10000
    rows=("bf16","w8a8",arm)
    f=Figure(1192)
    f.header("昆仑芯 P800   /   Qwen3-30B-A3B-Instruct-2507      ·      "+LABELS[arm],
             "四档独立请求的时延与任务得分",
             "单卡，8K 分块，每条输出 128 个 token，Decode 重放 127 次图。每档同一批 384 道题自然生成，表内时延取算术平均。")
    f.rect(30,185,1660,590,"white",17)
    f.tag(64,223,"整请求时长及各阶段占比")
    for x,color,label in ((641,BLUE,"Prefill"),(795,TEAL,"Decode"),(964,"#c0cfda","其余时间")):
        f.legend(x,223,color,label)
    a=301
    end=1265
    maximum=math.ceil(max(z["seconds"][2] for armkey in rows for z in results[armkey].values()))
    ratio=(end-a)/maximum
    for tick in range(maximum+1):
        x=a+ratio*tick
        f.text(x,270,str(tick)+" s",16,MUTED,anchor="mm")
        f.line(x,288,x,746)
    for x,text in ((1342,"整请求"),(1486,"对 BF16"),(1608,"对原生")):
        f.text(x,270,text,18,MUTED,True,anchor="mm")
    for i,n in enumerate(CONTEXTS):
        y=310+i*115
        if i:
            f.line(64,y-26,1650,y-26)
        f.text(98,y+31,str(n//1024)+"K",26,INK,True,anchor="mm")
        row_shapes(f,158,y)
        for j,k in enumerate(rows):
            ry=y+32*j
            c=results[k][str(n)]
            t,d,w=c["seconds"]
            assert w+1.e-6>=t+d
            f.rect(a,ry-9,t*ratio,18,BLUE)
            f.rect(a+ratio*t,ry-9,d*ratio,18,TEAL)
            if w>t+d:
                f.rect(a+ratio*(t+d),ry-9,(w-t-d)*ratio,18,"#c0cfda")
            for start,v in ((a,t),(a+t*ratio,d)):
                if v*ratio>42:
                    f.text(start+v*ratio*.5,ry,f"{v/w:.0%}",15,"white",True,anchor="mm")
            ink=TEAL if j==2 else INK
            f.text(1342,ry,f"{w:.3f} s",19,ink,j==2,anchor="mm")
            for x,b in ((1486,"bf16"),(1608,"w8a8")):
                v="—" if k==b else f"{c['vs_'+b][2]:.3f}×"
                f.text(x,ry,v,19,ink,j==2,anchor="mm")
    for x in (30,868):
        f.rect(x,797,822,313,"white",16)
    f.tag(60,837,"相对原生 W8A8 的各阶段净节省")
    f.text(60,878,"单位为毫秒，负值表示耗时增加。",19,MUTED)
    f.tag(896,837,"三项任务等权命中率变化")
    f.text(896,878,"相对原生 W8A8，单位为百分点，线段为同时区间。",19,MUTED)
    delta=ci["w8a8"]["delta_family95"]
    extent=max(abs(q*100) for pair in delta for q in pair)
    domain=max(4,2*math.ceil(extent/2))
    xs=lambda q:1176+212*q/domain
    for dx in (-domain,0,domain):
        f.line(xs(dx),926,xs(dx),1088,LINE if dx else "#8c9aaa",2 if not dx else 1)
        f.text(xs(dx),911,f"{dx:+d}" if dx else "0",15,MUTED,anchor="mm")
    for x,k in ((111,"输入"),(291,"Prefill"),(486,"Decode"),(688,"整请求")):
        f.text(x,912,k,18,MUTED,True,anchor="mm")
    for i,n in enumerate(CONTEXTS):
        label=str(n//1024)+"K"
        y=952+39*i
        v=series[str(n)]
        b=ref[str(n)]
        f.text(111,y,label,19,INK,True,anchor="mm")
        for x,p,q in zip((291,486,688),v["seconds"],b["seconds"]):
            v_ms=1000*(q-p)
            f.text(x,y,f"{v_ms:+.1f}",21,ORANGE if v_ms<0 else TEAL,x==688,anchor="mm")
        f.text(919,y,label,19,INK,True,anchor="mm")
        low,high=(100*h for h in delta[i])
        pt=(v["macro"]-b["macro"])*100
        f.line(xs(low),y,xs(high),y,TEAL,3)
        f.point(xs(pt),y,INK,6)
        f.text(1652,y,f"{pt:+.2f}  [{low:+.2f}, {high:+.2f}]",18,INK,False,anchor="rm",limit=248)
    f.text(53,1140,"每档 Hotpot 192 题、SQuAD 96 题、检索 96 题。相同问题跨长度配对，按任务和来源段落分组重采样 10,000 次，对四档长度校正。",18,MUTED,limit=W-98)
    f.text(53,1171,"共 384 个问题，每套配置运行 1,536 个请求。题库已用于调试。得分区间仅反映本批样本的变动，不代表未见问题。",18,MUTED,limit=W-98)
    return f


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--arm")
    opt=arg.parse_args()
    qa=evidence("prefix_qa")
    arm=opt.arm or (next((key for key in ("prefix-live-local","prefix-live-io") if key in qa["measure"]),"prefix-live-wide"))
    make(qa,evidence("prefix_ci"),arm).save("lengths")
