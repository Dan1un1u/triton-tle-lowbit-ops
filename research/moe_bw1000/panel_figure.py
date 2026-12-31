"""Render a page from one locked, de-identified natural-generation study."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import figure_study
from evidence_review import bind


def data(folder, replica=False, prefix="m140"):
    def read(name):
        return json.loads((folder / (prefix+name+".json")).read_bytes())
    expected=figure_study.verify(folder,prefix,"rebuild" if replica else "independent")
    lock=read("selection")
    assert lock["identity"]["candidate"]==expected
    versions=[]
    for code,n in (("x","independent"),("d","primary")):
        agg=read(code+"-aggregate")
        robust=read(code+"robust")
        candidate=bind(lock,agg,robust,n)
        z=agg["summary"]
        # A below-target ratio must remain visible. Never replace that panel.
        # bind checks each decision against the original rule. Never suppress
        # a panel because of an unfavourable speed or native-quality result.
        assert z["same_sequences"]==384
        pairs={key:z["pairs"][candidate+"_vs_"+key] for key in ("bf16","native","s296")}
        v=pairs["bf16"]["speed"]["wall_s"]
        assert z["engineering"]["target"]==(v["ratio"]>=lock["target"])
        v_block=robust["controls"]["bf16"]["seconds"]["wall_s"]
        speed,lo,hi=v["ratio"],*v_block["ratio_block_ci95"]
        quality=pairs["native"]["tasks"]["all"]
        delta=pairs["s296"]["speed"]
        progress={k:q["blocks_of_16_ms"] for k,q in agg["timing"].items()}
        versions.append(dict(study=agg["study"],candidate=candidate,arms=z["arms"],
                             ratio=speed,ci=(lo,hi),quality=quality,delta=delta,
                             bins=progress,paired=pairs["s296"]["identical_128"],
                             flags=z["engineering"]))
    a,b=versions
    assert a["study"]==b["study"] and a["candidate"]==b["candidate"]
    solo=None
    if replica:
        proof=read("deploy")
        assert not proof["development"] and proof["graph_replays"]==127
        assert proof["source"]==b["study"] and proof["name"]==b["candidate"]
        assert proof["binding"]["count"]==384 and proof["single_copy"]["copies"]==1
        assert proof["packing"]["per_layer"] and proof["packing"]["extra_allocated"]==0
        for v in proof["checked"].values():
            assert v["identical_to_s296"]==v["n"]==384
        for k,v in proof["checked"]["paired"]["mean_ms"].items():
            assert abs(v-1000*b["arms"][b["candidate"]]["times"][k]["mean"])<1e-6
        solo=proof["checked"]["standalone"]["mean_ms"]
    return versions,solo


def draw(folder,dest,face,bold,replica,prefix="m140"):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.pdfmetrics import registerFont,stringWidth
    from reportlab.lib.colors import HexColor as color
    versions,solo=data(folder,replica,prefix)
    ident=figure_study.label(prefix)
    for k,f in (("Body",face),("Strong",bold)):registerFont(TTFont(k,str(f)))
    p=Canvas(str(dest),pagesize=(1080,743),invariant=1)
    p.setTitle(f"BW1000 MoE | {ident} 的双题组自然生成验证")
    p.setAuthor("FlagOS · BW1000")
    ink,muted,grid,teal,rust="#132F43","#456273","#C6D4DD","#007261","#9D4F21"
    pale="#EDF5F5"
    def text(x,y,s,sz=12,fill=ink,b=False,how="l",width=0):
        face="Strong" if b else "Body"
        length=stringWidth(s,face,sz)
        x-={"r":length,"c":length/2,"l":0}[how]
        assert x>=0 and x+length<=1080 and 0<y<743 and (not width or length<=width),(s,length,width)
        p.setFillColor(color(fill))
        p.setFont(face,sz)
        p.drawString(x,743-y,s)
    def right(x,y,s,*a,**kw):text(x,y,s,*a,how="r",**kw)
    def line(x,y,u,v,c=grid,w=.65):
        p.setLineWidth(w)
        p.setStrokeColor(color(c))
        p.line(x,743-y,u,743-v)
    def shade(x,y,w,h,c=pale):
        p.setFillColor(color(c))
        p.rect(x,743-y-h,w,h,fill=1,stroke=0)
    def point(x,y,r,c):
        p.setFillColor(color(c))
        p.circle(x,743-y,r,fill=1,stroke=0)
    def signed(x):return f"{x:+.2f}".replace("-","−")
    first=versions[0]
    text(35,32,"BW1000    /    Qwen3-30B-A3B-Instruct-2507    /    MoE 专项",12,teal,True)
    right(1045,32,f"S296   →   {ident}     ·     "+first["study"][:12],12,muted)
    net=first["delta"]["wall_s"]["saved_ms"]
    text(35,73,f'独立题组相对 BF16 加速 {first["ratio"]:.4f}×，比 S296 净省 {net:.1f} ms',24,ink,True)
    text(35,100,"单卡 TP=1    ·    并发 1    ·    32,768 输入    ·    128 输出    ·    8,192 分块    ·    关闭前缀缓存    ·    每请求重放 127 次 Decode 图",12,muted)
    names=("独立留出","原题复跑")
    line(35,116,1045,116)
    text(35,145,"相对同场 AITER BF16 的整请求加速比",15,ink,True)
    text(35,166,"横线是按连续 16 题分块的配对 95% 区间",11.5,muted)
    span=[2.1]+[x for v in versions for x in v["ci"]]
    s=5
    while True:
        tick=s/1000.
        start=min(-1,math.floor(round((min(span)-2.1)/tick,8)))
        if 2.1+(start+4)*tick+.0005>=max(span) and start>=-3:
            break
        s+=5
    def pos(v):
        return 142+70*((v-2.1)/tick-start)
    for i in range(5):
        v=round(2.1+(start+i)*tick,6)
        x=pos(v)
        line(x,186,x,259,muted if v==2.1 else grid,1.3 if v==2.1 else .65)
        text(x,277,f"{v:.3f}×",10.5,ink if v==2.1 else muted,v==2.1,"c")
    text(pos(2.1),184,"目标",10,muted,True,"c")
    text(558,145,"相对 S296 的每请求净节省",15,ink,True)
    text(558,166,"连续 16 题的配对均值",11.5,muted)
    for i,(col,name) in enumerate(zip((teal,rust),names)):
        x=799+i*128
        if i:p.setDash(3,1.5)
        line(x,162,x+19,162,col,1.65)
        p.setDash()
        text(x+26,166,name,11.5,col)
    for j,(key,title) in enumerate((("prefill_s","Prefill"),("decode_s","Decode"))):
        span=[x for v in versions for x in v["bins"][key]]
        reference=0 if j else fmean(span)
        span.append(reference)
        low,high=math.floor(min(span)-.5),math.ceil(max(span)+.5)
        x=558+j*256
        text(x,191,title,12,muted,True)
        right(x+156,191,f"{low} 至 {high} ms".replace("-","−"),10,muted)
        def yy(v):return 260-59*(v-low)/(high-low)
        line(x,yy(reference),x+156,yy(reference),grid,.8)
        for i,v in enumerate(versions):
            col=teal if not i else rust
            seq=v["bins"][key]
            assert min(seq)>=low and max(seq)<=high and len(seq)==24
            if i:p.setDash(3,1.5)
            for k in range(1,len(seq)):line(x+(k-1)*6.6,yy(seq[k-1]),x+k*6.6,yy(seq[k]),col,1.45)
            p.setDash()
            point(x+151.8,yy(seq[-1]),2,col)
            right(x+222,(211+43*i) if j else (218+31*i),signed(fmean(seq)),11.5,col,True)
        text(x,277,"第 1 至 24 组，灰线为"+("零值" if j else "两组均值"),10.5,muted)
        right(x+222,277,"均值 / ms",10.5,muted)
    for i,v in enumerate(versions):
        col=teal if not i else rust
        y=204+i*42
        text(35,y+4,names[i],12,col,True)
        z0,z1=map(pos,v["ci"])
        line(z0,y,z1,y,col,2)
        for x in (z0,z1):line(x,y-5,x,y+5,col,1.35)
        point(pos(v["ratio"]),y,4.7,col)
        right(523,y,f'{v["ratio"]:.4f}×',14,col,True)
        right(523,y+15,f'{v["ci"][0]:.4f} – {v["ci"][1]:.4f}',10,muted)
    line(35,297,1045,297)
    complete=all(all(row["flags"].values()) for row in versions)
    text(35,323,"四套配置的自然生成成绩"+("" if complete else "  ·  存在未通过的工程指标"),
         15,ink if complete else rust,True)
    right(1045,323,"时延为逐题均值，单位 ms    ·    成绩为答对题数",11.5,muted)
    columns=(364,458,556,654,771,863,953,1041)
    text(35,350,"题组",11,muted)
    text(134,350,"模型",11,muted)
    for x,q in zip(columns,("Prefill","Decode","整请求","对 BF16","Hotpot /192","SQuAD /96","检索 /96","共 /384")):
        right(x,350,q,11,muted)
    line(35,360,1045,360)
    for i,v in enumerate(versions):
        y=380+i*111
        text(35,y,names[i],12,teal if not i else rust,True)
        text(35,y+24,"384 题",11.5,muted)
        for j,(k,name) in enumerate((("bf16","AITER BF16"),("native","原生 W8A8"),("s296","S296"),(v["candidate"],ident))):
            a=v["arms"][k]
            b=j==3
            ink2=teal if b else ink
            t=y+24*j
            if b:shade(124,t-16.5,921,23)
            text(134,t,name,12,ink2,b)
            cells=[f'{a["times"][w]["mean"]*1000:.2f}' for w in ("prefill_s","decode_s","wall_s")]
            ratio=v["arms"]["bf16"]["times"]["wall_s"]["mean"]/a["times"]["wall_s"]["mean"]
            cells.append(f"{ratio:.4f}×")
            cells.extend(str(a["tasks"][w]["hits"]) for w in ("hotpot","squad","lookup","all"))
            for x,q in zip(columns,cells):right(x,t,q,12,ink2,b,width=84)
        line(35,y+87,1045,y+87)
    q=first["quality"]
    left,right_ci=[signed(100*z) for z in q["ci95"]]
    text(35,604,f'独立组答对率相对原生 W8A8 差 {signed(100*q["delta"])} 个百分点，配对 95% 区间 {left} 至 {right_ci}。两组与 S296 的 128 个输出 token 均逐题相同。',12,ink,True,width=1010)
    if solo:
        message=f'单份权重复跑原题 384 条，Prefill {solo["prefill_s"]:.2f}、Decode {solo["decode_s"]:.2f}、整请求 {solo["wall_s"]:.2f} ms，逐题输出与 S296 一致。'
    else:
        message="独立组和原题相对 S296 的整请求均值分别净省 "+" 和 ".join(f'{v["delta"]["wall_s"]["saved_ms"]:.2f}' for v in versions)+" ms。"
    text(35,632,message,12,ink,width=1010)
    line(35,650,1045,650)
    text(35,673,f"S296 和 {ident} 在同进程逐题交替，另保留 9 GiB Down 对照权重。BF16 与原生 W8A8 各自独立启动。统计区间未计入进程间系统漂移。",11.5,muted,width=1010)
    text(35,696,"每组配对重采样 20,000 次。原题含 16 道开发题。留出组使用新问题和输入，其中 96 道 SQuAD 复用旧段落。整请求时间独立测量。",11.5,muted,width=1010)
    text(35,719,"图中正值表示节省。Prefill 灰线为两组节省时长的均值，Decode 灰线为零。各配置均自然生成，采用同一评分规则和输出长度。",11.5,muted,width=1010)
    p.showPage()
    p.save()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--font",required=True,type=Path)
    a.add_argument("--bold",required=True,type=Path)
    a.add_argument("--replica",action="store_true")
    a.add_argument("--prefix",type=figure_study.prefix_arg,default="m140")
    q=a.parse_args()
    draw(q.folder,q.output,q.font,q.bold,q.replica,q.prefix)
