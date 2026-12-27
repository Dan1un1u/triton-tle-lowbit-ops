"""Render the P800 PV decision figures from the checked public measurements."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from figures import Figure,INK,MUTED,TEAL,BLUE,ORANGE,GOLD,GRAY,PALE,LINE,evidence

def design():
    plans=evidence("consumer_pick")
    bound=evidence("consumer_ceiling")
    data=evidence("consumer_limit_scope")
    risk=evidence("consumer_gain")["rows"]
    a=bound["methods"]["flat"]["only_layer"]
    assert data["group"]["free"]["lone"][0]==a["ms"][0]
    clock=plans["lines"]
    goal=plans["goal_ms"]
    f=Figure(1088)
    f.header("P800    /    01      分页 ATTENTION    ·    固定 K640 与两波调度",
             f"保留精度余量，免费选择量化区域最多省 {clock['union']['total']:.2f} ms",
             f"24K、32K 两个长块共 96 个层块    /    {bound['choices']:,} 组选区    /    两波一起计时    /    时间为相对全浮点 PV 的累计节省")
    f.rect(38,190,1644,465,"white",18)
    f.tag(73,232,"控制同一 V 面板的所有消费者")
    f.text(1640,232,"主核节省  ·  ms",22,MUTED,False,"rm")
    start,end=429,1610
    def point(v):
        return start+(end-start)*v/46.
    for v in range(0,40,10):
        q=point(v)
        f.line(q,298,q,582)
        f.text(q,277,str(v),19,MUTED,False,"mm")
    q=point(goal)
    f.line(q,297,q,582,ORANGE,2)
    f.text(q,277,f"1% 约 {goal:.2f}",20,ORANGE,True,"mm")
    for j,(name,num,color) in enumerate([
        ("所有位置跨块同精度",clock["same"]["total"],GRAY),
        ("共同历史跨块同精度",clock["history"]["total"],GRAY),
        ("现行 P127",clock["current"]["total"],TEAL),
        ("逐层逐块选最快的区域",clock["union"]["total"],BLUE),
        ("仅约束标定层误差 ≤1%",a["ms"][0],ORANGE)]):
        y=322+j*59
        f.text(73,y,name,24,INK,False,limit=327)
        f.rect(start,y-14,point(num)-start,28,color,5)
        f.text(point(num)+13,y,f"{num:.2f}",22,color,True)
    bad=a["score"]["hold"]
    f.text(73,617,f"橙色柱只作诊断。三组留出输入抽检中，{bad['bad']}/{bad['n']} 个层块相对 L2 超限。竖线按一次 {plans['request_ms']/1000:.3f} s 整请求估算，仅供参照。",21,MUTED,limit=1540)
    f.rect(38,675,803,372,"white",18)
    f.rect(861,675,821,372,"white",18)
    f.tag(73,717,"能否把 P 的倍率提前算好")
    for x,s in [(73,"固定原选区"),(575,"合并 L2"),(796,"最差层块 L2")]:
        f.text(x,770,s,20,MUTED,False,"lm" if x==73 else "rm")
    f.line(73,792,797,792)
    for i,(name,title) in enumerate((("flat","64 行共享"),("offline","离线补偿"),("factor","上游采样 + 离线补偿"),("row","每面板逐行恢复 *"))):
        z=risk[name]["current"]["hold"]
        y=824+i*45
        f.text(73,y,title,22)
        f.text(575,y,f"{z['pooled']:.3%}",23,INK,True,"rm")
        f.text(795,y,f"{z['worst']:.3%}",23,ORANGE if z["worst"]>=.01 else INK,True,"rm")
    f.text(73,1009,"* 逐行恢复需要改变矩阵接口，未计入运行开销。",19,MUTED)
    f.tag(895,717,"为什么省下的搬运很少")
    t=evidence("consumer_traffic")
    v=t["waves"][-1]
    f.text(895,771,"同一 KV 头的 640 键面板，按逻辑操作数计算",20,MUTED)
    f.line(895,792,1640,792)
    def line(n,label,value,c):
        y=826+n*54
        f.text(895,y,label,22)
        f.text(1638,y,value,24,c,True,"rm")
    line(0,"V 暂存读取次数",str(v["loads"])+" 次 → "+str(v["loads"])+" 次",INK)
    line(1,"矩阵操作数 P 和 V 写入",f"−{(v['p']+v['v'])/2**20:.2f} MiB",TEAL)
    line(2,"P 新增的片上转码写入和重读",f"+{v['p']*2/2**20:.2f} MiB",ORANGE)
    f.text(895,1009,"三行只列部分端点。不能据此推算物理 HBM 流量或时延。",19,MUTED)
    f.save("consumer_design")


def granularity():
    d=evidence("consumer_group_report")["rows"]
    plans=evidence("consumer_free_factors")
    axis=[(64,"flat","flat"),(32,"head32","panel32"),(16,"head16","panel16"),
          (8,"head8","panel8"),(1,"factor","row")]
    f=Figure(1090)
    f.header("P800    /    03      数值试验    ·    固定 INT8 QK、物理行序和现行混合区域",
             "每 8 行提前补偿一次，效果为何不如逐面板定标",
             "CPU 重算    /    3 组留出输入，288 个层块    /    参考为相同查询和物理 KV 的浮点 PV    /    指标为抽样输出的合并相对 L2")
    f.rect(38,190,1644,476,"white",18)
    f.tag(73,233,"行分组相同，倍率的更新频率不同")
    f.text(1258,235,"每次 64 行 PV 的恢复倍率数",22,INK,True)
    f.rect(76,267,17,17,TEAL,4)
    f.text(107,276,"按组补偿，沿全部历史复用",20,MUTED)
    f.rect(498,267,17,17,BLUE,4)
    f.text(530,276,"每个 640 键面板按组重新定标",20,MUTED)
    for j in range(5):
        y=576-j*56
        f.line(170,y,1140,y)
        f.text(150,y,f"{j/10:.1f}%",19,MUTED,False,"rm")
    for j,(n,first,second) in enumerate(axis):
        x=273+190*j
        for name,c,shift in ((first,TEAL,-36),(second,BLUE,36)):
            val=d[name]["current"]["hold"]["pooled"]
            top=576-560*val*100
            f.rect(x+shift-27,top,54,576-top,c,4)
            f.text(x+shift,top-22,f"{100*val:.3f}",17,c,True,"mm")
        f.text(x,611,f"{n} 行",22,INK,n==8,"mm")
    f.line(1184,228,1184,620)
    for j,(head,body,color) in enumerate((("提前补偿","按面板恢复 1 个倍率",TEAL),
               ("逐面板定标","每 8 行一组需要 8 个倍率",BLUE))):
        y=306+112*j
        f.text(1258,y,head,23,color,True)
        f.text(1258,y+40,body,22,INK)
    f.text(1258,530,"当前入口只接收 1 个。",23,INK,True)
    f.text(1258,576,"多倍率方案仅作数值对照，",20,MUTED)
    f.text(1258,608,"下表只计单倍率方案。",20,MUTED)
    f.rect(38,688,1644,360,"white",18)
    f.tag(73,732,"只允许单倍率恢复，假设每头可免费选择上游补偿")
    f.text(1636,733,"基于实测时间的条件上界  ·  ms",21,MUTED,False,"rm")
    for x,label in ((73,"约束"),(756,"原方案"),(1054,"每头任选"),(1334,"再预知行能量"),(1639,"内部目标")):
        f.text(x,789,label,21,MUTED,False,"lm" if x==73 else "rm")
    f.line(73,815,1640,815)
    for i,(key,tag) in enumerate((("strict","七组标定，保留精度余量"),("all","十组已知，仅限制逐层误差 ≤ 1%"))):
        y=853+i*57
        f.text(73,y,tag,23)
        for x,k in ((756,"unchanged"),(1054,"producer"),(1334,"future")):
            v=plans["arms"][k][key]["loose"]["budget"]["with_no_excess"]
            f.text(x,y,f"{v:.2f}",24,TEAL if k=="producer" else INK,True,"rm")
        f.text(1639,y,f"{plans['cap_ms']:.2f}",24,ORANGE,True,"rm")
    f.text(73,972,"表中保留固定矩阵接口，只比较离散网格。假设未测选区仍满足每面板 12 µs 加逐层截距的时间界，且核外开销不变。",20,MUTED)
    f.text(73,1006,"允许按输入免费获知误差、切换倍率算法，区域仍由每个 KV 头的消费者共享。条件上界不等于实际整请求节省。",20,MUTED)
    f.save("consumer_factors")


def outcome():
    d=evidence("consumer_pair384")["summary"]
    batch=evidence("consumer_engine")["summary"]
    m=d["speed"][-1]
    f=Figure(1092)
    f.header("P800    /    02      同调度整请求    ·    只切换 PV",
             f"384 题配对平均省 {m['mean'][2]:.2f} ms，内部目标为 {m['requirement']:.2f} ms",
             "Qwen3-30B-A3B-Instruct-2507    /    单卡单并发    /    32K 输入、128 输出、8K 分块    /    各组 INT8 QK、相同的图和专家调度")
    f.rect(38,190,1644,457,"white",18)
    f.tag(73,233,"全浮点 PV → 现行混合 PV")
    f.text(1638,233,"整请求节省  ·  ms",22,MUTED,False,"rm")
    rows=[]
    for phase,title in (("fixed","固定轨迹"),("natural","自然生成，首批 96 题")):
        a=batch[phase]["comparisons"]["off"]["current"]
        rows.append((title,*a["net_ms"],*a["ci_ms"]))
    rows.append(("全部 384 题",*m["mean"],*d["ci_ms"]))
    left=min([-5]+[v[-2]-3 for v in rows])
    right=max([48]+[v[-1]+4 for v in rows])
    def x(v):
        return 832+(v-left)/(right-left)*782
    for v in range(0,41,10):
        f.line(x(v),315,x(v),556)
        f.text(x(v),286,str(v),20,MUTED,False,"mm")
    f.text(73,286,"同题配对",21,MUTED)
    for a,t in ((485,"Prefill 省 ms"),(676,"Decode 省 ms")):
        f.text(a,286,t,20,MUTED,False,"rm")
    q=x(m["requirement"])
    f.line(q,310,q,556,ORANGE,3)
    f.text(q+24,285,"1%",20,ORANGE,True,"lm")
    for j,(name,p,g,w,lo,hi) in enumerate(rows):
        y=351+83*j
        color=BLUE if j!=2 else TEAL
        f.text(73,y,name,24,INK,j==2,limit=306)
        for a,t in ((485,p),(676,g)):
            f.text(a,y,f"{t:+.2f}",24,INK,True,"rm")
        f.line(x(lo),y,x(hi),y,color,4)
        for k in (lo,hi):
            f.line(x(k),y-9,x(k),y+9,color,2)
        f.point(x(w),y,color,8)
        f.text(x(hi)+20,y,f"{w:+.2f}  [{lo:.2f}, {hi:.2f}]",21,color,True)
    f.text(73,607,"正值代表启用混合 PV 后更快。横线为按四轮配对重抽的 95% 区间，竖线按 384 题的浮点 PV 均值计算。整请求包含阶段间隙。",20,MUTED,limit=1559)
    f.rect(38,668,1644,386,"white",18)
    f.tag(73,711,"任务表现    /    原生对照取同题档案")
    for a,k in ((768,"Hotpot"),(965,"SQuAD"),(1140,"检索"),(1352,"命中总数"),(1637,"三任务等权")):
        f.text(a,765,k,21,MUTED,False,"rm")
    f.line(73,791,1640,791)
    for i,(name,label) in enumerate((("w8a8","原生 W8A8"),("off","自研 W8A8，浮点 PV"),("current","自研 W8A8，混合 PV"))):
        s=d["scores"][name]
        y=824+i*54
        f.text(73,y,label,24,INK,i==2)
        for (h,n),a in zip(s["by_task"],(768,965,1140)):
            f.text(a,y,f"{h}/{n}",23,INK,i==2,"rm")
        f.text(1352,y,f"{s['hits']}/384",23,INK,i==2,"rm")
        f.text(1637,y,f"{s['macro']:.2%}",24,TEAL if i==2 else INK,True,"rm")
    a,b=(v*100 for v in d["ci_score"]["pv"])
    f.text(73,1009,f"开关 PV 后 {d['best']} 题由错转对，{d['lost']} 题由对转错。等权命中率差的 95% 区间为 [{a:+.2f}, {b:+.2f}] 个百分点。",21,MUTED)
    f.save("consumer_request")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--design-only",action="store_true")
    args=parser.parse_args()
    design()
    granularity()
    if not args.design_only:
        outcome()
