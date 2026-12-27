"""What would an omitted interval have to do to change the decision?

The bound over measured choices is exact. Over OTHER choices we report a
necessary condition, not a time estimate and not a purported hardware limit.
Fix a panel price after inspecting the first batch; check its slack on the
second batch before evaluating the denser *numerical* grid.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from region_bank import read,E
from fit_clock import save
from ceiling import grids
from gain_score import NAMES,TITLES

C=Path(__file__).resolve().parent
# ms per panel, frozen after batch A, before measuring B. The exact
# inequalities hold for every nonnegative price (no linear hardware claim).
PRICE=.012


def residuals(bank,times,trained,price=PRICE):
    assert 0<=price and len(bank)==len(times)==len(trained)>0
    offsets=[]
    tests=[]
    for choices,gains,n in zip(bank,times,trained):
        widths=(np.asarray(choices,dtype=np.int64)&63).sum(1)
        t=np.asarray(gains)
        assert 0<n<=len(choices)==len(gains) and t.ndim==1 and np.isfinite(t).all()
        assert widths[0]==0 and t[0]==0
        r=t-widths*price
        training=float(r[:n].max())
        upper=float(r.max())
        assert 0<=training<=upper and np.all(t<=widths*price+upper+1.e-12)
        offsets.append((training,upper))
        tests.extend((r[n:]-training).tolist())
    p,q=np.array(offsets).T
    return dict(first=p.tolist(),all=q.tolist(),before=float(p.sum()),after=float(q.sum()),
                extra=float((q-p).sum()),slots=int((q>p).sum()),held=len(tests),
                above=int((np.array(tests)>0.).sum()),max_above=float(max([0.,*tests])))


def necessary(panels,offset,threshold,price=PRICE):
    assert price>=0 and panels>=0 and threshold>0 and offset>=0
    allowance=price*panels+offset
    return dict(n=panels,with_no_excess=allowance,required=max(0.,threshold-allowance))


def summary():
    choices,raw,counts=grids()
    initial=read(C/"region_inputs.json")["bank"]
    for old,new in zip(initial,choices):
        assert old==new[:len(old)]
    counts0=list(map(len,initial))
    data=residuals(choices,[x[:,0] for x in raw],counts0)
    assert data["held"]==counts[1]["sets"]-96
    # Descriptive fit on A only, with a fixed charge for activating a head.
    # The later inequality uses none of the fitted regression coefficients.
    widths=np.concatenate([np.array(q)&63 for q in initial])
    us=1000*np.concatenate([m[:k,0] for m,k in zip(raw,counts0)])
    coeff=np.linalg.lstsq(np.c_[widths,widths>0,np.ones(len(widths))],us,rcond=None)[0]
    assert np.allclose(coeff[:4],[10.932,8.697,9.412,10.367],atol=.001)
    data["observed_slopes_us"]=np.round(coeff[:4],3).tolist()
    first=read(E/"consumer_pick.json")
    measured=read(E/"consumer_ceiling.json")
    dense=read(E/"consumer_dense.json")
    scales=read(E/"consumer_gain.json")["rows"]
    threshold=first["goal_ms"]
    current=first["lines"]["current"]["total"]
    assert measured["methods"]["flat"]["only_layer"]["ms"][0]<=(
        PRICE*measured["methods"]["flat"]["only_layer"]["largest"]+data["after"]+1.e-10)
    caps={k:v["panels"] for k,v in dense.items()}
    for key in NAMES:
        caps["grid_"+key]=scales[key]["lone"]["score"]["panels"]
    rows={k:dict(reference=necessary(v,data["after"],threshold),
                 increment=necessary(v,data["after"],threshold+current)) for k,v in caps.items()}
    return dict(cap_ms=threshold,prev_ms=current,price=PRICE,slack=data,rows=rows)


def doc(result):
    data=result["slack"]
    price=1000*result["price"]
    goal=result["cap_ms"]
    prev=result["prev_ms"]
    lines=["# 哪种遗漏可能改变研究判断","",
           "实测表不能排除没测过的起点、宽度或补偿办法。可以把问题反过来，问未测方案至少要多快，才能让整模省到 1%。以下只固定两次发射的调度、采样行上的精度约束和其他步骤的时间。不对新硬件或其他调度外推。","",
           "## 已知时延与未测位置分开","",
           "记第 i 个层块的时延节省为 gᵢ，使用整数 PV 的面板数为 nᵢ。选任意非负单价 p，在该层块已测表里记录 bᵢ = max(gᵢ − p nᵢ)。全关选项总在表中，所以 bᵢ ≥ 0。若总面板数不超过 M，则任意方案都满足","",
           "    Σgᵢ ≤ p M + Σbᵢ + Σmax(0, gᵢ − p nᵢ − bᵢ)","",
           "最后一项在已测表里严格为零。未测区域换到更好的位置、矩阵和向量重叠改善等都可能让它大于零。如果精度约束固定，距离目标所差的时间必须由这一项、核外节省，或二者共同提供。这里不假定每多用一个整数面板就固定节省 p。","",
           f"看完第一批严格表后，在第二批开始前取 p = {price:.0f} µs。首批 96 个截距合计 {data['before']:.3f} ms。"
           f"第二批不重复的 {data['held']:,} 个选项中，{data['above']:,} 个超过旧界，单个最多超 {data['max_above']*1000:.2f} µs。"
           f"按层块各取一次最有利的超额，{data['slots']} 个层块合计增加 {data['extra']:.3f} ms。重算后的截距合计 {data['after']:.3f} ms。","",
           f"以全浮点 PV 为起点，目标净省 {goal:.2f} ms。若要求在现行表上再省 1%，还要算入已有的 {prev:.2f} ms 主核节省。下表两列缺口都以其他阶段不变为条件。零表示这条不等式本身无法排除，不表示可实现。","",
           "| 数值约束 | M | 未超出实测截距时最多省 ms | 相对全浮点还缺 ms | 相对现行表还缺 ms |",
           "|---|---:|---:|---:|---:|"]
    labels=[("standard","全部连续区间，七组原保护"),("layer","全部连续区间，七组 1% 层约束"),
            ("seen","全部连续区间，十组 1% 层约束")]
    labels+=[("grid_"+k,"原网格，"+t) for k,t in zip(NAMES,TITLES)]
    for key,name in labels:
        r=result["rows"][key]
        a,b=r["reference"],r["increment"]
        lines.append(f"| {name} | {a['n']} | {a['with_no_excess']:.3f} | {a['required']:.3f} | {b['required']:.3f} |")
    lines+=["","前三行只对当前 P127 做所有连续区间的数值枚举。其余行使用七类原保护，允许在预设网格内为每种补偿独立选区，倍率生成及使用均按免费处理。对现行 P127 以外的数值方案，时延与实际代价的差异也属于未测项。逐面板逐行恢复还改变矩阵接口，仅供对照。","",
            "若新增快速路径能同时改变后续层、回退或 Decode，总收益可能改变。实测整模值由单独的同进程对照给出。","",
            "[连续区间精度](DENSE.md) · [已测表上界](CEILING.md) · [逐层截距](../evidence/consumer_reach.json) · [整请求](ENGINE.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--build",action="store_true")
    opt=parser.parse_args()
    assert __debug__
    result=summary()
    text=doc(result)
    record=E/"consumer_reach.json"
    path=C/"REACH.md"
    if opt.build:
        save(record,result)
        path.write_bytes(text.encode())
    else:
        assert read(record)==result and path.read_text(encoding="utf8")==text
    print(result["slack"]["before"],result["slack"]["after"])
