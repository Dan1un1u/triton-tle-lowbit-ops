"""Re-analyse the impact of one row gain reused along the K dimension."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np

from row_compensation import NAMES, TRAIN, CHECK, choices
from region_bank import E, ROOT, word, bag, read, choices as coupled, CRITERIA
sys.path.insert(0,str(ROOT))
from interval_oracle import optimum
from pack_costs import pack

C=Path(__file__).resolve().parent
ALL=TRAIN+CHECK


def codes(slot):
    return [0]+[word(i,j) for i,j in choices(25 if slot<48 else 38)]


def load(archive):
    with np.load(archive,allow_pickle=False) as f:
        arrays=dict(f)
    assert arrays["coeff"].shape==(96,4,64,2) and np.abs(arrays["coeff"].astype(int)).max()<=32
    assert arrays["hist"].shape==(96,10,len(NAMES),5)
    assert np.all(arrays["hist"].sum(-1)==arrays["count"].sum(-1)[:,:,None])
    for k in ("cost0","cost1","power","count"):
        assert np.isfinite(arrays[k]).all() and (arrays[k]>=0.).all()
    return arrays


def series(z,i,name,domain=slice(None)):
    losses=z[f"cost{i//48}"][i%48,domain,z.get("modes",NAMES).index(name)]
    zero=np.zeros_like(losses[:,:,:1])
    return (codes(i),z["count"][i,domain],z["power"][i,domain],np.concatenate((zero,losses),axis=2))


def audit_flat(blocks):
    # Keep the uncorrected path independent of this archive; check identity
    # only after collecting the experiment, never fit to its reference errors.
    reference=read(E/"consumer_costs.json")
    worst=[0.,0.]
    for i in range(96):
        current=series(blocks,i,"flat",slice(len(TRAIN)))
        old=bag(reference,i)
        assert current[0]==old[0] and (current[1]==old[1]).all()
        for j,(v,t) in enumerate(zip(current[2:],old[2:])):
            err=np.max(np.abs(v-t)/np.maximum(np.abs(t),1.e-15))
            worst[j]=float(max(err,worst[j]))
            assert np.allclose(v,t,rtol=1.e-4,atol=1.e-13),(i,j,err)
    return worst


def widest(z,arm,rule,criteria=CRITERIA):
    # Censor all three held-out inputs *before* building the admissible set.
    joint=rule!="lone"
    slots=[series(z,i,arm,slice(len(TRAIN))) for i in range(96)]
    words=[]
    for i in range(48 if joint else 96):
        group=(slots[i],slots[i+48]) if joint else (slots[i],)
        links,ok,cost=coupled(group,rule,criteria)
        n,select=optimum((links&63).sum(1),cost,ok)
        chosen=links[list(select)].T
        assert n==int((chosen&63).sum())
        words.append(chosen.tolist())
    return [v for block in zip(*words) for v in block]


def evaluate(z,arm,table):
    assert len(table)==96
    err=[]
    energy=[]
    for i,w in enumerate(table):
        ids,_,p,sse=series(z,i,arm)
        locations=[ids.index(q) for q in w]
        err.append(sse[:,np.arange(4),locations].sum(axis=1))
        energy.append(p.sum(1))
    v,e=np.asarray(err),np.asarray(energy)
    assert v.shape==e.shape==(96,len(ALL)) and (e>0.).all()
    q=np.sqrt(v/e)
    def metrics(s):
        x=q[:,s]
        return dict(pooled=float(np.sqrt(v[:,s].sum()/e[:,s].sum())),
                    worst=float(x.max()),bad=int(np.count_nonzero(x>=.01)),n=x.size)
    return dict(train=metrics(slice(len(TRAIN))),hold=metrics(slice(len(TRAIN),None)),
                separate={d:metrics(j) for j,d in enumerate(ALL)},
                panels=sum(w&63 for words in table for w in words))


def summary(z):
    base=read(E/"consumer_bank.json")
    fixed=base["tables"]
    obs=dict(error_reproduction=audit_flat(z),training=list(TRAIN),holdout=list(CHECK),rows={},
             coefficient_bytes=int(z["coeff"].size//2),
             holdout_rows=int(z["count"][:,len(TRAIN):].sum()))
    # The stress point only changes the simulated code assignment. Never
    # install it in the model. It is identical for all scale predictors.
    test=[[word(1,12)]*4 for _ in range(96)]
    for j,name in enumerate(NAMES):
        p=dict(hist=z["hist"][:,len(TRAIN):,j].sum(axis=(0,1)).tolist(),
               current=evaluate(z,name,fixed["current"]),pressure=evaluate(z,name,test))
        for rule in ("lone","same","history"):
            table=widest(z,name,rule)
            p[rule]=dict(score=evaluate(z,name,table),table=table)
            if name=="flat":
                assert p[rule]["score"]["panels"]==sum(r["panels"] for r in base["rows"][rule])
            assert p[rule]["score"]["train"]["worst"]<=CRITERIA[0]+1.e-12
        obs["rows"][name]=p
    return obs


TITLES=("64 行共享","离线头与排序位置","上游 192 点","上游与离线残差","已知全历史的行能量","每面板逐行恢复")


def document(report):
    t=["# 用一个行倍率代替每面板逐行定标","",
       "固定 K640 的实机行序、量化物理 KV、整数 QK、指数查表、V 倍率、有效位置和原有回退行。比较 PyTorch 中改变 P 的编码后，各行分子和分母一起变化的输出。误差参考为相同 P、V 直接做浮点 PV。下表均为抽样数值实验，无新增设备时延成绩。","",
       "## 判断能否改变精度边界","",
       "每种方案只用七组非计分输入拟合，另用三组未参与本轮拟合的列式文本、双语和对话输入复核。每份有两个长块、每块 48 层、每层 4 个 KV 头，每头取 32 个真实的 64 行物理组。原来整行回退的查询不参与误差统计，仍参与尺度峰值。下面先固定区间，比较三组合并的输出相对 L2 和 288 个层块中的最大值。","",
       "| P 编码 | 现行窗口 L2 | 最差层 | 固定 12 面板 L2 | 最差层 |",
       "|---|---:|---:|---:|---:|"]
    for label,key in zip(TITLES,NAMES):
        r=report["rows"][key]
        a,b=[r[k]["hold"] for k in ("current","pressure")]
        t.append(f"| {label} | {a['pooled']:.4%} | {a['worst']:.4%} | {b['pooled']:.4%} | {b['worst']:.4%} |")
    t+=["","固定 12 面板仅检查数值边界。每个头从第二个面板起取 12 个，共 4,608 个层块及头上的面板，所有方法使用相同位置。这一设定只在 CPU 上执行。","",
        "## 在相同标定约束下重新选择","",
        "按七组输入的各层 L2 ≤ 0.4%、每 KV 头 ≤ 0.6% 和行数门槛，分别求最大面板数。只有最后两行允许使用尚未产生的面板数据。每项结果在三组留出输入上按原表评估，未按留出结果重选窗口。","",
        "| P 编码 | 两次独立 | 共同历史相同 | 全部相同 | 独立选择最差层 | 独立选择 ≥1% | 共同历史最差层 | 共同历史 ≥1% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label,key in zip(TITLES,NAMES):
        v=report["rows"][key]
        a,b,c=[v[k]["score"] for k in ("lone","history","same")]
        x,y=a["hold"],b["hold"]
        t.append(f"| {label} | {a['panels']} | {b['panels']} | {c['panels']} | {x['worst']:.3%} | {x['bad']}/{x['n']} | {y['worst']:.3%} | {y['bad']}/{y['n']} |")
    t+=["","## 倍率如何生成","",
        "对一个物理行组，给第 i 行的全部权重乘相同的正数 uᵢ，保持 64 行共用一个面板倍率 a。令整数码为 RNE(Pᵢⱼ uᵢ a)，a 取 127 除以该面板缩放后的峰值并保留生产下限。分子和分母使用同一批整数码。处理浮点区域时要对同一行也乘 uᵢ。在精确实数下，这个行倍率会在最终相除时消去。本实验把行倍率在比较坐标里除掉，保留生产分母与完整误差交叉项。这是有利于补偿的数值假设。","",
        "离线表以块、层、KV 头、查询头和排序后八行一组的名次为索引。用七组输入中所有历史面板的行二范数取对数并减去组均值，稀疏项向 0 收缩，按四分之一比特舍入后存成有符号字节。单套表 24 KiB。上游方案只用预采样的 192 个键位置估计质量。组合方案以一半的对数质量加离线预测的剩余量。实机的采样实现可能有不同的舍入，此处直接从同位置查表结果取值。","",
        "中间四行将行补偿量化到 0 至 4 的整数右移，64 行仍只需一个矩阵恢复系数。全历史行能量和每面板逐行峰值是使用未来信息的诊断。后者每面板需要 64 个恢复系数，无法用现行单次 64 行发射直接表达。所有结果都没有计入额外舍入、保护触发和实际向量操作。","",
        "[CPU 合同](row_compensation.py) · [标定与留出评价](gain_score.py) · [逐层数据](../evidence/consumer_gain.json)"]
    return "\n".join(t)+"\n"


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--folder",type=Path)
    ap.add_argument("--build",action="store_true")
    opt=ap.parse_args()
    assert __debug__
    archive=E/"consumer_gain_cost.npz"
    if opt.folder:
        pack(opt.folder,archive)
    report=summary(load(archive))
    txt=json.dumps(report,allow_nan=False,separators=(",",":"))+"\n"
    docs=((E/"consumer_gain.json",txt),(C/"SCALES.md",document(report)))
    for path,body in docs:
        if opt.folder or opt.build:
            path.write_bytes(body.encode())
        else:
            assert path.read_text(encoding="utf8")==body
    print("\n".join(docs[1][1].splitlines()[8:16]))
