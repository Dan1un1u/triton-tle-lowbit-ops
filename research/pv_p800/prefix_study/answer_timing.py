"""A separate observer run for short answers, with no early stopping."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
from length_driver import CONTEXTS
from score_panel import canonical, row_ids, DOMAINS
from token_curve import earliest

SELF="prefix-live-local"
ARMS=("bf16","w8a8",SELF)
NAMES=("官方 BF16","原生 W8A8","局部重排＋半行缓存")


def validate_time(row):
    stamps=row["token_curve"]
    assert len(stamps)==128 and all(0<t<120 for t in stamps)
    assert stamps[0]==row["prefill_s"] and stamps[-1]<=row["wall_s"]
    assert abs(stamps[-1]-stamps[0]-row["decode_s"])<1.e-10
    observed=[round(t*1.e6) for t in stamps]
    assert all(a<b for a,b in zip(observed,observed[1:]))
    return observed


def extract(full,control,files):
    assert set(files)==set(ARMS)
    known={r[2]:r[1] for r in full["meta"]}
    ranks={r[4]:i for i,r in enumerate(full["meta"])}
    assert len(ranks)==1536 and len(known)==384
    rows={}
    idx=None
    for name in ARMS:
        data=Path(files[name]).read_bytes()
        obj=json.loads(data)
        assert obj["panel"]==96
        checked=canonical(obj,name,control[name],known)
        ids=row_ids(obj["results"])
        matched=[ranks[m[4]] for m in ids]
        if idx is None:
            idx=matched
        assert idx==matched and all(tuple(full["meta"][i][1:])==m[1:] for i,m in zip(idx,ids))
        entries=[]
        for x,a in zip(obj["results"],checked):
            stamps=validate_time(x)
            code,count=a[3],a[2]
            entries.append([count,code,stamps])
        rows[name]=dict(digest=sha256(data).hexdigest(),examples=entries)
    return dict(aligned=idx,arms=rows)


def eos(row):
    # Tokens *before* the first EOS. Its 0-based index equals that count.
    # A capped response with no EOS is right-censored at the 128th arrival.
    return row[2][min(127,row[0])]


def summarize(doc,full):
    idx=doc["aligned"]
    tested=doc["arms"]
    assert set(tested)==set(ARMS) and len(idx)==len(set(idx))==384
    meta=[full["meta"][j] for j in idx]
    assert len({k[2] for k in meta})==96
    for j in range(96):
        group=meta[4*j:4*j+4]
        assert len({x[2] for x in group})==1
        assert [x[3] for x in group]==[CONTEXTS[(j+r)%4] for r in (0,1,3,2)]
    for arm in ARMS:
        v=tested[arm]
        assert len(v["digest"])==64 and int(v["digest"],16)>0
        assert len(v["examples"])==384
        for count,code,x in v["examples"]:
            assert type(count) is int and 0<=count<=128 and len(code)==64 and int(code,16)>0
            assert len(x)==128 and all(type(t) is int and t>0 for t in x)
            assert all(s<t for s,t in zip(x,x[1:]))
    result={}
    for n in CONTEXTS:
        pos=[i for i,k in enumerate(meta) if k[3]==n]
        assert Counter(meta[i][1] for i in pos)==dict(zip(DOMAINS,(48,24,24)))
        out={}
        chosen=[tested[SELF]["examples"][i] for i in pos]
        for name in ARMS:
            obs=[tested[name]["examples"][j] for j in pos]
            official=[full["measure"][name]["samples"][idx[j]] for j in pos]
            for row,prior in zip(obs,official):
                if row[1]==prior[3]:
                    assert row[0]==prior[2]
            summary=dict(answers=median(x[0] for x in obs),capped=sum(x[0]==128 for x in obs),
                         median_eos_ms=median(map(eos,obs))/1000,mean_eos_ms=mean(map(eos,obs))/1000,
                         same=sum(x[1]==y[3] for x,y in zip(obs,official)),
                         prior128_ms=median(y[4]+y[5] for y in official)*1000,
                         clock128_ms=median(x[2][-1] for x in obs)/1000)
            if name!=SELF:
                gaps=[[summ-ours for summ,ours in zip(a[2],b[2])] for a,b in zip(obs,chosen)]
                balanced=[median(c)/1000 for c in zip(*gaps)]
                when=[earliest(c) for c in gaps]
                vals=[(eos(a)-eos(b))/1000 for a,b in zip(obs,chosen)]
                summary.update(median_gain_ms=median(vals),mean_gain_ms=mean(vals),
                               matched_wins=sum(v>0 for v in vals),matched_eos_ratio=mean(map(eos,obs))/mean(map(eos,chosen)),
                               sustained_token=earliest(balanced),never=sum(t is None for t in when),
                               early_matched=sum(eos(a)>eos(b) and a[0]==b[0] for a,b in zip(obs,chosen)),
                               equal_length=sum(a[0]==b[0] for a,b in zip(obs,chosen)),
                               progress=[balanced[i-1] for i in (1,8,16,32,48,64,128)])
            out[name]=summary
        result[str(n)]=out
    return result


def table(summary):
    out=["# 从首 token 到首个结束符","",
         "本页单独观察 96 个问题的生成时间。每档 Hotpot 48、SQuAD 24、检索 24。四个输入长度使用同一组问题，逐题匹配 384 题正式测试的输入摘要。模型自行选择输出。记录生成每个 token 时引擎已有的时间戳，保留每条请求的 128 步和 127 次图重放。","",
         "## 实际回复长度","",
         "结束时刻取第一个 EOS 到达的时刻，起点是请求被调度。答案长度不计 EOS。128 步内没有结束符的按第 128 步记录。时长列初步回答用户何时能看到已完成的回复，未计入提前终止、请求释放与网络传输。","",
         "| 输入 | 配置 | 答案长度中位数 | 未见 EOS | 到结束中位 ms | 到结束均值 ms | 与正式测试逐 token 一致 | 128 步观测 / 正式中位 ms |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for n,v in summary.items():
        for k,label in zip(ARMS,NAMES):
            a=v[k]
            out.append(f"| {int(n)//1024}K | {label} | {a['answers']:g} | {a['capped']} | {a['median_eos_ms']:.1f} | {a['mean_eos_ms']:.1f} | {a['same']}/96 | {a['clock128_ms']:.1f} / {a['prior128_ms']:.1f} |")
    out+=["","最后两列用同输入在正式测试中的记录复核。输出一致按全部 128 个 token 摘要计算。最后一列两边都取被调度到第 128 个 token 的时间，正式一侧来自同批问题对应的 Prefill 加 Decode。两次启动各自的缓存、运行顺序和系统状态也可能造成差异。","",
          "## 同题各自到结束的差额","",
          "正数为自研节省。各自 EOS 可能处于不同位置，因此加入等长回答子集和下一表的等步数对照。","",
          "| 输入 | 对照 | 自研较早 | 差额中位 ms | 差额均值 ms | 均值之比 | 等长回答中自研较早 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for n,v in summary.items():
        for k,label in zip(ARMS[:2],NAMES):
            a=v[k]
            out.append(f"| {int(n)//1024}K | {label} | {a['matched_wins']}/96 | {a['median_gain_ms']:+.1f} | {a['mean_gain_ms']:+.1f} | {a['matched_eos_ratio']:.3f}× | {a['early_matched']}/{a['equal_length']} |")
    out+=["","## 固定相同输出步数","",
          "对每个输出位置先按题相减，再取 96 个差额的中位数。最后一列给出从该步到第 128 步中位差额始终为正的第一个位置。只反映所取问题，不能用作所有提示的共同阈值。","",
          "| 输入 | 对照 | 第 1 步 | 第 8 步 | 第 16 步 | 第 32 步 | 第 48 步 | 第 64 步 | 第 128 步 | 开始持续占优 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n,v in summary.items():
        for k,label in zip(ARMS[:2],NAMES):
            a=v[k]
            cells=" | ".join(f"{x:+.1f}" for x in a["progress"])
            out.append(f"| {int(n)//1024}K | {label} | {cells} | {a['sustained_token'] or '未交叉'} |")
    out+=["","时间均为毫秒。观测回调只在独立进程中运行，保留每个 token 的累计微秒数。正式验收仍用[384 题完整请求](RESULTS.md)。[逐步时间与摘要](../evidence/prefix_answers.json) · [固定轨迹时间戳](CURVE.md)"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("panel",type=Path)
    p.add_argument("fixed",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("inputs",nargs=3)
    args=p.parse_args()
    assert __debug__ and not args.out.exists() and not args.out.with_suffix(".md").exists()
    full=json.loads(args.panel.read_bytes())
    record=extract(full,json.loads(args.fixed.read_bytes())["raw"],
                   {k:Path(v) for k,v in (pair.split("=",1) for pair in args.inputs)})
    record["summary"]=summarize(record,full)
    args.out.write_bytes((json.dumps(record,allow_nan=False,separators=(",",":"))+"\n").encode())
    args.out.with_suffix(".md").write_bytes(table(record["summary"]).encode())
