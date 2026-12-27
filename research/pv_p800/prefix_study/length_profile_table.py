"""Summarize XProfiler runs, independently from official stopwatch timings."""
import argparse
from pathlib import Path
from statistics import median
from length_tables import LABELS,read,section

ROLES={"attention":"Attention 含写页","norm":"残差与归一化","qkv":"QKV 投影",
       "qk_rope":"Q/K 归一化和旋转","out":"O 输入编码与投影","gate":"Gate / Up",
       "activation":"SwiGLU","down":"Down","route":"路由","combine":"合并","last_fc":"词表投影","other":"其他设备事件"}


def delta_row(events,ref,tag):
    a,b=ref["events"].get(tag,0.),events["events"].get(tag,0.)
    return [a,b,a-b]


def delta_table(rows,chosen):
    a=rows["w8a8"]
    b=rows[chosen]
    measured=(b["ctx"]//1024)
    assert a["ctx"]==b["ctx"]
    out=[f"单位为毫秒。自研取{LABELS[chosen]}，正差值表示自研节省。Prefill 和 Decode 各含全部设备事件和未覆盖时间。","",
         "| 模块 | 原生 P | 自研 P | 净省 P | 原生 D | 自研 D | 净省 D |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for key,label in list(ROLES.items())+[("uncovered","设备事件未覆盖"),("wall","窗口总时长")]:
        vals=[]
        for k in ("P","D"):
            x=a["ms"][k]
            y=b["ms"][k]
            assert set(x["events"])<=set(ROLES) and set(y["events"])<=set(ROLES)
            if key in ("uncovered","wall"):
                vals.extend([x[key],y[key],x[key]-y[key]])
            else:
                vals.extend(delta_row(y,x,key))
        cells=" | ".join(f"{v:+.2f}" if i%3==2 else f"{v:.2f}" for i,v in enumerate(vals))
        out.append(f"| {label} | {cells} |")
    out+=["","P 与 D 分别表示预填充和解码。两套实现融合边界不同。自研预填充的归一化包含下游整数输入的编码，原生在 QKV 或专家准备内做对应工作。自研的 `expert_gate_pair_swiglu` 融合了激活，表中自研 P 的激活列只剩 `_encode_bounded` 等后处理。两列单独的差值不能当作 SwiGLU 或 Gate 的速度对照。Decode 两侧把 O 输入编码计入 Attention，Prefill 两侧均放在 O 投影。",
          "","下表按更大的计算区间合并局部融合的边界。其他层内工作包括残差、归一化、路由、投影、激活及归并。词表头、剩余设备事件和没有硬件事件覆盖的间隔另列。每格为原生 / 自研，单位为毫秒。","",
          "| 阶段 | Attention | O 投影段 | 其他层内工作 | 词表头及其余事件 | 未覆盖 |",
          "|---|---:|---:|---:|---:|---:|"]
    for k in ("P","D"):
        def buckets(x):
            e=x["ms"][k]
            t=e["events"]
            included=sum(t.get(name,0.) for name in ("norm","qkv","qk_rope","gate","activation","down","route","combine"))
            values=[t["attention"],t["out"],included,t["last_fc"]+t["other"],e["uncovered"]]
            assert abs(sum(values)-e["wall"])<1.e-4
            return values
        out.append("| "+k+" | "+" | ".join(f"{u:.2f} / {v:.2f}" for u,v in zip(buckets(a),buckets(b)))+" |")
    return section(f"{measured}K 独立请求的模块时间",out)


def prefill(rows):
    assert len({x["ctx"] for x in rows.values()})==1
    ctx=rows["w8a8"]["ctx"]//1024
    bl=["| 输入块 | 配置 | 定标、写页与检查 | 采样和准备 | 主核 | 风险检测 | 恢复与写出 | 回退 | Attention | 窗口总时长 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    abls=["| 输入块 | 配置 | Q 打包 | 分桶 | 保护检查 | 检查归并 | O 输入定标 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for i in range(ctx//8):
        for key in ("w8a8","prefix-live-pair","prefix-live-wide","prefix-live-io","prefix-live-local"):
            if key not in rows:
                continue
            label=LABELS[key]
            b=rows[key]["by_block"]["P"+str(i+1)]
            short=str(8*(i+1))+"K"
            header=f"| {short} | {label} | "
            t=b["ms"]
            if key=="w8a8":
                cells=" | ".join(["—"]*6)
            else:
                arr=(t["pack"]+t["page"]+t["guard"],t["prepare"],t["long"]+t["short"],
                     t["flags"],t["normalize"],t["repair"])
                assert abs(sum(arr)-b["attention_ms"])<1.e-5
                cells=" | ".join(f"{v:.2f}" for v in arr)
                info=b["per_layer_device_us"]
                stamps=[info[q] for q in ("quantize_vector","order_peaks_vector","check","merge","encode_prefill_o_vector")]
                abls.append(header+" | ".join(f"{sum(v)/1000:.2f} ({len(v)})" for v in stamps)+" |")
            bl.append(header+cells+f" | {b['attention_ms']:.2f} | {b['wall_ms']:.2f} |")
    return section(f"{ctx}K 请求中每个 8K 块的 Prefill",[
        "同一块的 48 层按实际事件归类。输入块标注截至块尾的总 KV 长度。厂商融合主核按完整 Attention 报告。","",
        *bl,"","下面抽出五类调用，单位为累计毫秒，括号内是实际发射数。前四列已经计入上表。O 输入定标归入 O 投影，独立于 Attention 单算子边界。","",*abls])


def layers(rows,chosen):
    ctx=rows["w8a8"]["ctx"]//1024
    table=["| 总 KV | 原生中位 | 自研中位 | 自研更快层数 | 48 层累计净省 | 定序前字索引 | 定序前 INT8 索引 | 定序后字索引 | 定序后 INT8 索引 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for j in range(ctx//8):
        key="P"+str(j+1)
        a=rows["w8a8"]["by_block"][key]
        b=rows[chosen]["by_block"][key]
        u,v=[r["per_layer_attention_us"] for r in (a,b)]
        gains=sum(x>y for x,y in zip(u,v))
        assert len(u)==len(v)==48
        extra=" | ".join(f"{sum(x)*.001:.2f}" for x in zip(*b["per_layer_select_us"]))
        table.append(f'| {(j+1)*8}K | {median(u)*.001:.3f} | {median(v)*.001:.3f} | {gains}/48 | '
                     f'{a["attention_ms"]-b["attention_ms"]:+.2f} | {extra} |')
    first=rows[chosen]["by_block"]["P1"]
    ref=rows["w8a8"]["by_block"]["P1"]["per_layer_attention_us"]
    slow=[str(i) for i,(a,b) in enumerate(zip(ref,first["per_layer_attention_us"])) if a<=b]
    repairs=[f"{i} 层 {t:.2f} μs" for i,t in enumerate(first["per_layer_repair_us"]) if t>0]
    note=("首块比原生耗时长或相同的层为 "+("、".join(slow) or "无")+
          "。计入回退设备事件的层及耗时为 "+("、".join(repairs) or "无")+"。层号从 0 开始。")
    return section(f"{ctx}K 实际请求内的 Attention 层分布（{LABELS[chosen]}）",[
        "单位为毫秒。按层号对齐两套整模各自生成的真实输入。中位数取该块的 48 层，其余时间为总和。这里只比较设备区间，不能替代向双方传入同一份张量的独立算子测试。","",*table,
        "",note,"","末四列都是自研准备阶段 index_select 的子集。按分桶前后和内核的元素宽度分类。字索引指读取 32 或 64 位元素的调用。没有分桶的层记在前两列。不得把这四列再次加到准备时间中。"])


def decode(rows):
    ctx=rows["w8a8"]["ctx"]//1024
    t=["| 配置 | 计数和活动页编码 | 写页 | QK | 页内处理 | 跨页统计 | PV | 归并和 O 编码 | Attention |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,b in rows.items():
        if key=="w8a8":
            continue
        z=b["decode_device"]["ms"]
        d=b["ms"]["D"]
        setup=sum(z.get(k,0.) for k in ("_count_native","encode_groups","active_words","active_groups","visits_other","visits_index_add"))
        arr=(setup,d["detailed"]["pack_decode_native"],z["qk_reuse_query_staged"],z.get("live_bridge",z.get("bridge")),
             z["page_weights_shared"],z.get("pv_live",z.get("pv_one_launch")),z["merge_encode_o"])
        assert abs(sum(arr)-d["events"]["attention"])<1.e-5
        t.append("| "+LABELS[key]+" | "+" | ".join(f"{q:.2f}" for q in (*arr,sum(arr)))+" |")
    return section(f"{ctx}K 请求的 127 次图重放",[
        "每行是一个独立进程的设备轨迹。各层整数 QK、桥接、跨页统计、PV 和归并各 6,096 次。先看分项是否随页数变化，再用无追踪的九轮结果判断整请求。","",*t])


def switch(doc):
    out=["保持相同模型加载、专家路由、K640 和解码图，每种长度在每轮都测完整八种组合。正数表示省时。括号内为八轮中获益的轮数。P1–P4 是阶段设备事件，前三列是主机时延。","",
         "| 请求 | 开关 | Prefill | Decode | 整请求 | P1 | P2 | P3 | P4 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n,b in doc["summary"].items():
        for k,s in b["effects"].items():
            label=dict(sort="分桶",risk="保护检查",pack="Q 打包",scale="Q 尺度排列",regroup="区内重排",encode="O 半行缓存",all="全开对全关")[k]
            def fmt(q):
                if q not in s["medians_ms"]:
                    return "—"
                return f'{s["medians_ms"][q]:+.2f} ({s["faster_rounds"][q]})'
            out.append(f"| {int(n)//1024}K | {label} | "+" | ".join(fmt(q) for q in ("prefill","decode","wall","P1","P2","P3","P4"))+" |")
    if doc["trace"]["contracts"].get("trial")=="moves":
        return section("Q 重排和 O 编码的单引擎实验",out+["","[三个开关的实际调用数与时延](../evidence/prefix_moves.json)"])
    return section("单引擎开关实验",out+["","[交错实验的逐请求记录与计算结果](../evidence/prefix_switch.json)"])


def moves_table(before,after,span):
    old=before["prefix-live-wide"]["by_block"]
    key,=after.keys()
    new=after[key]["by_block"]
    baseline=before["w8a8"]["by_block"]
    rows=["同一张卡、同一输入的独立轨迹。各段为设备窗口内的事件之和，单位 ms。准备列包含标定、排序和 Q 重排，O 的输入编码在 Attention 外。","",
        "| 请求 | 阶段 | 旧准备 | 新准备 | 旧 O 编码 | 新 O 编码 | 旧 Attention | 新 Attention | 原生 Attention |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,x in new.items():
        a,b=old[k],x
        values=[v["ms"][m] for m in ("prepare","o_encode") for v in (a,b)]
        values+=[v["attention_ms"] for v in (a,b,baseline[k])]
        rows.append(f"| {span}K | {k} | "+" | ".join(f"{v:.2f}" for v in values)+" |")
    return section(f"{span}K 预填充的 Q 和 O 数据搬运（{LABELS[key]}）",rows)


def render():
    a=read("prefix_profile_live")
    b=read("prefix_profile_full")
    assert all(x["ctx"]==8192 for x in a.values()) and all(x["ctx"]==32768 for x in b.values())
    assert len({z["board"] for x in (a,b) for z in x.values()})==1
    out=["# P800 首块与长请求的时间分解","",
        "XProfiler 只用于定位。下表按无交叠的单设备事件分类，各独立请求取一条预热后的轨迹，单位为毫秒。未覆盖时间可能包含发射间隙、主机等待或其他未标记活动。外层事件不能直接给出主核内部各流水占用。正式加速比见[无追踪测量](RESULTS.md)。"]
    out+=switch(read("prefix_switch"))
    def exists(key):
        return (Path(__file__).resolve().parents[1]/"evidence"/(key+".json")).is_file()
    if exists("prefix_moves"):
        out+=switch(read("prefix_moves"))
    for span,prior,new in ((8,a,"prefix_profile_io"),(32,b,"prefix_profile_io_full"),
                           (8,a,"prefix_profile_local"),(32,b,"prefix_profile_local_full")):
        if exists(new):
            out+=moves_table(prior,read(new),span)
            out+=["",f"[{span}K 的新增记录](../evidence/{new}.json)"]
    chosen="prefix-live-wide"
    for name in ("io","local"):
        stem="prefix_profile_"+name
        if not (exists(stem) and exists(stem+"_full")):
            continue
        chosen="prefix-live-"+name
        for group,path in ((a,stem),(b,stem+"_full")):
            sample=read(path)[chosen]
            assert all(sample[field]==group["w8a8"][field] for field in ("board","ctx"))
            group[chosen]=sample
    for r in (a,b):
        out+=delta_table(r,chosen)+prefill(r)+layers(r,chosen)+decode(r)
    out+=["","[8K 轨迹汇总](../evidence/prefix_profile_live.json) · [32K 轨迹汇总](../evidence/prefix_profile_full.json) · [复跑说明](README.md)"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    target=Path(__file__).with_name("PROFILE.md")
    if p.parse_args().check:
        assert target.read_text(encoding="utf8")==render()
    else:
        target.write_bytes(render().encode())
