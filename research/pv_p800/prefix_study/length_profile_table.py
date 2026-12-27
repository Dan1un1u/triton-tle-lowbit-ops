"""Summarize XProfiler runs, independently from official stopwatch timings."""
import argparse
from pathlib import Path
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
    return section(f"{measured}K 独立请求的模块时间",out)


def prefill(rows):
    assert len({x["ctx"] for x in rows.values()})==1
    ctx=rows["w8a8"]["ctx"]//1024
    bl=["| 输入块 | 配置 | 定标、写页与检查 | 采样和准备 | 主核 | 风险检测 | 恢复与写出 | 回退 | Attention | 窗口总时长 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    abls=["| 输入块 | 配置 | Q 打包 | 分桶 | 保护检查 | 检查归并 | O 输入定标 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for i in range(ctx//8):
        for key in ("w8a8","prefix-live-pair","prefix-live-wide"):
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
            label=dict(sort="分桶",risk="保护检查",pack="Q 打包",all="全开对全关")[k]
            def fmt(q):
                if q not in s["medians_ms"]:
                    return "—"
                return f'{s["medians_ms"][q]:+.2f} ({s["faster_rounds"][q]})'
            out.append(f"| {int(n)//1024}K | {label} | "+" | ".join(fmt(q) for q in ("prefill","decode","wall","P1","P2","P3","P4"))+" |")
    return section("单引擎开关实验",out+["","[交错实验的逐请求记录与计算结果](../evidence/prefix_switch.json)"])


def render():
    a=read("prefix_profile_live")
    b=read("prefix_profile_full")
    assert all(x["ctx"]==8192 for x in a.values()) and all(x["ctx"]==32768 for x in b.values())
    assert len({z["board"] for x in (a,b) for z in x.values()})==1
    out=["# P800 首块与长请求的时间分解","",
        "XProfiler 只用于定位。下表按无交叠的单设备事件分类，各独立请求取一条预热后的轨迹，单位为毫秒。未覆盖时间可能包含发射间隙、主机等待或其他未标记活动。外层事件不能直接给出主核内部各流水占用。正式加速比见[无追踪测量](RESULTS.md)。"]
    out+=switch(read("prefix_switch"))
    for r in (a,b):
        out+=delta_table(r,"prefix-live-wide")+prefill(r)+decode(r)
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
