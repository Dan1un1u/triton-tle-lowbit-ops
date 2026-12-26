"""Build a portable, offline research report from the verified release evidence."""
import argparse
from html import escape
import json
from pathlib import Path
from string import Template

from report_tables import NAMES,SCORES,point
from contract_suite import validate
from verify_stage import verify,check_summary

HERE=Path(__file__).parent
SPAN=("prefill_s","decode_s","wall_s")
POLICIES=("pv","guarded")


def table(header,rows):
    def line(items,tag):
        assert len(items)==len(header)
        return "".join(f"<{tag}>{escape(str(s))}</{tag}>" for s in items)
    data="".join(f'<tr class="{style}">{line(values,"td")}</tr>' for style,values in rows)
    return '<div class="evidence"><table><thead><tr>'+line(header,"th")+'</tr></thead><tbody>'+data+'</tbody></table></div>'


def sides(render):
    return "".join('<div class="'+arm+'">'+render(arm)+'</div>' for arm in POLICIES)


def probes(ticks):
    assert ticks["diagnostic_only"] and ticks["layer"]==47 and ticks["context"]==32768
    base,=[k for k in ticks["meta"] if not k.endswith(("clock","jointclock"))]
    joint,serial=base+"-jointclock",base+"-serial-clock"
    med=ticks["median_ms"]
    info=ticks["meta"][base]
    a,b=[ticks["meta"][k]["ticks_per_page"] for k in (joint,serial)]
    def value(x,key):
        return "—" if key not in x else f"{x[key]:.1f}"
    pieces=[("等 K 与预读尺度","wait_key"),
            ("并行计算区间（下五项）","qk_vwait_pv_scale_softmax_and_rebase"),
            ("QK 和排空","qk_including_drain"),("等 V","wait_value"),("PV 和排空","pv_including_drain"),
            ("分数定标","scale"),("Softmax 和分子修正","softmax_and_rebase"),
            ("P 转码与发布","pack_publish"),("归还 K 缓冲","release_key"),("归还 V 缓冲","release_v")]
    meta=table(["实机区间","时间 ms"],[
        ("",[name,f"{med[key]:.3f}"]) for name,key in (("标定","calibrate"),("K/V 暂存","stage"),
        ("历史核",base),("因果核、归并及恢复","causal_merge"),("量化输入就绪后连跑","combined"))])
    probe_table=table(["每页局部时钟","异步插桩 ticks","串行插桩 ticks"],
        [("",[name,value(a,key),value(b,key)]) for name,key in pieces])
    return ('<details><summary>拆开第 47 层尾块的等待、计算与编码</summary>'+
        f'<p>历史核每线程 {info["resources"][0]} 个寄存器，动态共享存储 {info["resources"][3]:,} 字节。'
        f'资源查询返回驻留块数 {info["occupancy"]}。以下为独立图重放中位数，各段不直接相加。</p>'+
        meta+f'<p>历史核从 {med[base]:.3f} ms 增至异步插桩的 {med[joint]:.3f} ms，串行插桩为 {med[serial]:.3f} ms。'
        '表内时钟说明局部开销，不能折算为原核的墙钟占比。横线表示该探针不分离此项。</p>'+
        probe_table+'</details>')


def report(stage,common,suite,routes,post,traces,primary,ticks,repeat=None):
    assert stage["requests"]==384 and stage["bootstrap_draws"]==20000
    times,pairs,scores=stage["timing"],stage["paired"],stage["quality"]
    def mean(arm,k="wall_s"):
        return times[arm][k]["mean"]
    def speed(arm):
        return pairs[arm+"_vs_bf16"]["speed"]["wall_s"]
    def top(arm):
        v=speed(arm)
        return (f'<div class="focus"><b>{v["ratio"]:.3f}×</b>'
              f'<span>配对 95% 区间 [{v["ci"][0]:.3f}, {v["ci"][1]:.3f}]</span>'
              f'<span>六个分片 {min(v["shard_ratios"]):.3f}–{max(v["shard_ratios"]):.3f}×</span></div>')
    bars=[]
    shorter=["官方 BF16","冻结 W8A8","新调度 FP16 PV","FP8 PV  ·  保护 7 层","FP8 PV  ·  保护 22 层"]
    for arm,name in zip(NAMES,shorter):
        bars.append(f'<div class="bar chart-{arm}"><span>{name}</span><span class="segs">')
        for key in SPAN[:2]:
            secs=mean(arm,key)
            bars.append(f'<span title="{secs:.5f} s" style="width:{secs/mean("bf16"):.4%}">{secs/mean(arm):.1%}</span>')
        bars.append(f'</span><span>{mean(arm):.4f} s</span><span>{mean("bf16")/mean(arm):.3f}×</span></div>')
    def attribution(arm):
        sched=mean("frozen")-mean("matched")
        pv=mean("matched")-mean(arm)
        return (f'<aside>每条请求比冻结 W8A8 平均少用 <strong>{(sched+pv)*1000:.1f} ms</strong>。'
                f'先只改调度和 Softmax 等共用逻辑，节省 {sched*1000:.1f} ms。再启用混合 PV，'
                f'额外节省 <strong>{pv*1000:.1f} ms</strong>，已计入标定、重排和保护开销。'
                f'Decode 较冻结版变化 {(mean(arm,"decode_s")-mean("frozen","decode_s"))*1000:+.2f} ms。</aside>')
    def stability(arm):
        v=pairs[arm+"_vs_bf16"]["wall_by_request"]
        return (f'<p class="minor">逐条用相同输入配对，最低 {v["minimum"]:.3f}×，'
                f'第 5 百分位 {v["p05"]:.3f}×。{v["above_150"]}/384 达到 1.5×，'
                f'{v["above_160"]}/384 达到 1.6×。</p>')
    def rerun(arm):
        changed=repeat["changes"]["all"]
        vs=repeat["paired"][arm+"_vs_repeat"]["quality"]
        aa=repeat["paired"]["repeat_vs_frozen"]["quality"]
        return ('<details><summary>冻结 W8A8 再跑一次，得分有多稳定</summary>'
                f'<p>第二批在同卡重启引擎，输入和配置不变。384 条中有 {changed["changed_token_sequences"]} 条'
                f'完整生成序列改变，{changed["changed_exact_scores"]} 条的 EM 判定改变。'
                '首次运行仍为主对照。下表以百分点给出差值和配对 95% 区间。</p>'+
                table(["比较","等权 EM","HotpotQA F1","SQuAD F1","字段命中率"],[
                    ("",[name,point(q["macro_em"]),point(q["hotpot"]["token_f1"]),
                         point(q["squad"]["token_f1"]),point(q["lookup"]["fields"])])
                    for name,q in [("复跑减首次",aa),("所选方案减复跑",vs)]])+'</details>')
    def time_rows(arm):
        rows=[("selected" if arm==k else "",[name,*[f"{mean(k,item):.5f}" for item in SPAN],
                  f'{times[k]["wall_s"]["p95"]:.5f}',f'{mean(k,"tpot_ms"):.3f}']) for k,name in NAMES.items()]
        return table(["实现","Prefill s","Decode s","整请求 s","P95 s","TPOT ms"],rows)
    def deltas(arm):
        rows=[]
        for a,b in (("frozen","matched"),("matched",arm),("frozen",arm)):
            v=pairs[b+"_vs_"+a]["speed"]
            lo,hi=v["wall_s"]["saved_ms_ci"]
            rows.append(("",[NAMES[a]+" → "+NAMES[b],*[f'{v[j]["saved_ms"]:+.2f}' for j in SPAN],f"[{lo:+.2f}, {hi:+.2f}]"]))
        return '<h3>每请求净节省，毫秒</h3>'+table(["变化","Prefill","Decode","整请求","整请求 95% 区间"],rows)
    def grading(arm):
        rows=[]
        for dom,key,label in SCORES:
            cells=[label]
            for k in ("bf16","frozen","matched",arm):
                v=scores[k][dom]
                s=v[key] if key else v
                cells.append(f"{100*s:.2f}"+(f' ({v["hits"]})' if key=="em" else ""))
            d=pairs[arm+"_vs_frozen"]["quality"][dom]
            cells.append(point(d if key in (None,"em") else d[key]))
            rows.append(("selected" if not key else "",cells))
        primary_scores=table(["得分（命中数）","BF16","冻结","新调度 FP16 PV","混合","混合 − 冻结及 95% 区间"],rows)
        contrast=[]
        for dom,key,label in SCORES:
            d=pairs[arm+"_vs_matched"]["quality"][dom]
            contrast.append(("",[label,point(d if key in (None,"em") else d[key])]))
        return (primary_scores+'<details><summary>保留相同调度，单看混合 PV 开关的得分变化</summary>'+
                table(["指标","混合 − 新调度 FP16 PV，百分点和 95% 区间"],contrast)+
                '<p class="minor">每项独立计算区间，未对多指标比较作校正。各组重新生成，配对单位为同一输入。</p></details>')
    worst=validate(suite)
    contract=(f'独立 PyTorch 参考复算 22 组输出，每组包含全部 32 个查询头。按实际的同精度、同舍入和保护策略，'
              f'最大相对 L2 为 <strong>{worst:.5%}</strong>。下表另测改变算法带来的偏差。')
    def compare(arm):
        data=common[arm]
        rows=[]
        for name,x in [("新调度 FP16 PV 对冻结",common["matched"]),("混合对冻结",data),
                       ("混合对新调度 FP16 PV",data["versus_matched"])]:
            t=x["all"]
            w=t["peak"]
            rows.append(("selected" if x is data else "",[name,f'{t["global_l2"]:.3%}',f'{t["p95"]:.3%}',
                f'{w["l2"]:.3%}',f'{w["layer"]} / {w["context"]//1024}K',str(t["at_least_one_percent"])]))
        return table(["逐层比较","合并 L2","P95","最大值","峰值层 / KV","≥1% 的点数"],rows)
    def layers(arm):
        stats=common[arm]
        rows=[]
        for k,summary in sorted(stats["by_layer"].items(),key=lambda t:-t[1]["peak"]["l2"]):
            worst=summary["peak"]
            variant="FP16" if int(k) in stats["protected"] else "混合"
            rows.append(("warn" if worst["l2"]>=.01 else "",[k,variant,f'{summary["global_l2"]:.3%}',
                    f'{worst["l2"]:.3%}',f'{worst["context"]//1024}K',summary["at_least_one_percent"]]))
        return ('<details><summary>各层相对冻结 W8A8 的偏差，按峰值降序</summary>'+
            table(["层","后三块 PV","合并 L2","峰值","峰值总 KV","≥1% 的点数"],rows)+'</details>')
    med=routes["median_ms"]
    ops=table(["路径","耗时 ms","相对该路径的混合版加速比"],
        [("selected" if key=="pv" else "",[name,f"{med[key]:.3f}",f'{med[key]/med["pv"]:.3f}×' if not key.startswith("pv") else "—"])
         for key,name in [("fp16_paged","厂商分页 FP16"),("fp16_paged_no_meta","厂商分页 FP16，不传调度信息"),("bf16_paged","厂商分页 BF16"),
            ("fp16_gather","收集后连续 FP16"),("bf16_gather","收集后连续 BF16"),
            ("pv","混合历史段，含标定"),("pv_reuse","混合历史段，复用已有标定")]])
    def projections(arm):
        rows=[]
        for r in post["measurements"]:
            t=r["median_ms"]
            low=r["layer"] not in common[arm]["protected"]
            key="candidate" if low else "matched"
            rows.append(("",[r["layer"],str(r["context"]//1024)+"K","混合" if low else "FP16",
                 *[f"{t[k]:.3f}" for k in ("mate_fp16","frozen","matched","candidate")],
                 f'{t["mate_fp16"]/t[key]:.3f}×']))
        return table(["层","KV","当前 PV","厂商 FP16","冻结","新浮点","混合","当前相对厂商"],rows)
    def per_chunk(arm):
        trace=traces[arm]
        assert trace["diagnostic_only"] and trace["protected"]==common[arm]["protected"]
        rows=[]
        for c,items in trace["per_chunk"].items():
            def series(*names):
                return f'{sum(items[n]["total_ms"] for n in names if n in items):.2f}'
            rows.append(("",[str(int(c)//1024)+"K",series("write"),series("calibrate_pages","calibrate_reduce"),
                series("pack_pv","pack_matched"),series("history_pv"),series("history_matched"),series("tail_pv","tail_matched")]))
        return ('<details><summary>查看独立的设备跟踪，单位为毫秒</summary>'+
           table(["总 KV","写页","标定","暂存","FP8 历史","FP16 历史","因果与归并"],rows)+
           '<p class="minor">每块累计 48 层。设备核可并行，且采样有扰动。此表不计入整模时延。</p></details>')
    html=Template((HERE/"report.html.in").read_text(encoding="utf-8"))
    return html.substitute(pv_selected="checked" if primary=="pv" else "",
        guarded_selected="checked" if primary=="guarded" else "",
        headlines=sides(top),bars="".join(bars),attribution=sides(attribution),
        latency=sides(time_rows),paired=sides(deltas),quality=sides(grading),
        stability=sides(stability),rerun=sides(rerun) if repeat else "",
        contract=contract,agreement=sides(compare),layer_detail=sides(layers),
        operators=ops,projections=sides(projections),trace=sides(per_chunk)+probes(ticks))


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--primary",choices=POLICIES,required=True)
    opts=p.parse_args()
    root=HERE/"evidence"
    verify(root,26)
    def data(file):
        return json.loads((root/(file+".json")).read_bytes())
    opts.out.write_bytes(report(check_summary(root),data("common26"),data("suite26/reference-suite"),
        data("routes26reuse"),data("raw26"),dict(pv=data("mdl26-trace"),
        guarded=data("mdlguard26-trace")),opts.primary,data("ticks26"),
        data("stability26") if (root/"stability26.json").is_file() else None).encode())
