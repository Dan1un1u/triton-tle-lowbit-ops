"""Standalone Chinese review sheet. Offline, no external scripts or assets."""
import argparse
from html import escape
from pathlib import Path
import re
from string import Template

from report44 import ARM,SCORE,TIME,ci,load

ROOT=Path(__file__).resolve().parent
PAIRS=(
    ("交接 · 官方 BF16","close85","bf16","candidate","本次四组独立启动。15 个动态库在空目录重建，整模用同卡单测验证过的文件。"),
    ("交接 · 冻结 W8A8","close85","frozen","candidate","冻结自研 W8A8 是本次质量主对照，沿用原 INT8 缓存和 Decode。"),
    ("交接 · FP16 回退","close85","matched","candidate","回退引擎没有挂载 FP8 库。此差值同时包含 FP8 与三缓冲的贡献。"),
    ("补充 · 另卡复现","pair85","bf16","candidate","只列该卡完整结束的两组。其后冻结版两次中断，均整组排除。"),
    ("官方 BF16","stage44","bf16","candidate","主批。官方整模独立启动，研究版使用原三层保护。"),
    ("冻结 W8A8","stage44","frozen","candidate","基线采用冻结自研 W8A8 和浮点 PV。两路完整引擎各自运行。"),
    ("起点 R30","stage44","previous","candidate","三路同进程轮换中的两臂。两者都是 FP8，差值包含写页、预取和 Softmax 等实现改进。"),
    ("相同写页器","stage44","matched","candidate","FP16 双缓冲对 R44，包含精度变化和增加一级预取的净效果。"),
    ("单独换 FP8","cross44","matched","double","两臂均为双缓冲，统一写页器、QK、预取和物理页。包括编码、保护及还原开销。"),
    ("换卡复核 FP8","same78","matched","double","保持相同双缓冲和量化合同，在另一张卡上完整重做格式对照。"),
    ("加深缓冲","cross44","double","candidate","两臂均为 FP8。只调整历史核的缓冲级数，尾核相同。"),
    ("另一张卡","cross44","bf16","candidate","同一套主批题目在另一张物理卡上验证。使用该卡自己的官方基线。"),
    ("留出集","extra44","bf16","candidate","锁定的 832 条补充任务。题型占比与主批不同，按该卡上的实际均值计算。"),
    ("独立启动","solo77","bf16","candidate","三套引擎只运行本配置，使用个人目录重新编译的库。复查不切换候选时的收益。"),
    ("R30 复验","origin70","previous","candidate","同卡同进程，补充 832 条任务。每种顺序各 416 对，未开启逐步事件。"),
    ("可选 R51","hold64","r44","budget","只改 V 的幅值标定。对照 R44 使用同一套矩阵核、同样三层保护和同一写页器。"),
)
LABELS={"prefill":"Prefill","decode":"Decode","wall":"整请求"}


def table(columns,rows,selected=-1):
    title="".join(f"<th scope='col'>{escape(v)}</th>" for v in columns)
    lines=[]
    for i,r in enumerate(rows):
        assert len(columns)==len(r)
        kind=" class='emph'" if i==selected else ""
        values="".join("<td>"+escape(str(v))+"</td>" for v in r)
        lines.append("<tr"+kind+">"+values+"</tr>")
    return ('<div class="box"><table><thead><tr>'+title+"</tr></thead><tbody>"+
            "".join(lines)+"</tbody></table></div>")


def tiles(main):
    assert main["n"]==384 and set(main["arms"])=={"bf16","candidate","matched","frozen"}
    card,={m["gpu"] for m in main["metadata"].values()}
    relative=main["comparisons"]["candidate vs bf16"]
    main_ms=main["arms"]["candidate"]["ms"]
    savings=load("cross44-summary")["comparisons"]["double vs matched"]["saved_ms"]
    parts=[
        ("整请求相对官方 BF16",f'{relative["speedup"]["mean"][2]:.3f}×',
         f'交接复跑 · {card} 号卡 · {relative["wins"][2]}/384 条快于官方 BF16'),
        ("32K Prefill",f'{main_ms["prefill"]["mean"]/1000:.3f} s',
         f'整请求 {main_ms["wall"]["mean"]/1000:.3f} s，含 127 次 Decode 重放'),
        ("固定调度后 FP8 单独净省",f'{savings["mean"][2]:.2f} ms',
         "另一次同卡双缓冲对照，384 对均更快")]
    return "".join(f"<div><span>{title}</span><b>{num}</b><small>{note}</small></div>"
                   for title,num,note in parts)


def task_speeds():
    rows=[]
    labels={"hotpot":"HotpotQA","squad":"SQuAD","lookup":"多字段检索"}
    for run in load("stability75")["domains"].values():
        for k,z in run["tasks"].items():
            rows.append([run["board"],labels[k],z["n"],ci(z["speed"],2,4),f'{z["min"]:.3f}',
                       z["over170"],z["over175"],f'{z["max_prefill_ms"]:.1f}'])
    return table(["卡","任务","题数","平均加速 ×","逐条最小 ×","≥1.70×","≥1.75×","最长 Prefill ms"],rows)


def study(source):
    if source=="close85":
        return load("handoff86/close85")["results"]
    if source=="pair85":
        return load("handoff85/pair85")["results"]
    return load(source+"-summary")


def pair(source,control,test,note):
    z=study(source)
    board,={v["gpu"] for v in z["metadata"].values()}
    rel=z["comparisons"][test+" vs "+control]
    arms=z["arms"]
    t,c=(arms[k]["ms"] for k in (test,control))
    x=max(r["wall"]["mean"] for r in (t,c))
    bars=[]
    for name in (control,test):
        measures=arms[name]["ms"]
        end=measures["wall"]["mean"]
        a,b=[100*measures[k]["mean"]/end for k in ("prefill","decode")]
        assert a+b<=100.01
        bars.append(f'<div class="line"><span>{ARM[name]}</span><div class="track">'
                    f'<div class="stack" style="width:{100*end/x:.4f}%">'
                    f'<span style="width:{a:.4f}%">{a:.1f}%</span><span style="width:{b:.4f}%">{b:.1f}%</span>'
                    f'</div></div><strong>{end:,.2f} ms</strong></div>')
    rows=[[LABELS[k],ci(c[k]),ci(t[k]),ci(rel["saved_ms"],j),ci(rel["speedup"],j,4)]
          for j,k in enumerate(TIME)]
    tab=table(["阶段",ARM[control]+" ms",ARM[test]+" ms","净省 ms","加速比 ×"],rows,2)
    return (f'<p>{board} 号卡 · {z["n"]} 对 · {note}</p>'
            f'<div class="totals"><b>{rel["speedup"]["mean"][2]:.4f}×</b>'
            f'<span>整请求净省 {rel["saved_ms"]["mean"][2]:,.2f} ms</span>'
            f'<small>{rel["wins"][2]}/{z["n"]} 对更快</small></div>'
            '<figure><div class="legend"><span><i></i>Prefill</span><span><i></i>Decode</span>'
            '<span><i></i>框架其余开销</span></div>'+"".join(bars)+"</figure>"+tab)


def speed_ops():
    report=load("layerstat68")
    rows=[]
    for key,v in {**report["by_context"],"all":report["all"]}.items():
        ms=v["sum_ms"]
        name="四块合计" if key=="all" else str(int(key)//1024)+"K"
        rows.append([name,*[f"{ms[k]:,.2f}" for k in ("fp16_gather","matched","r44","r44_cold")],
                     ci(v["vs_gather"]["r44"],p=3),f'{v["r44_fast_count"]}/{v["calls"]}'])
    z=load("pairedop71")
    single=z["recalibrate"]["fp16_gather"]
    return ('<p class="muted">3 号卡 · 固定一条提示，每个单元格为 48 层的各层中位数之和，单位 ms。'
            '每次 8K 新查询。从 Norm 和 RoPE 后的输入就绪起计，包含本次写页、暂存、标定和输出。'
            '厂商连续路径另外计入完整收页，低比特路径计入补偿舍入。</p>'+
            table(["总 KV","MATE FP16","匹配 FP16 PV","R44","R44 每块重标","相对 MATE ×","逐层 ≥1.2×"],rows,4)+
            f'<p class="explain"><strong>独立尾块复核</strong>　6 号卡第 47 层从头标定，108 次交替图重放。'
            f'收页连续 FP16 为 {z["ms"]["fp16_gather"]["mean"]:.3f} ms，'
            f'R44 为 {z["ms"]["pv"]["mean"]:.3f} ms，提速 {ci(single["speed"],p=3)}×。</p>'
            '<p class="muted">R44 在 16K 首次计算标定，24K 和 32K 复用。加速比以 MATE 收页连续路径为分子。'
            '最后一列逐层选较快的分页或收页连续路径作基准。第一块和三层保护均为浮点 PV。'
            '独立测量的和不能当作模型墙钟。</p>')


def checks():
    peak=max(r["reference"]["pytorch_l2"] for r in load("alltest44")["cases"])
    tab=[["同合同 PyTorch 复算","192","—",f"{100*peak:.5f}%","0"]]
    for title,g in (("与同调度浮点 PV 比，仅混合层块",load("joint56")["active"]["r44_vs_matched"]),
                    ("与冻结浮点 PV 比，主批",load("chain44all")["summary"]["all"]),
                    ("与冻结浮点 PV 比，留出集",load("chain-extra44")["summary"]["all"])):
        tab.append([title,f'{g["n"]:,}',f'{100*g["global_l2"]:.5f}%',f'{100*g["peak"]["l2"]:.5f}%',
                    g["at_least_one_percent"]])
    return ('<p class="muted">第一行验证同精度、同量化、同舍入和同保护策略。后三行固定同一层的上游状态，衡量变更算法的影响。</p>'+
            table(["相对 L2 的比较口径","层块数","合并 L2","最大 L2","≥1% 的层块"],tab)+
            '<div class="note">主批编号 212 的第 16 层在 16K 和 24K 各有一次算法误差超出 1%。'
            '未保留首次异常的原始张量，30 次复查未再观察到。两个原始记录均保留。</div>')


def task(source):
    z=study(source)
    rows=[]
    for k,label in SCORE.items():
        if k=="domain_macro_EM":
            continue
        rows.append([label,z["groups"][k.split("_")[0]],
                     *[ci(z["arms"][a]["quality"][k]) for a in ("frozen","candidate")],
                     ci(z["comparisons"]["candidate vs frozen"]["quality_delta_pp"][k])])
    return rows


def fresh():
    z=load("fresh57")["stats"]["fresh"]
    return [[name,z["n"],ci(z["arms"]["frozen"][k]),ci(z["arms"]["candidate"][k]),
             ci(z["delta_pp"]["candidate vs frozen"][k])] for name,k in (("检索全对","exact"),("字段命中","field"))]


def by_domain():
    z=load("domains72")
    rows=[]
    for k,label in (("hotpot","HotpotQA"),("squad","SQuAD"),("lookup","检索")):
        a=z[k]
        for j,tag in enumerate(("全对","字段命中") if k=="lookup" else ("EM","F1")):
            rows.append([label+" "+tag,a["n"],ci(a["arms"]["frozen"],j),ci(a["arms"]["candidate"],j),
                         ci(a["changes"]["candidate vs frozen"]["delta_pp"],j)])
    return rows


def bracket():
    z=load("isolate82")
    names=(("before","首次 R30"),("candidate","R44"),("after","末次 R30"))
    rows=[[name,*[ci(z["arms"][key],i,3) for i in range(3)]] for key,name in names]
    rows.append(["R44 减前后两次 R30 均值",*[ci(z["diff_to_bracket"],i,3) for i in range(3)]])
    return table(["单独启动","Prefill ms","Decode ms","整请求 ms"],rows,3)


def alternatives():
    z=load("held79")
    labels={"hotpot":"HotpotQA","squad":"SQuAD","lookup":"检索"}
    rows=[]
    def row(key,n,s,i=None):
        scores=[s["arms"][arm]["mean"] for arm in ("frozen","r44","budget")]
        values=[format(k if i is None else k[i],".2f") for k in scores]
        return [key,n,*values,ci(s["delta"]["budget vs frozen"],i),ci(s["delta"]["budget vs r44"],i)]
    for k in labels:
        s=z["domains"][k]
        for i,label in enumerate(("全对","字段命中") if k=="lookup" else ("EM","F1")):
            rows.append(row(labels[k]+" "+label,s["n"],s,i))
    rows.append(row("三任务宏 EM",z["n"],z["macro"]))
    return table(["指标","题数","冻结 %","R44 %","R51 %","R51 减冻结，百分点","R51 减 R44，百分点"],rows,6)


def options(controls,name,legend,items):
    select=[]
    body=[]
    for i,(title,html) in enumerate(items):
        key=name+str(i)
        state=" checked" if not i else ""
        select.append(f'<label><input type="radio" name="{name}" id="{key}"{state}>{title}</label>')
        controls.append(f'#{name}:has(#{key}:checked) article:not(.{key})'+"{display:none}")
        body.append(f'<article class="{key}" aria-label="{title}">{html}</article>')
    return ('<fieldset><legend class="sr">'+legend+'</legend>'+"".join(select)+"</fieldset>"+"".join(body))


def document(rev):
    assert __debug__ and (re.fullmatch(r"[a-f0-9]{40}",rev) or rev=="research/pv-quant-s5000")
    choices=[]
    timing=options(choices,"engine","整模对照组",[(name,pair(*values)) for name,*values in PAIRS])
    table_arms=["指标","题数","冻结 W8A8 %","R44 %","分差，百分点"]
    rows=[
        ("交接复跑 384 条","3 号卡。四个引擎各自自然生成。下列分差均相对该轮冻结版。同题复跑不会增加独立题数。",task("close85")),
        ("主批 384 条","5 号卡，使用正式速度组的自然生成答案。",task("stage44")),
        ("留出 832 条","6 号卡。此批的检索全对由 61 题降至 51 题，差值不可忽略。",task("extra44")),
        ("检索新题 768 条","4 号卡。这批种子在运行前锁定，用于复核留出集检索差距。",fresh()),
        ("分任务去重","共 1,984 道不同题。问答采用前两批，检索采用 4 号卡的固定三路复查和新题。含开发题，仅作描述。",by_domain())]
    scores=options(choices,"scores","精度对照组",[(k,"<p>"+note+"</p>"+table(table_arms,r))for k,note,r in rows])
    story="""<ul>
    <li><strong>配对预取。</strong> 同时搬入当前块的 K 和前一块的 V。先后发出 INT8 QK 和历史 FP8 PV，先等 QK，趁 PV 在途处理下一组浮点指数。</li>
    <li><strong>只在历史段更换格式。</strong> 物理缓存仍是逐 token、逐头 INT8。V 使用首段估计的逐通道中心与尺度，暂存为 E4M3。P 在片上编码为 E4M3，保留 FP32 分母和累加，最后恢复通道尺度、中心，输出 BF16。</li>
    <li><strong>保护有明确边界。</strong> 第一块、第 4、14、45 层、逻辑首页和因果尾部保留浮点 PV。192 个层块有 135 个用到 FP8。按每个查询能看到的键数计算，有效 PV 乘加中 86.52% 由 FP8 完成。Decode 沿用原合同。</li>
    <li><strong>测量关键路径。</strong> 矩阵加压实验测得约 2.02 倍边际吞吐。同样双缓冲时，代表输入的历史核实际快约 1.285 倍。暂存、历史和尾核合计显存读写只少约 4.79%。不要按峰值推算整模收益。</li>
    </ul><p class="muted">正式速度取每组单卡均值之比，关闭 profiler 与前缀复用。BF16 保持官方 vLLM-MUSA 环境。
    量化对照用冻结自研 W8A8。独立进程间的设备状态可能不同，配对区间只描述该批样本内的不确定性。</p>"""
    base=f"https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/{rev}/research/s5000_pv/"
    refs="".join(f'<a href="{base}{name}.md" rel="noreferrer">{label}</a>' for name,label in
        (("CLOSEOUT85","本次交接复跑"),("RESULT_R44","研究结论"),("STAGE_R44","数据与区间"),("TECHNICAL_R44","技术分析"),
         ("HANDOFF_R44","复跑与接续"),("LOG","实验日志")))
    template=Template((ROOT/"brief44.html.in").read_text(encoding="utf8"))
    return template.substitute(toggles="\n ".join(choices),tiles=tiles(study("close85")),
              series=timing,stability=task_speeds(),scores=scores,checks=checks(),story=story,ops=speed_ops(),
              alternatives=alternatives(),bracket=bracket(),
              rev=rev[:10] if len(rev)==40 else "分支链接",refs=refs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--rev",default="research/pv-quant-s5000")
    a=p.parse_args()
    text=document(a.rev)
    assert text.count("<article ")==len(PAIRS)+5 and text.count("<table>")==len(PAIRS)+10 and "<script" not in text
    a.output.write_bytes(text.encode())
