"""Same-device accuracy experiments independent of the timing cohort.

Never use one card as the numerator of another card's within-question
contrast. Replicate controls and report observed portability separately.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from decompose import aligned,load,run
from export import BINARIES
import dev_panel
from package_results import check_files
from tables import frame,effects,per_score

HERE=Path(__file__).resolve().parent
GROUPS=("a1","a2","aw")
PANEL="PILGVSWQ"
NATIVE="AhHKkB"


def read(p):
    return json.loads(p.read_bytes())


def check_cross(original,replica,arms):
    checks={}
    for arm in arms:
        ids=sorted(replica[arm])
        mismatches=dict(page=[],tokens=[],grade=[],aux=[])
        for i in ids:
            x=original[arm][i]
            y=replica[arm][i]
            assert all(x[k]==y[k] for k in ("input_sha256","task","slot"))
            for field,key in (("page","page"),("output_sha256","tokens"),
                              ("correct","grade"),("aux","aux")):
                if x[field]!=y[field]:
                    mismatches[key].append(i)
            if x["output_sha256"]==y["output_sha256"]:
                assert x["correct"]==y["correct"] and x["aux"]==y["aux"]
        checks[arm]=dict(matched=len(ids),differences=mismatches)
    return checks


def check_group(root,group,primary):
    folder=root/group
    check_files(folder)
    raw=read(folder/"runs.json")
    prior=read(root/"devices.json")
    assert prior["sha256"][group]==hashlib.sha256((folder/"runs.json").read_bytes()).hexdigest()
    assert raw["same_physical_device"]
    data=load(folder)
    native=group=="aw"
    arms=NATIVE if native else PANEL
    chosen=dev_panel.ids(group)
    full=list(range(384)) if native else read(HERE/f"subset{group[1]}.json")
    assert set(data)==set(arms) and len(raw["runs"])==len(arms)
    assert aligned(data,arms)[0]==sorted(chosen)
    assert Counter(data[arms[0]][i]["task"] for i in chosen)==dict(
        hotpot=len(chosen)//3,squad=len(chosen)//3,lookup=len(chosen)//3)
    factor=read(HERE/"evidence/materialized.json")
    for a in arms:
        ids=raw["runs"][group+a]["config"]["indices"]
        # Earlier completed controls can supply their strictly aligned subset.
        allowed=(chosen,full) if a in ("hH" if native else "PVQ") else (chosen,)
        assert ids in allowed and set(data[a])==set(ids)
        trials=raw["runs"][group+a]
        cfg=trials["config"]
        assert trials["graph"]=="FULL_DECODE_ONLY" and trials["vllm"]=="0.20.0"
        assert cfg["panel"]=="diagnostic" and cfg["arms"]==a
        assert cfg["dataset"]==dev_panel.read(dev_panel.BASE)["manifest"]
        assert trials["n"]==len(ids)==len(data[a]) and cfg["indices"]==ids
        assert len(trials["preheat"])==8 and cfg["pages"]
        assert not cfg["repeat"] and not cfg["rotate"]
        if native:
            assert trials["methods"]["dense_probe"]==(
                "CompressedTensorsLinearMethod" if a in "HB" else "UnquantizedLinearMethod")
            assert trials["methods"]["moe_probe"]==(
                "KunlunCompressedTensorsW8A8Int8MoEMethod" if a in "KkB" else "KunlunUnquantizedFusedMoEMethod")
            if a in "hk":
                assert all(trials["vendor_factor"][k]==v for k,v in factor.items())
        else:
            assert trials["audited_layers"]==48 and trials["binaries"]==BINARIES
            verified=trials["overwrites"]
            assert verified["decode_layers"]==0
            assert verified["layers"]=={str(j*8192):48 for j in range(1,5)}
            if a in "GILSW":
                selected=dict(G="qk",I="q",L="k",S="qv",W="kv")[a]
                assert verified["upstream"]==dict(replaced={ch:192 for ch in selected})
        for seq,idx in enumerate(ids):
            row=data[a][idx]
            assert row["run"]==group+a and int(row["seq"])==seq
            assert int(row["slot"])==idx%4==seq%4 and int(row["replays"])==127
            assert row["phase"]=="main"
            assert row["input_sha256"]==primary["A"][idx]["input_sha256"]
    return data


def summarize(root,diag):
    primary=load(diag)
    groups={g:check_group(root,g,primary) for g in GROUPS}
    queries=dev_panel.ids()
    merged,archive={},{}
    for arm in PANEL:
        left,right=[groups[g][arm] for g in GROUPS[:2]]
        assert not set(left)&set(right)
        archive[arm]={**left,**right}
        merged[arm]={i:archive[arm][i] for i in queries}
    assert aligned(merged,PANEL)[0]==sorted(queries)
    native={a:{i:groups["aw"][a][i] for i in queries} for a in NATIVE}
    assert aligned(native,NATIVE)[0]==sorted(queries)
    # Keep longer controls for the device check only, not for paired estimates.
    out=dict(panels=run(merged),native=run(native),
             bridge={**check_cross(primary,archive,"PVQ"),**check_cross(primary,groups["aw"],"AHKB")})
    # Both of these were already complete before we cut the budget.
    # Only this pair shares the same auxiliary card AND all 384 questions.
    h={k:groups["aw"][k] for k in "hH"}
    if len(h["h"])==len(h["H"])==384:
        assert aligned(h,"hH")[0]==list(range(384))
        out["prior_hH"]=run(h)["steps"]["hH"]
    return out,merged,native


def render(result,panels,native):
    lines=["# P800 辅助卡精度对照",
           "主实验与独立验收只采用原卡。辅助实验另用三张 P800，一进程一卡，"
           "所有效应均在同卡、同题、同物理页序内计算。同一批 48 题，每个任务 16 题。仅用于快速判断趋势，区间按题在任务内配对重采样。若两臂没有正误翻转，经验区间会退化为零，不能据此排除真实差异。"
           "保留逐请求原始计时供审计，并发阶段的时延不参与速度结论。",
           "## 跨卡复核",
           "使用所有已完成且主卡也跑过的同题对照。每列是相同输入下的不一致数。多种配置会重复包含同一道题。"
           "128 个 token 的摘要包括首个 EOS 后的填充生成。不同设备上的差异不进入组内效应计算。",
           frame(["组","对照数","页表","128 token 摘要","EM","辅助分"],
                 [[a,e["matched"],*[len(e["differences"][k]) for k in ("page","tokens","grade","aux")]]
                  for a,e in result["bridge"].items()]),
           "## 原生 QKV 投影的分步替换",
           "在同一张辅助卡上跑全套六种配置。A→h 与 K→k 使用 W8A8 的输入增益，"
           "将 INT8 权重乘逐通道尺度后转 BF16，投影使用 BF16。h→H 和 k→B 打开原生激活量化和整数投影。"
           "两步分别还包括 BF16 权重舍入，以及执行内核和写回数值的变化。",
           per_score(native,NATIVE)]
    fit=result["native"]
    table=[[a+" → "+b,*effects(fit["steps"][a+b])] for a,b in ("Ah","hH","Kk","kB")]
    for key,name in (("weights_gain_and_bf16_cast","表示和增益，两条件平均"),
                     ("activation_and_int8_implementation","激活和执行，两条件平均"),("combined","两步合并")):
        table.append([name,*effects(fit["qkv_recovery"][key])])
    header=["变化","宏平均差，百分点","95% 区间","Hotpot","SQuAD","检索"]
    lines.extend([frame(header,table),"## Prefill 的 Q、K、V 输入表示",
                  "两个互斥子集各 24 题，分别固定在一张辅助卡，题内八组对照完整。"
                  "统一采用厂商 BF16 Attention 和自研 Decode。按组合分别将 Q、K、V 替换为量化后恢复的输入。"
                  "矩阵乘仍为浮点，不能解读为实际整数 QK 的独立代价。P 保持三个原始输入，I、L、V 各只换 Q、K、V。G、S、W 分别换 QK、QV、KV。组号 Q 表示三者全换。",
                  per_score(panels,PANEL)])
    fit=result["panels"]["representations"]
    table=[]
    for tag in "qkv":
        for (a,b),item in fit["conditional"][tag].items():
            table.append([f"{tag.upper()}  {a} → {b}",*effects(item)])
        table.append([tag.upper()+" 六序平均",*effects(fit["permutation_average"][tag])])
    lines.extend([frame(header,table),
                  "六序平均仅分摊 P 到 Q 的变化。单项与联合替换的结果均应结合区间和正误翻转数判断。原生 QKV 投影、稳定 Softmax 及 P127 另见主实验。"])
    if "prior_hH" in result:
        row=result["prior_hH"]
        by=row["by_domain"]
        lines.extend(["## 此前已完成的同卡 h → H 对照",
            "收紧预算前，h、H 在同一块辅助卡上完成原 384 题。此处直接复用旧记录，包含上面 48 题，"
            "不增加独立证据数量。保持 O 投影和路由专家为 BF16，QKV 从已按权重尺度恢复的 BF16 "
            "切换到原生 W8A8。变化同时涉及输入激活定标、整数投影和结果写回。",
            frame(["任务","题数","h 答对","H 答对","由对转错","由错转对","变化，百分点","95% 区间"],
                  [[title,by[k]["n"],by[k]["left"],by[k]["right"],by[k]["lost"],by[k]["gained"],
                    f'{by[k]["change"]*100:+.2f}',
                    "～".join(f'{v*100:+.2f}' for v in by[k]["ci"])] for k,title in
                    (("hotpot","HotpotQA"),("squad","SQuAD"),("lookup","检索"))]),
            f'等权宏平均变化 {row["change"]*100:+.2f} 个百分点。检索只靠这一对不能区分激活编码和矩阵写回，也不能推广到已量化 O 与专家的条件。'])
    return "\n\n".join(lines)+"\n"


def package(src,diag,dest):
    assert not dest.exists()
    dest.mkdir(parents=True)
    proofs=read(src/"auxiliary_cards.json")
    assert proofs["distinct_cards"]==4 and proofs["all_tail_checks"]
    for g in GROUPS:
        assert proofs["sha256"][g]==hashlib.sha256((src/g/"export/runs.json").read_bytes()).hexdigest()
        shutil.copytree(src/g/"export",dest/g)
    shutil.copyfile(src/"auxiliary_cards.json",dest/"devices.json")
    result,q,h=summarize(dest,diag)
    (dest/"effects.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    report=dest.parents[1]/"AUXILIARY.md"
    with report.open("x",encoding="utf8",newline="\n") as f:
        f.write(render(result,q,h))


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","diagnostic","out"):
        p.add_argument(name,type=Path)
    opt=p.parse_args()
    package(opt.source,opt.diagnostic,opt.out)
