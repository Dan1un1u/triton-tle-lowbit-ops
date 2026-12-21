# 910C 混合 PV 的补充复跑

以下是实验方法。成绩的分母分别按输入请求、整份 Attention 输出和查表字段计算。执行顺序不影响各个脚本，但仓库外的新结果必须写进同一批次的独立目录。

## 依赖

先按[实机手册](RUNBOOK.md)准备变量和脚本，在[分层版](MIXED.md)的相同 32K 模型、板、归档二进制上分别运行 C8 和混合 PV。三页版与分层版的 16K 配套程序不同。变量 `middle` 对应六页及分层版的 16K 程序，`old_middle` 对应三页版。前两套实验使用 `middle`。下列命令沿用上述 Bash 会话。调用板前确认两个 die 都空闲。

```bash
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
long_inputs="$out/lb32"
data_short="$out/short_inputs"
run_short="$out/short_runner"
common=(--board "$board" --no-expand --rounds 0 --natural)
```

## 结构化输入

两套输入都从原项目已有的输入生成器构造。保持一条请求 32K 上下文、最多 128 步贪心生成用于解答，保存的图重放计数仍为每个 rank 127 次。

1. [周期性记录](record_inputs/format_stress.py)有 12 种行跨度和 8 种起始偏移，合计 96 条。这些请求只做数值压力测试，不打答题分。请求内的 288 份完整输出分别计算相对 L2。
2. [随机查表](record_inputs/recall.py)有 216 条，英文、中文、XML 各 72 条。每题含 8 个不重复的六位数，分别分布在 8 个 4K 区间。按给定顺序作答。只解析第一个结束标志前的文本。[评分函数](record_score.py)同时报告完整列表完全一致、位置正确的字段数、不限顺序命中的数字数。多返回一个六位数就不能算列表完全正确。各项分母分别是 216、1728 和 1728。95% 区间按整题配对抽样 10,000 次，一题内的八项一起抽取。

```bash
python3 -B stage_records.py "$out/record_runner"
docker run --rm --runtime=runc --pull=never --network none --ipc=private \
    -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$project/models/float:/models/float:ro" -v "$PWD:/src:ro" -v "$out:/out:rw" \
    -w /src --entrypoint /usr/bin/env "$image" python3 -B record_protocol.py /out/record_inputs
rv=()
rf=()
for file in "$out"/record_inputs/block*.json; do
    name=$(basename "$file")
    tag="rec_${name%.json}"
    if [[ "$name" != block00.json && "$name" != block01.json ]]; then
        run_case "float_$tag" "$out/record_runner/float_control.py" \
            "$out/record_inputs/manifest.json" --board "$board" --only "$name"
        rf+=("$(field PAIRED "float_$tag")/bf16.json")
    fi
    run_case "$tag" "$out/record_runner/mixed_depth.py" primary "$three" "$six" \
        --mid "$middle" "${common[@]}" --longbench "$file"
    rv+=("$(field PAIRED "$tag")/c8-result.json")
done
python3 -B record_audit.py --out "$out/record_results" --manifest "$out/record_inputs/manifest.json" \
    --pv "${rv[@]}" --bf16 "${rf[@]}"
```

### 结构化输入首轮结果

原 KV 初始化、两个 rank、相同输入逐层比较。周期性记录共 27,648 份，最大相对 L2 为 0.9009%，出现在行跨度 512 的尾块。查表题共 62,208 份，最大 0.5721%。合计 89,856 份均低于 1%，合并相对 L2 为 0.3840%。两个实现均保留原有异常块的处理。两者的回退位置没有差异。详见[逐题记录](diagnostics/records/study.json)和[各层比较](diagnostics/records/tensors.csv.gz)。

| 自由生成指标 | 原始 BF16 | 冻结 C8 | 分层 PV |
|---|---:|---:|---:|
| 英文完整正确，72 题 | 33 | 26 | 24 |
| 中文完整正确，72 题 | 35 | 29 | 32 |
| XML 完整正确，72 题 | 52 | 52 | 48 |
| 完整列表正确，216 题 | 120 | 107 | 104 |
| 按位置答对，1,728 项 | 1,455 | 1,423 | 1,410 |
| 不限顺序答对，1,728 项 | 1,465 | 1,438 | 1,420 |

分层 PV 较冻结 C8 多答对 15 题、少答对 18 题，完整答对率差 −1.39 个百分点，配对 95% 区间为 [−6.48, +3.70]。按位置的字段正确率差 −0.75 个百分点，区间为 [−2.78, +1.10]。相对 BF16，首轮完整答对率低 7.41 个百分点，区间 [−13.89, −0.93]。首轮显示从 BF16 到整个分层模型有可见差距，单独切换 PV 的影响较小，仍可能出现回答翻转。原生 W8A8 对照见 [NATIVE](NATIVE.md)。

## 把候选输出传给下一层

常规逐层对照让冻结路径继续驱动模型。为检查上游激活已经变化时是否仍能通过，在新的一次请求内，每层在相同输入上计算两份输出，完成误差和回退核验后，复制候选输出并检查逐位相同，让该输出驱动后续计算。所以逐层 L2 的分母依然是**这一次、这一层、同一份输入下的 C8**。这种测法能发现候选输入分布变化造成的新超线。它不能代替从第 0 层分别独立推理后比对答题分数。两条路线都要做。

按[短答案协议](SHORT_QA.md)准备输入与运行目录，用 [LongBench v2 对照](MIXED.md)的输入文件。每条复用 32K 模式并对两份实现各做三段 × 48 层 × 两个 rank 的检查。影子运行不计作性能样本。两次进程的激活可能有微小差异。相同问题的数值差不能简单归因为层间传播。

```bash
ql=()
qq=()
for kind in long short; do
    base=$PWD
    inputs=$long_inputs
    if [[ "$kind" == short ]]; then base=$run_short; inputs=$data_short; fi
    for file in "$inputs"/block*.json; do
        tag="forward_${kind}_$(basename "$file" .json)"
        run_case "$tag" "$base/propagate.py" primary "$three" "$six" --mid "$middle" \
            "${common[@]}" --longbench "$file"
        if [[ "$kind" == short ]]; then
            qq+=("$(field PAIRED "$tag")/c8-result.json")
        else
            ql+=("$(field PAIRED "$tag")/c8-result.json")
        fi
    done
done
python3 -B propagate_audit.py --root "$out/forward" --long "${ql[@]}" --short "${qq[@]}" \
    --long-ref "$out/mixed" --short-ref "$out/short_results/layerqa"
```

`--long-ref` 和 `--short-ref` 分别指向同批次冻结输出驱动的逐层表所在目录。使用仓库里已导出的证据复核时，运行 `python3 -B propagate_audit.py` 和 `python3 -B record_audit.py`。将捕获时的两种对照放在不同目录，避免把来自不同问题集的计数合在一起。

## 查表题调换顺序复测

最先完成的 54 道查表题里，分层 PV 按位答对的字段比 C8 少 18 个。其中两题分别少 8 个和 6 个，两题的候选答案都没解析出六位数。只看整条答对数时两者只差一题。为确认这种变化在重新启动、交换出场顺序后是否仍然存在，给原 216 题补一轮完整复测。这个决定在首批结果之后作出。保留首轮结果，不以两轮中更好的一轮替换，也不删掉没有六位数的回答。

复测用同一个评分器，逐题将先后次序反转。核对权重、图配置、请求和实际派发，两个 rank 各重放 127 次 Decode 图。第一轮已经检查全部层，第二轮只重复两次自由生成。以题为单位，先平均同一题两轮之差，再对 216 题重抽样 10,000 次。两轮只产生 216 个配对样本。字段位置和每行的八个答案始终一起抽取。

在本文件“结构化输入”一节的会话中，先完成首轮导出，再接着运行。

```bash
rr=()
for file in "$out"/record_inputs/block0{2,3,4,5}.json; do
    id="rev_$(basename "$file" .json)"
    run_case "$id" "$out/record_runner/mixed_depth.py" reverse "$three" "$six" --mid "$middle" \
        "${common[@]}" --longbench "$file"
    rr+=("$(field PAIRED "$id")/c8-result.json")
done
python3 -B record_repeat.py --folder "$out/record_results" --primary "${rv[@]:2}" --repeat "${rr[@]}"
```

已归档表使用 `python3 -B record_repeat.py` 复核。每个 `counts` 的两行分别为首次、复测，两列分别为 C8、分层 PV。

### 交换顺序后的结果

两轮逐题输入摘要相同。[反序复测证据](diagnostics/records/reverse.json)包括空答、解析失败和所有答题翻转。最后一批在首次等待设备时超时，没有启动模型，之后用相同参数整批重跑。

| 指标 | 首轮 C8 | 首轮分层 | 复测 C8 | 复测分层 | 两轮平均分层减 C8，百分点 | 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| 完整列表正确，216 题 | 107 | 104 | 108 | 107 | −0.93 | [−5.09, +3.24] |
| 按位置答对，1,728 项 | 1,423 | 1,410 | 1,414 | 1,409 | −0.52 | [−2.03, +0.78] |
| 不限顺序答对，1,728 项 | 1,438 | 1,420 | 1,442 | 1,430 | −0.87 | [−2.29, +0.41] |
| 未提取出六位数，216 题 | 19 | 22 | 20 | 20 | +0.69 | [−0.46, +2.08] |

同一实现两次的完整正确与否也经常翻转。C8 有 39 题翻转，分层有 41 题。按位置答对的差距从 13 项缩小到 5 项，未解析出数字的差距从 3 题缩小到 0。重启进程、交换顺序和原始校准波动都可能改变自由生成，不能把全部翻转归因给 PV。两轮平均的方向仍是轻微下降，区间允许持平，也允许有实际意义的损失。

## 让候选实际向下传播时的局部误差

在原标定下做[第二套逐层测量](diagnostics/forward/source.json)。每到一层，把同一份当前输入分别交给 C8 与候选，再让分层 PV 的实际输出进入下一层。这样可以检查模型真正使用候选时所遇到的输入分布。以下 L2 仍然比较同一层的同输入输出，不衡量两次独立生成最后的隐藏态差异。

| 数据 | 完整输出张量 | 合并相对 L2 | 最大单张量 L2 | 达到或超过 1% | 回退标记分歧数 |
|---|---:|---:|---:|---:|---:|
| [长文 387 题](diagnostics/forward/lb.csv.gz) | 111,456 | 0.3813% | 0.8981% | 0 | 0 |
| [短答 1,024 题](diagnostics/forward/qa.csv.gz) | 294,912 | 0.3525% | 0.6476% | 0 | 1 |

短答的唯一分歧在题目标识 `919dfcb69c06cbefe9f7`、rank 1、层 2、32K 尾块。两边均对两个块回退，候选对块 244 多回退一次。独立的 `forced_union_v1` 重算核对通过。分歧部分自身的相对差异为 4.03%，所在完整张量为 0.4367%。原始结果保留，不用额外重算的输出冲抵误差。

对照结果见[原标定分层版](MIXED.md)和[原短答](SHORT_QA.md)。开发集静态标定后的输出分布与此不同，应另查[静态表复核](STATIC_KV.md)和[四路对照](CALIBRATED.md)。
