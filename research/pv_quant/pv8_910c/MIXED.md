# 按层分配 P 的余量字节

三页版在一份 32K 尾块输出上超过 1%，六页版扩大了保护范围，固定输入 Prefill 的净省时间从约 123 ms 降到约 100 ms。此处测试能否只给偏差较大的层增加三页余量计算。

对 32K 输入，分层方案在保留 1% 逐份检查的同时，比固定六页再省约 18 ms Prefill。两次四路对照中，相对 C8 的整请求加速均为 1.046×。原始 BF16 的整请求对照为 1.402× 至 1.416×。现有长文答题均值略低，尚不能确认下游持平。

## 选择哪些层

用一篇不参与下游计分的开发长文，比较三页版和冻结 C8 的完整输出。对每个长度、每层取两个 TP rank 中较大的相对 L2。若达到 0.5%，两个 rank 都用六页，其余位置用三页。阈值与名单在分层方案的第一次实机对照前固定。运行时只查总 KV 长度和层号，不读取问题内容、模型得分或实时误差。固定长度、固定模型和相同校准是结论的适用条件。

16K 所有层均为三页。24K 在 48 层里选择 9 层，32K 选择 15 层。第一段 8K、V 缓存格式、Decode 和 SwiGLU 保持原样。六页主核的掩码偏移为 24 MiB，长段三页用 12 MiB。派发按二进制绑定原有布局。参数见 [plan.json](diagnostics/mixed/plan.json)，校准表见 [cases.csv](diagnostics/articles/cases.csv)。

## 同一个模型请求的核对

| 总 KV | 复用三页 / 六页的份数 | C8 回放（ms）| 分层回放（ms）| 比值 | 对 C8 最大 L2 | 对 PyTorch 最大 L2 |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 96 / 0 | 4.543 | 4.123 | 1.102× | 0.4772% | 0.1265% |
| 24K | 78 / 18 | 7.073 | 6.227 | 1.136× | 0.5337% | 0.1239% |
| 32K | 66 / 30 | 9.713 | 8.294 | 1.171× | 0.5546% | 0.1241% |

每个长度覆盖 48 层与 2 个 rank。以上是 96 份逐层图回放各自时延的中位数。输入为已写好的缓存，计入 V 准备、Attention 和回退，不含前面的 KV 量化写页。独立回放会重做完整 V 准备，整模中 24K 和 32K 复用，因此不可把各行乘以层数后推算整模。验收中的完整写页边界另见 [五路对照](README.md)。

48 层在三段共 288 份候选输出与实际派发版本回放逐位一致。每条路径各查验 4,831,838,208 个元素。每个候选重放的派发表见 [dispatch.csv](diagnostics/mixed/dispatch.csv)，独立 PyTorch 重算见 [layers.csv](diagnostics/mixed/layers.csv)。

## 冻结 C8 和三种候选在同一引擎的直接比较

使用冻结的 32K 输入、128 步输出轨迹、单板双 die、TP=2。Attention 内部每块处理 8K 个新 query。整模使用 vLLM 的 FULL_DECODE_ONLY，两个 rank 在三段长 Prefill 各命中 48 层，每请求各重放 127 次 Decode 图。SwiGLU 同用 pipe8，Decode 同用 arg_cache。每次启动先分别验证四种实现，再各预热两次、正式各跑 16 次。每四轮内，每种实现都出现在四个位置上，且各跟随另外三种实现一次。

以下为四路轮换的第二次完整测量。原始 BF16 单独在同板前后各测 16 次，合并后取中位数。BF16 使用其原有浮点入口。新旧 W8A8 在同一进程对比，所有时延单位为 ms。三页版的全量长文测试有一份未通过 1%，只作速度对照。

| 实现 | Prefill | Decode | 整请求 | Prefill 对 C8 | 整请求对 C8 | 整请求对 BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 BF16 | 2101.75 | 1563.09 | 3668.88 | — | — | 1.000× |
| 冻结 W8A8 C8 | 1715.79 | 1018.51 | 2737.27 | 1.000× | 1.000× | 1.340× |
| 三页 | 1590.90 | 1020.04 | 2613.69 | 1.079× | 1.047× | 1.404× |
| 长段六页 | 1614.63 | 1016.53 | 2634.11 | 1.063× | 1.039× | 1.393× |
| 按层切换 | 1597.05 | 1016.78 | 2617.10 | 1.074× | 1.046× | 1.402× |

以下按同轮两次测量之差取中位数，并以一整轮为单位有放回抽样 5,000 次。正值代表分层版更快。净省和区间单位均为 ms。

| 完整测量 | 分层版相对 | 阶段 | 配对净省 | 95% 区间 | 更快轮数 |
|---|---|---|---:|---:|---:|
| 1 | C8 | Prefill | 118.56 | [118.38, 119.18] | 16/16 |
| 1 | C8 | Decode | 0.85 | [-6.82, 6.95] | 9/16 |
| 1 | C8 | 整请求 | 119.12 | [111.96, 125.23] | 16/16 |
| 1 | 长段六页 | Prefill | 17.71 | [16.99, 18.31] | 16/16 |
| 1 | 长段六页 | Decode | -0.21 | [-6.61, 13.15] | 8/16 |
| 1 | 长段六页 | 整请求 | 18.00 | [10.78, 31.70] | 13/16 |
| 2 | C8 | Prefill | 118.63 | [118.14, 119.34] | 16/16 |
| 2 | C8 | Decode | -5.49 | [-14.20, 10.08] | 7/16 |
| 2 | C8 | 整请求 | 112.48 | [103.43, 130.00] | 16/16 |
| 2 | 长段六页 | Prefill | 17.59 | [17.16, 18.04] | 16/16 |
| 2 | 长段六页 | Decode | -3.70 | [-13.82, 10.73] | 7/16 |
| 2 | 长段六页 | 整请求 | 14.14 | [3.39, 27.87] | 12/16 |

用各实现 Prefill 中位时间计算，两次测量中分层版分别追回了扩大保护范围所损失时间的 75.1%、74.1%。两次都超过预定的一半。Decode 配对区间跨过零。以第二次原始 BF16 整请求的中位数为基准，1.5× 要求耗时不超过 2445.92 ms，分层版还需省 171.17 ms。

第一次两个原生进程都在四路测量前启动并结束。第二次两个原生进程分别在四路测量前后运行。依据是进程对应的工作日志创建和最后写入时间。由此选择第二次作为主表，保留两次的完整记录。详见[第一次](diagnostics/four/first_complete.json)、[第二次](diagnostics/four/timing.json)及[校验脚本](policy_audit.py)。

### 检查中途停下的那一次

在两次完整测量之间，另一次四路进程在冻结 C8 的第 47 层、rank 0、12 行 SwiGLU 抽查中中断。相对常规参考的 L2 为 1.1208%，按 Fixpipe 先写 FP16 的顺序重算为 1.0018%。两种算法的容差仍为 1%。当时已完成独立的 PV 输入检查，尚未开始四种实现的预热和计时，正式样本为零。这个记录与后文两路实验中 rank 1 的中断是两起事件。

第二次完整测量仅在计时外增加 CPU 统计输出，保留原始核、断言、输入与采样行。按设备收到的 Gate/Up 值，用 PyTorch 重新计算 SwiGLU 和逐行定标。第 47 层共 4 种实现 × 2 个 rank，每份 262,144 行，恢复值全量 L2 为 0.4248% 至 0.6182%。若只替换量化码并沿用 CPU 尺度，L2 为 0.3862% 至 0.6031%。保持设备码不变、只替换尺度，差异为 0.1805% 至 0.1886%。这两项可能相关，不能相加。各元素的 INT8 码差最多为 1。

按物理顺序分成 21,845 组互不重叠的 12 行，末尾 4 行只计入整份结果。每份有 2 至 70 组达到或超过 1%，最高 1.2173%。原始抽查取专家边界附近及首尾共 12 行，按 Fixpipe 次序重算本次均通过，范围 0.2712% 至 0.8210%。两类 12 行并非同一集合。小样本误差会变大，先前失败的原始码已无法比对，具体原因未定。不能用本轮成功覆盖历史中断，也不能把它归给 PV。详见[两次检查与细分统计](diagnostics/four/gate.json)和[计算脚本](policy_detail.py)。

## 另两套只有 C8 和分层版的计时

| 运行 | 阶段 | C8（ms） | 分层（ms） | 比值 | 中位净省（ms） | 95% 区间（ms） | 胜出 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 固定生成 B | Prefill | 1716.78 | 1597.42 | 1.075× | 119.45 | [117.98, 119.72] | 16/16 |
| 固定生成 B | Decode | 1236.51 | 1229.35 | 1.006× | -0.11 | [-29.43, 14.77] | 8/16 |
| 固定生成 B | 整请求 | 2957.10 | 2830.30 | 1.045× | 119.21 | [91.84, 133.03] | 15/16 |
| 固定生成 C | Prefill | 1717.34 | 1598.47 | 1.074× | 119.03 | [118.50, 119.41] | 16/16 |
| 固定生成 C | Decode | 1252.38 | 1255.44 | 0.998× | 9.17 | [-16.83, 14.82] | 11/16 |
| 固定生成 C | 整请求 | 2974.32 | 2858.37 | 1.041× | 127.98 | [102.50, 133.57] | 16/16 |
| 长文首轮 | Prefill | 1757.31 | 1639.09 | 1.072× | 117.87 | [117.21, 118.38] | 387/387 |
| 长文首轮 | Decode | 994.53 | 994.33 | 1.000× | 0.60 | [0.08, 1.23] | 214/387 |
| 长文首轮 | 整请求 | 2759.10 | 2641.89 | 1.044× | 118.64 | [117.24, 119.87] | 382/387 |
| 长文反序 | Prefill | 1757.97 | 1640.00 | 1.072× | 118.20 | [117.60, 118.75] | 387/387 |
| 长文反序 | Decode | 995.99 | 995.89 | 1.000× | -0.59 | [-1.18, 0.43] | 185/387 |
| 长文反序 | 整请求 | 2761.05 | 2644.27 | 1.044× | 116.69 | [115.40, 118.07] | 383/387 |

每一对在同一引擎内使用相同输入，报告各自中位数和配对差值的中位数。固定生成使用相同轨迹、2 对预热和 16 对计时。长文自由生成不强制轨迹，预填充后模型可以产生不同 token。固定 B/C 的 C8 与分层版 Decode 都约为 1.24 秒，多数长文批次都约为 1.00 秒。Decode 没有改代码，不能用跨进程绝对延迟变化归因。

### 首次验证异常

两路对照首次启动在冻结 C8 的 SwiGLU 抽样检查中停止，尚无正式计时。rank 1 的第 47 层抽样对原始参考 L2 为 1.0430%，按 Fixpipe 计算次序为 1.0728%。投影和 scale 的检查未发现偏差。首次全量数值没有保存，不能根据后续运行倒推。这个问题未定位到具体原因。

保持阈值、代码与样本检查不变，另起两个进程 B 和 C 复跑。SwiGLU 抽样最高值分别为 0.8516%、0.7875%，全量最高为 0.6170%、0.6176%。三次记录见 [control_checks.json](diagnostics/mixed/control_checks.json)。这个异常与同一输入上直接核验的 PV 输出分别统计。

## 长文任务怎样判断

评测使用 [LongBench v2 数据](https://huggingface.co/datasets/zai-org/LongBench-v2/blob/main/data.json)的[零样本提示](https://github.com/THUDM/LongBench/blob/main/prompts/0shot.txt)和[答案提取规则](https://github.com/THUDM/LongBench/blob/main/pred.py)。503 道中，按本模型分词并加提示以后恰有 387 道不少于 32,768 个 token。保留前后各 16,384 个，不补零，不按答案筛选。原始模型 BF16、冻结 W8A8 C8 和分层版分别独立贪心生成 128 个 token。评分只用首个结束符之前的文本。长度、上下文截取和生成上限服务于固定算力对照，分数只用于本项目内部比较。

每题在 W8A8 内对调两种实现的先后顺序再测一次，BF16 独立复测。统计时，先把同一题的两次正确与否取平均，再对这些题有放回地抽样 5,000 次，计算正确率之差的 95% 区间。同一题的两次结果不计作两个独立样本。对照自己有波动，区间包含零也无法证明严格等效。三道先导题在开发初期用于暴露数值问题，保留分别汇报其余 384 道的统计。

每道题另做一次不计时的 Prefill 检查。两种 Attention 消费同一层的相同输入，向下一层传递冻结结果。比较每份完整张量和回退掩码。这个检查控制了上游表示的变化。任务计分时则由各自的输出驱动下一层，包含误差传播和自由生成效应。

### 先看 PV 新增的偏差

| 总 KV | 份数 | 全局相对 L2 | 单份中位数 | 单份最高 | 严格低于 1% |
|---|---:|---:|---:|---:|---:|
| 16K | 37,152 | 0.3702% | 0.3642% | 0.7061% | 37,152 |
| 24K | 37,152 | 0.3762% | 0.3760% | 0.8280% | 37,152 |
| 32K | 37,152 | 0.3962% | 0.3867% | 0.9049% | 37,152 |
| 全部 | 111,456 | 0.3812% | 0.3741% | 0.9049% | 111,456 |

每题单独把 288 份输出合并后，最差为 0.4793%。要求题内所有层、两个 rank、三个长分块分别通过时，满足的题目为 387/387。最大单份出现在层索引 36、rank 1、总 KV 32K。逐行误差可能大于 1%，各份数据的行误差 P99 最大为 3.984%。详见 [全部分层结果](diagnostics/mixed/downstream_layers.csv.gz)。

全套逐层检查共有 114,130,944 个查询块，每块覆盖 64 个 query 和两个头。候选回退 11,828 个块。两条路径有 1 个半块的标记不同，其中仅 C8 重算 0 个整块，仅候选重算 1 个整块。对每处差异，在不计时的第三次调用里把两者拒绝的块全部交给冻结路径强制重算。各自实际回退的输出都与独立重算逐位一致。统计误差时保留原始两路输出。

### 再看自由生成

| 轮次 | 原始 BF16 | 冻结 W8A8 C8 | 分层版 | 对 C8 新答对 / 新答错 | 对 BF16 新答对 / 新答错 |
|---|---:|---:|---:|---:|---:|
| 1 | 125 | 127 | 118 | 9 / 18 | 7 / 14 |
| 2 | 125 | 118 | 118 | 14 / 14 | 11 / 18 |

两轮平均正确率为 BF16 32.30%、C8 31.65%、分层版 30.49%。分层版对 C8 的差值为 -1.16 个百分点，95% 区间 [-3.10, +0.78]。对 BF16 为 -1.81 个百分点，95% 区间 [-4.01, +0.39]。不计三道先导题，对 C8 和对 BF16 分别为 -0.91 和 -1.82 个百分点。

同一版本两次答题的正误也可能改变。按 BF16、C8、分层版的顺序，这类题目各有 0、29、22 道。按既定解析规则在 128 个 token 内未能提取选项时计错，第一轮各有 28、48、50 道，第二轮各有 28、51、51 道。见 [首轮](diagnostics/mixed/downstream.csv)和[反序复测](diagnostics/mixed/repeat.csv)。

两个方向的测试都属于同一套 387 题，探索时已知六页版结果，不能当成新的外部盲测。

## 从研究分支复跑

首先按 [RUNBOOK](RUNBOOK.md) 设置 Bash 变量和函数。运行机需要对应的模型、C8 归档与镜像。要从头构建三页代码，用本地研究提交 `e776c750ab` 的独立副本。以下三行使用本轮已保存的二进制。脚本会逐个验证编译产物的摘要。复跑时把这三个工作目录分别指向经核实的对应版本。保持板卡和 16K 的中段程序一致。

```bash
three="$project/reports/quant-attention-resume-pv-ussmqpoi"
six="$project/reports/quant-attention-resume-pv-1w3l7cou"
middle="$project/reports/quant-attention-resume-pv-hoo9o2b3"
mix=(mixed_depth.py primary "$three" "$six" --mid "$middle" --board "$board" --no-expand)
run_case mix_main "${mix[@]}" --rounds 16
mix_result=$(field PAIRED mix_main)
run_case mix_capture "${mix[@]}" --rounds 0 --natural --capture --raw --float-qk --all-q
live_mix=$(field PAIRED mix_capture)
```

从模型重取的输入会有小幅波动，必须用本次产生的激活做逐位核对。用 `PV8_D3` 指向上述三页提交的 `research/pv_quant/pv8_910c`，不要覆盖当前目录。CPU 与设备计时分开运行。

```bash
d3=$(realpath "${PV8_D3:?请指定三页代码路径}")
run_case mix16 run.py --board "$board" --panel "$live_mix" --export-all --panel-rounds 6 --context 16384
run_case mix6 run.py --board "$board" --panel "$live_mix" --export-all --panel-rounds 8
run_case mix3 "$d3/run.py" --board "$board" --panel "$live_mix" --export-all --panel-rounds 8
m16=$(field REPLAY mix16)
m6=$(field REPLAY mix6)
m3=$(field REPLAY mix3)
run_case mix_link check_link.py "$live_mix" "$m16" "$m6" --three "$m3"
tail -n 1 "$out/mix_link.log" > "$out/mix_link.json"
run_case mix16_cpu verify.py "$m16" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 24
run_case mix6_cpu verify.py "$m6" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 8
run_case mix3_cpu "$d3/verify.py" "$m3" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 24
```

使用前述手册的 `manifest`、`bf16` 和 `bf16_repeat`。每题第一次保留逐层对照，第二次交换两条路径的顺序。两次都以各自输出继续生成。

```bash
ma=()
mb=()
for file in "$out"/lb32/block*.json; do
    t="mx_$(basename "$file" .json)"
    run_case "$t" "${mix[@]}" --rounds 0 --natural --longbench "$file"
    ma+=("$(field PAIRED "$t")/c8-result.json")
done
for file in "$out"/lb32/block*.json; do
    t="mx_r_$(basename "$file" .json)"
    run_case "$t" mixed_depth.py reverse "$three" "$six" --mid "$middle" --board "$board" \
        --no-expand --rounds 0 --natural --longbench "$file"
    mb+=("$(field PAIRED "$t")/c8-result.json")
done
python3 -B mixed_audit.py --out "$out/mixed" --timing "$mix_result/c8-result.json" \
    --natural "$live_mix/c8-result.json" --panel-mid "$m16/$R/report.json" --panel-tail "$m6/$R/report.json" --panel-three "$m3/$R/report.json" \
    --ref-mid "$(field CHECKS mix16_cpu)" --ref-tail "$(field CHECKS mix6_cpu)" \
    --ref-three "$(field CHECKS mix3_cpu)" --link "$out/mix_link.json" \
    --manifest "$manifest" --bf16 "$bf16/bf16.json" --repeat-bf16 "$bf16_repeat/bf16.json" \
    --tasks "${ma[@]}" --repeat-tasks "${mb[@]}"
```

要核实这次附带的审计结果，进入当前目录运行 `python3 -B mixed_audit.py --controls`。其中 `--controls` 只适用于本次的两次成功运行与一次未进入正式计时的记录。新实验用不同的输出目录，不应照抄这些旧记录。

## 同一引擎比较四种调度

在上文已定义 `board`、`manifest`、`three`、`six` 与 `middle` 的会话里继续。必须分别运行下列三个进程，避免排队时后提交的任务先拿到设备。BF16 的 `--only` 仅限制计时完成后附带的三题，不纳入本表得分。这条命令采用本次第二个完整进程的 CPU 检查。若只需要原四路时延，去掉诊断时可以将 `policy_detail.py` 换成 `policy_comparison.py`。

```bash
run_case before float_control.py "$manifest" --board "$board" --only block06.json
run_case four policy_detail.py "$three" "$six" --mid "$middle" \
  --board "$board" --no-expand --rounds 16
run_case after float_control.py "$manifest" --board "$board" --only block06.json
python3 -B policy_audit.py --file "$out/ordered.json" --build \
  "$(field PAIRED before)/bf16.json" "$(field PAIRED four)/c8-result.json" \
  "$(field PAIRED after)/bf16.json"
```

上述新实验只需三个原始结果。仓库中的两份既有导出表额外保留三条工作日志的开始与结束时间，顺序为原生 1、四路、原生 2。脚本会由时间戳重建进程顺序，检查是否相互重叠。

若遇到既有 SwiGLU 精度断言中断，请原样保存失败的日志和输出目录，单独检查触发的是哪条路径，避免将其归入正式计时。若同一问题发生在冻结参考的预检，且用统计增强版获得完整复跑，可用 `gate_audit.py --collect` 依次提供失败和复跑的外部日志路径，再提供复跑的 `--timing` 与新的 `--file`。两份外部日志分别需要有同名的 `.status` 文件，内含原始退出码。这个工具专门处理本次的中断类型，不适用于跳过断言或其他异常。

核对已保存的两次成功结果和中断说明无需设备。

```bash
python3 -B policy_audit.py --file diagnostics/four/first_complete.json
python3 -B policy_audit.py
python3 -B gate_audit.py
```
