# 原生 W8A8 任务对照

本轮[下游判断](W8A8.md)以原生 W8A8 为精度对照。历史 BF16 答题记录只供复核，模型速度仍与原始 BF16 比较。

## 用它回答什么

对原始 BF16、原生 W8A8、冻结 C8 和分层 PV 分别测自由生成结果，分三步考察下游变化。原生 W8A8 相对 BF16 反映更换量化检查点和整套对应实现的影响。C8 相对原生 W8A8 反映整套自研推理路径的额外变化，可能同时包含分数精度、缓存、路由、MoE 与其他算子。只有 C8 相对分层 PV 的同引擎比较控制住了其余算子。

本次额外对照沿用已有样本。在设计对照时已看到部分冻结 C8 与分层 PV 的比较，没有按答题情况删题。为避免把两次生成算成两个样本，四路表使用每组第一次自由生成。原先的长文复测保留在[分层版主报告](MIXED.md)。长文为 387 题，并用[短答案任务](SHORT_QA.md)的 1,024 题和[八字段查表](EXTRA_CHECKS.md)的 216 题作补充。三种任务保留各自的分母。

## 约束与检查

- 使用原 BF16 对照的相同镜像、计时调度器、固定轨迹和原生模型加载入口，选择和 C8 相同的 INT8 权重。加载配置为 `compressed-tensors`，静态逐通道 INT8 权重，动态逐 token 对称 INT8 激活。路由门和语言模型输出层在量化配置的排除表内。
- 原生入口不加载我们的 C8、Decode 前缀派发、TLE MoE 或 PV 实现。诊断在计时和计分以外读取两个 rank 上实际构造的 Attention 实现、投影和专家权重、KV 缓存的类型，同时比对起止记录。模型元数据与二进制指令级 profiling 是不同层面的证据。
- 每个进程使用同板双 die，TP=2，单请求 32,768 个输入、128 个输出，vLLM 外层批预算为 32,768，图配置 `FULL_DECODE_ONLY`，每个 rank 核对 127 次重放。8K 是 C8/分层 PV 内部分块，不强行更改原生库内部的划分。
- 固定轨迹两轮预热、16 轮正式计时。随后正常贪心生成，禁用提前停止，计分只读第一个结束符之前的内容。评分器和请求摘要与同一批 BF16 对照逐题核对。原生和 C8 处于不同进程，不将时延差解释为单一机制的贡献。
- 对同题的分数之差做 5,000 次配对重抽样。SQuAD 同一来源文章整组抽取，其他问题以题为单位。短答案汇总两个题库等权，查表三种格式等权。区间按单个对比给出，多个探索性对比未作联合校正。

## 入口核实

先在原长文第 06 组的 3 个请求启动这一条路径。两边 rank 各有 48 处 QKV 投影和 48 处专家模块，实际类型分别为 `AscendQKVParallelLinear` 与 `AscendFusedMoE`。加载完成后，每层的本地 QKV 权重是 INT8 [2048,2560]，Gate/Up 为 INT8 [128,2048,768]，Down 为 INT8 [128,384,2048]。每个 rank 上 96 个 KV 张量是 BF16。48 层使用 `AscendAttentionBackendImpl`，逐层确认关闭 C8，没有安装自研替换。每层模块与权重类型在测量前后都一致。

初次进程 16 轮固定轨迹的三个时延中位数为 2047.19、2076.32、4128.44 ms。三题只核实运行时和完整协议，纳入 387 题后不重复计数。对原始记录分别模拟缺层、缓存数量不符、INT8 权重改成半精度和少一次图重放，[检查程序](native_audit.py)都拒绝了相应记录。

## 387 道长文的首轮对照

[原生对照记录](diagnostics/native/long.json)包含 384 道正式批次和先导的最后三题，逐题核对输入。384 题那次进程的 16 轮固定轨迹中，原生 W8A8 的 Prefill、Decode 和整请求中位数分别为 2,046.74、2,105.84、4,156.95 ms。首轮答题用不同于固定轨迹的独立自由生成。

| 配置 | 答对 | 占 387 题 | 128 步内没有可解析选项 |
|---|---:|---:|---:|
| 原始 BF16 | 125 | 32.30% | 28 |
| 原生 W8A8 | 129 | 33.33% | 29 |
| 冻结 C8 | 127 | 32.82% | 48 |
| 分层 PV | 118 | 30.49% | 50 |

| 按相同题目比较 | 新答对 | 新答错 | 双方均可解析的净增 | 一方未解析的净增 |
|---|---:|---:|---:|---:|
| 原生 W8A8 → 冻结 C8 | 13 | 15 | +4 | −6 |
| 冻结 C8 → 分层 PV | 9 | 18 | −9 | 0 |
| 原生 W8A8 → 分层 PV | 5 | 16 | −6 | −5 |

“净增”只分解正确题数变化，不能单凭是否有可解析选项判断错因。首轮分层 PV 相对原生 W8A8 少 11 题，差 −2.84 个百分点，同题配对重抽样 95% 区间 [−5.17, −0.52]。对同进程冻结 C8 少 9 题，差 −2.33 个百分点，区间 [−5.17, +0.26]。两条路径都选出选项时，分层 PV 将冻结 C8 的 17 个正确答案改错，也把 8 个错误答案改对。首轮同进程净差不能归因于回答超长。

原生对照只做了一轮。冻结 C8 和分层 PV 另一次交换先后顺序的对照中，两者都答对 118 题。两轮配对的主结果仍见[分层报告](MIXED.md)，保留两轮全部样本。区间只反映当前题集的抽样变化，无法涵盖运行时自身的全部波动。

## 复跑

先按照[手册](RUNBOOK.md)、[短答案](SHORT_QA.md)与[查表](EXTRA_CHECKS.md)生成原始输入、各自适配目录和 BF16 对照。这里的 `bf16` 取 LongBench v2 首次 387 题的输出目录，`bfs` 是短答案的 16 份文件。`rf` 是查表 02 至 05 四份 BF16 文件组成的数组。

```bash
nr="$out/native"
mkdir -m 700 "$nr"
python3 -B stage_native.py long "$PWD" "$nr/long"
python3 -B stage_native.py short "$out/short_runner" "$nr/short"
python3 -B stage_native.py lookup "$out/record_runner" "$nr/lookup"
run_native() {
    local mode=$1 folder=$2 begin=$3 end=$4 label=$5
    local blocks=()
    local i
    for ((i=begin;i<=end;i++)); do
        blocks+=("$(printf 'block%02d.json' "$i")")
    done
    run_case "$label" "$nr/$mode/native_w8.py" "$folder/manifest.json" \
      --board "$board" --only "${blocks[@]}"
}
run_native long "$out/lb32" 6 6 native_smoke
run_native long "$out/lb32" 0 5 native_long
run_native short "$out/short_inputs" 0 7 native_short_a
run_native short "$out/short_inputs" 8 15 native_short_b
run_native lookup "$out/record_inputs" 2 5 native_lookup
native_file() {
    printf '%s/native.json\n' "$(field PAIRED "$1")"
}
python3 -B native_audit.py long --out "$nr/evidence" \
    --native "$(native_file native_long)" "$(native_file native_smoke)" --bf16 "$bf16/bf16.json"
python3 -B native_audit.py short --out "$nr/evidence" \
    --native "$(native_file native_short_a)" "$(native_file native_short_b)" --bf16 "${bfs[@]}"
python3 -B native_audit.py lookup --out "$nr/evidence" \
    --native "$(native_file native_lookup)" --bf16 "${rf[@]}"
```

只读复核可用 `python3 -B native_audit.py long`、`python3 -B native_audit.py short` 或 `python3 -B native_audit.py lookup`。

## 216 道随机查表题

每题取八个六位数。[输入和判分规则](EXTRA_CHECKS.md)保持不变。按每类 72 道问题，在各类内以整题重抽样 5,000 次。本节沿用四路对照统一的分层抽样，和首次查表直接在 216 题中抽样的区间略有差别。[原生 W8A8 记录](diagnostics/native/lookup.json)逐题核对相同 BF16 输入。

| 版本 | 完整列表正确，216 题 | 按位置答对，1,728 项 | 不计顺序，1,728 项 |
|---|---:|---:|---:|
| BF16 | 120 | 1,455 | 1,465 |
| 原生 W8A8 | 114 | 1,475 | 1,484 |
| 冻结 C8 | 107 | 1,423 | 1,438 |
| 分层 PV | 104 | 1,410 | 1,420 |

分层 PV 比原生 W8A8 的完整正确率低 4.63 个百分点，95% 区间 [−11.11, +1.39]。按位置的字段正确率低 3.76 个百分点，区间 [−6.25, −1.56]。其中从原生 W8A8 换成冻结 C8 已经低 3.01 个百分点，区间 [−5.21, −1.04]。在同一引擎上再换分层 PV 低 0.75 个百分点，区间 [−2.72, +1.10]。该任务反映的是提取和按顺序输出多个数字的能力。不能用完整答题率的区间包含零来认定所有字段均持平。

## 1,024 道短答的首轮对照

本节用于排查原有的 C8 整体差距。原标定由每次进程启动时的运行产生，[开发集标定的四路复测](W8A8.md)另行汇报。两处复用了同一批题，不增加独立样本数。

| 对照 | SQuAD 严格匹配 / 512 | SQuAD F1 | HotpotQA 严格匹配 / 512 | HotpotQA F1 |
|---|---:|---:|---:|---:|
| 原生 W8A8 | 324 | 79.41% | 255 | 62.93% |
| 原标定 C8 | 268 | 71.76% | 224 | 58.46% |
| 原标定分层 PV | 273 | 72.31% | 230 | 59.43% |

[原生记录](diagnostics/native/short.json)中，每个问题与自研、保留的原始对照均按输入摘要核对。原生 W8A8 进程中，48 层使用厂商 Attention，两端各 96 份 BF16 缓存，QKV 和专家权重为 INT8。两次启动的 16 轮固定轨迹时延中位数如下。计分时重新运行自由生成，绝不按固定轨迹计分。

| 所属批次 | Prefill ms | Decode ms | 整请求 ms |
|---|---:|---:|---:|
| SQuAD | 2,042.55 | 2,118.43 | 4,164.64 |
| HotpotQA | 2,040.81 | 2,098.14 | 4,141.67 |

相对原生 W8A8，原标定分层 PV 的严格匹配率分别低 9.96 和 4.88 个百分点，配对 95% 区间 [−12.94, −7.16] 与 [−7.23, −2.54]。但换到原标定 C8 时已经分别低 10.94、6.05 个百分点。在同一进程原标定下，只切换分层 PV 分别多答对 5、6 道，不能把整套推理路径的下降归因于这次 PV 改动。
