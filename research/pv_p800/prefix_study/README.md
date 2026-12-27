# P800 独立上下文验证

先读 [研究报告](../REPORT.md) 和 [P800 交接手册](../../../docs/p800-owner-quickstart.md)，复用仓库的工作负载、镜像、单卡、模型和设备检查。这里测试的是与 32K 同一份图和 KV 池的 1、2、3、4 个完整 8K 块。每个请求独立完成 128 个输出，不能从一次 32K Prefill 截取时间代替短请求。最大模型长度固定 32,896，页长 128，物理容量 260 页，并发 1，关闭前缀缓存，TP=1，vLLM FULL_DECODE_ONLY。Prefill 按块执行，Decode 每条请求重放 127 次图。

## 输入与计时

- 固定轨迹先核对每个前缀 token 的 SHA-256，强制同一条 128 token 轨迹，核对图重放、调度次数和实调算子。每轮四档各一条，轮换起点、轮换顺序，九轮取中位数。自研额外运行路由 stock，比较 Attention 必须使用独立目录中各自的 candidate。
- 自然生成采用天垓的 Hotpot、SQuAD 和多字段检索题，比例 2:1:1。所有题先固定选择再运行。保留全部源文档、文档相对顺序、问题和答案，按固定优先级减少干扰文档。只允许截短末尾用于填充的干扰文档，检索题的八个位置随总长度等比例缩放。32K 版本逐题与原 384 个输入哈希对齐。生成固定 128 步，评分只到首个 EOS，不强制输出。四个长度回答同一题应视为配对样本。不得将 384 题的四个版本当成 1,536 道独立新题。
- 计时和完整 logits 验证分开进程执行。固定轨迹的输出 token 相同只证明轨迹一致。跨二进制数值等价还要逐请求核对物理页序、全部 128 行 logits 散列及分支覆盖。比较自然生成时，报告逐任务命中率的等权宏平均、每题得分变化和预填充、解码、整请求的各自均值。
- XProfiler 在独立进程采集。按实际顺序定位每一层的 Attention。窗口中硬件事件有交叠就拒收，未覆盖时间单列。对调度或等待的归因还需要进一步的因果对照。

## 复跑方式

先在本地准备与 [主试验](../REPORT.md) 相同的环境变量，包括 `PV_PAGES_DIR`（实机页快照）和 `PV_CASES`（题集与天垓评分脚本）。所有候选目录必须是该操作者的新目录，同一对照内的所有组必须选同一张空闲物理卡。每次运行先完成独立 prepare 和原口径 32K 复跑。示例中的路径变量 `OUT` 指向本轮个人目录。

```bash
set -euo pipefail
R=research/pv_p800
S="$R/prefix_study"
export P800_TIMEOUT_SECONDS=14400
for arm in bf16 w8a8 early-flags early-flags0 prefix-stream prefix-count prefix-live; do
    python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" prepare
    python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" fixed
    if [[ $arm == early-flags || $arm == prefix-stream || $arm == prefix-live ]]; then
        python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" boundary
    fi
    bash "$S/lengths.sh" "$OUT/$arm" length_fixed 9
done
```

所有额外试验使用唯一的 length_ 开头标签，保留原 run/results。末尾参数可选 profile（8K）、profile32（32K）、logits（完整模型词表输出摘要）、numeric（四层末步对拍）或自然生成的每档题量（48、96、192、384）。固定轨迹与自然生成的原始结果不混合。

```bash
for arm in early-flags prefix-stream prefix-live; do
    bash "$S/lengths.sh" "$OUT/$arm" length_check 1 logits
done
python3 -B "$S/prefix_logits.py" compare "$OUT/early-flags/run/results/length_check.json" "$OUT/prefix-stream/run/results/length_check.json"
python3 -B "$S/prefix_logits.py" compare "$OUT/early-flags/run/results/length_check.json" "$OUT/prefix-live/run/results/length_check.json"
bash "$S/lengths.sh" "$OUT/prefix-live" length_verify 1 numeric
for arm in prefix-stream prefix-count prefix-live; do
    bash "$S/lengths.sh" "$OUT/$arm" length_prof 1 profile
done
for arm in bf16 w8a8 prefix-live; do
    bash "$S/lengths.sh" "$OUT/$arm" length_qa 1 384
done
```

## 分离首块与解码优化

- `early-flags` 是本轮短序列研究前的混合 PV。首块和第二块在所有配方中均为 INT8 QK 与 FP16 PV。后两块仍用有回退保护的 K640 混合 PV。
- `prefix-stream` 只改 8K 和 16K 的采样与短块流水。
- `prefix-count` 再将物理页的访问计数切换为原生实现，保留稠密桥接和 PV。
- `prefix-live` 每个解码步从设备端计数编码一次页内位置。48 层复用，在桥接和 PV 阶段跳过无效页，保留 QK。正式测量包含生成、读取元数据、跳页、清零以及最后归并的全部代价。

同一个引擎内的 stock 与 candidate 只切换专家派发，不能作为这几个候选之间的对照。按独立目录的 candidate 比较。计时结果由 `score_lengths.py` 按每条实际调用和图重放数检查。扩展配方需要逐项指定 `--candidate 名称=该目录/fixed.json`。调试期间更改源码后用 `replay_case.py ... --current` 在新目录重新执行 prepare、fixed、boundary，保留原有运行目录和结果。

## 页访问计数与跳页诊断

一条请求的最后一轮 Decode 在 8K、16K、24K、32K 时分别读取至多 65、129、193、257 个不同物理页。容量均为 260。每个 KV 页含 128 个 token。重复使用页号时，分数和乘 V 的贡献要按实际访问次数累计。跳页只取消没有访问的工作，禁止将部分和移到另一个物理槽位，否则会改变后续浮点归并次序。

1. 先用原版的图和分配器回放。单看强制产生的 token 相同不能说明算法相同。另用 `prefix_logits.py` 对比物理页序、128 行完整 logits、图重放次数。页序不一致时不得计算逐位等价。
2. 合成图诊断使用生产 QK、桥接、页权重与 PV，从 QK 就绪计时至 33 个部分和。每次只换一个环节，比较同一组缓冲中的浮点值。既检查连续页，也检查轮转页、任意页号、重复页和最后一个物理页，防止空页掩码隐藏未写值。
3. QK 保持 INT8 乘、INT32 累加，沿用原有的 FP16 分数交接。生产候选 prefix-live 仍会在全部物理页上执行两级 QK。按页跳过 QK 的实验有未通过对拍的情况，保留作诊断。桥接只读取有效页的分数，空页仍写峰值 -65504、分母 0。PV 保持同一组内每页的 FP16 计算、FP32 累加。每个头及每个物理页组的结果只写原来的地址，最后一级归并和 O 输入量化不变。
4. 运行前验证计划和组访问计数。保留无效组时，组号可乘一个与总任务数互素的整数再取模，用于分散连续任务。该排列与实际时延之间的关系要在设备上测量。`decode_stride.py` 只做负载敏感性分析，不代表实测处理器个数。
5. 脱敏计时用 `decode_screen.py` 汇总。逐层时差乘以 48 层、127 步，再减去逐步共享的元数据开销只用于筛选。正式速度仍用关闭 XProfiler 的 vLLM 端到端请求。

## 有效题量与耗时

建议日常先跑每档 48 道分层抽样题，入围版本再跑满每档 384 道。题库只增加不同的验证长度，并没有增加独立问题的数量。阶段报告需要同时列出题数、命中率差、配对区间、自然生成时延，以及数据集复用的限制。对多套模型，用相同版本的快照与相同题序，不要用一次生成的答案替另一次评分。若只调整调度，还应核对每道题的输出摘要和回退次数。

- 对同一路线的不同配置，`score_panel.py` 逐条比较输入摘要、长度、实际调度、图、路由和长核。只公开检查信息、相对性能、脱敏指标及摘要。原始题面、参考答案和 logits 保留在研究环境。
- `panel_precision.py` 的同时区间将同一问题的多个长度聚成一组。进一步按任务内指定来源段落的前 32 个 token 是否相同做保守的分组。它能缓解对重复输入的过度计数，但不能消除多轮调参和题库选择偏差。
