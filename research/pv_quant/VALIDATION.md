# BI-V150 联合验证 · 2026-12-26

**W8A8 full_block127 与 H64 Down 可同时命中。** 这组同板对照中，H64 的平均整请求耗时增加 408.94 ms（7.35%），多字段检索也出现回退。H64 仅开放为实验选项。

## 实机配置

Qwen3-30B-A3B-Instruct-2507，BI-V150 单板双 die，TP2，32,768 输入，四个 8K 分块，贪心生成 128 个 token，vLLM 0.24.0，FULL_DECODE_ONLY。使用交接镜像及 overlay，固定数值参考 `790df97`。每组预热 2 次，随后取 shard 2 的 HotpotQA、SQuAD、lookup 各一题，表中给出三题均值。分两次独立运行，每次只比较同板同输入的配置。[命令与环境](README.md) · [逐题脱敏数据](smoke_32k.json)

### 1. 复现交接基线

`da50adf`，die 0、1，`bash research/pv_quant/stage_run.sh reproduce --shard 2 --samples 3`。执行顺序为 block、bf16、native。

| 配置 | Prefill (s) | Decode (s) | 整请求 (s) | 整题 | 检索字段 |
|---|---:|---:|---:|---:|---:|
| BF16 | 5.878 | 2.884 | 8.772 | 2/3 | 7/8 |
| 原生 W8A8 | 5.260 | 2.635 | 7.903 | 2/3 | 5/8 |
| full_block127 | 3.703 | 1.848 | 5.561 | 2/3 | 6/8 |

四份 Attention 尾块对拍的耗时中位数分别为 15.457、16.366、15.846、15.458 ms，最大同合同相对 L2 为 0.004151%。三题样例的 full_block127 整请求相对 BF16 加速 1.578×。上游 384 题结论另见[封存报告](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5faa5c074ade4ec0cee248952ef0b1055c0e46f0/research/pv_quant/STAGE_32K.md)。

### 2. 联合实验

`7838b9b`，die 2、3，先运行 H64 候选，再运行同板 W8A8 对照。

```bash
bash research/pv_quant/stage_run.sh compare-r4 --rotation h64 --weights "$R4_DIR" \
  --candidate-first --shard 2 --samples 3
```

| 配置 | Prefill (s) | Decode (s) | 整请求 (s) | 整题 | 检索字段 |
|---|---:|---:|---:|---:|---:|
| full_block127 + W8A8 Down | 3.701 | 1.849 | 5.560 | 2/3 | 6/8 |
| full_block127 + H64 W4A4 Down | 4.092 | 1.868 | 5.969 | 2/3 | 1/8 |

- 两组每个 rank 每题均命中 192 次 Prefill Attention、47 层标定和 127 次 Decode 图回放，保护性重算为零。四份尾块及整模混合 PV 编译段未改变。候选每个 rank 的 W4 Down 逐层核对 48 × 4 次，对照为 0 次。
- 三题的整请求都变慢，平均 Prefill 多 390.72 ms，Decode 多 18.88 ms。两组只运行了一个顺序，尚不能区分每个子算子的成本。两道问答均正确，单条检索字段命中减少，需扩大同题样本并反转顺序。未对 H128、s128 或 plain 做本轮整模评测。
- JSON 中 worker_counts 每行依次为 rank、Decode 回放、标定层数、Prefill Attention 次数、W4 Down 次数。尾块 L2 只描述 Attention 实现误差。

## 独立检查

- 使用既有 H64 权重运行联合实验。随后在 `4029488` 从 BF16 权重重新生成全部 96 份分片。BI-V150 上生成的打包码、FP32 尺度和来源哈希与既有分片逐份一致。CPU 上直接计算旋转后的尺度会改变少量临界舍入，首个分片有 43 字节差异，因此保留设备端定标。
- `6653652` 的 `check_r4_device.py` 使用合成数据，plain、H64、H128、s128 的融合激活恢复值相对同合同 CPU 参考的 L2 分别为 0.000965%、0.06488%、0.06831%、0.05914%。带空专家、非整块行数和乱序路由的 INT32 输出共 16,777,216 个元素，全部与参考一致。
- 本轮使用独立目录部署研究入口，从服务器交接 bundle 恢复固定参考。运行数据保留在服务器，Git 只收录汇总及输入摘要。
