# 海光 BW1000 · Qwen3-30B-A3B · M260 MoE 研究

**本分支保留 M260 的源码、实验与脱敏证据。** [整合版复跑](research/moe_bw1000/M260_STAGE.md) · [结果](research/moe_bw1000/M260_RESULTS.md) · [同卡复测](research/moe_bw1000/M260_REPLAY.md) · [数据流](research/moe_bw1000/DATAFLOW.md) · [开发和负例](research/moe_bw1000/EXPERIMENTS.md)。

M260 在 S296 的 Attention 上改进 MoE。实测运行提交为 `857035f842b27018fa41a98dc591e60a0f6a47df`，完整 S296 对照使用 `bb1be271d6321ded5dea8f1c070b77fc6a4bc05d`。分支末端含后续复核工具，不能用于替换实测提交。离线验证请从本分支根目录执行 `python3 -B research/moe_bw1000/research_check.py --prefix m260`。

## S296 交接与回退

**正式版为 [S296](research/bw1000_pv/S296_HANDOFF.md)**，标签 `bw1000-s296-qualified-20261228`。回退到 S241 使用 `bw1000-s241-qualified-20261228`。完整克隆以保留固定推理源码，个人开发请另开分支。

| 需要完成的工作 | 入口 |
|---|---|
| 核验已封存结果、复跑、接续开发 | [S296 交接手册](research/bw1000_pv/S296_HANDOFF.md) |
| 查看六组对照与逐任务分数 | [验收数据](research/bw1000_pv/S296_RESULTS.md) · [预登记](research/bw1000_pv/S296_PROMOTION.md) |
| 复跑 S241 | [第一轮独立验收与回退](research/bw1000_pv/NEXT_HANDOFF.md) |
| 查阅 1119 及其他四个单算子 | [1119 历史手册](docs/bw1000-owner-quickstart.md) · [浮点 PV 及其余单算子](docs/bw1000-fp16-pv-reference.md) |

单卡、32K 输入、128 输出、8K 分块、图模式。第二套独立 384 题中，S296 整请求 **3.0512 s**，相对同场 AITER BF16 **2.0068×**。第 47 层 32K 尾块完整边界对厂商 FP16 **2.4592×**。比 S241 平均省 61.70 ms，少答对一道检索题，比原生 W8A8 多答对六题。

## 其他平台的历史资料（910C）

当前模型为 Qwen3-30B-A3B-Instruct-2507。交接沿用 910C 上已复跑的 W8A8 与 32K 分页 Attention，首轮移植从 Qwen3 MoE 的 W8A8 expert Down 开始。

[GEMM、Attention、Softmax、RMSNorm 和 SwiGLU 的交接文档](docs/handoff-910c.md)列出通用 kernel、910C 特化源码、测试用例及厂商基线。通用代码包括 Qwen3 QKV 投影前的残差 RMSNorm 与逐 token INT8 定标。

在昇腾上开工时，从 [910C 负责人上手手册](docs/910c-owner-quickstart.md) 获取登录、选卡、容器、首测和基线恢复命令。

在目标芯片的 FlagTree 和 PyTorch 环境中，从仓库根目录执行同精度正确性检查。下面使用昇腾设备名。

~~~bash
python -m portable.verify --device npu
~~~

910C 上已有 32,768 输入 token、128 输出 token 的单板双 die TP=2 对照。部署机可通过 `/data/flagos-qwen3-int8-2507/tools/replay-32k.sh` 复跑 BF16 和 W8A8，按阶段记录 Prefill、Decode 和整请求。
