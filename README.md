# 海光 BW1000 · Qwen3-30B-A3B · 混合 PV 交接

**从 [BW1000 负责人上手手册](docs/bw1000-owner-quickstart.md) 开始。** 正式发布标签 `bw1000-pv1119-20261227`。请在个人分支开发，保留公共冻结点。

| 用途 | 入口 |
|---|---|
| 复跑正式 1119 | [按步骤执行](research/bw1000_pv/HANDOFF.md) · `reproduce.py`，`b82h`，固定实测源码 `5127edd` |
| 修改并验证新候选 | [开发流程](research/bw1000_pv/HANDOFF.md#develop-1119) · 个人工作树里的 `workflow.py` |
| 查看实测与精度 | [报告](research/bw1000_pv/REPORT.md) · [数据表](research/bw1000_pv/TABLES-1119.md) · [误差分析](research/bw1000_pv/TRAJECTORY.md) |
| 复跑其余四个单算子或历史对照 | [旧版工具](docs/bw1000-fp16-pv-reference.md) · `replay.sh pair` 仍跑 124/123 浮点 PV |

32K 输入、128 输出、8K 分块，单卡图模式。1119 尾块对厂商 FP16 **2.275×**，384 题整请求对官方 AITER BF16 **1.776×**。只替换 Prefill Attention，Decode 沿用原图。

## 其他平台的历史资料（910C）

当前模型为 Qwen3-30B-A3B-Instruct-2507。交接沿用 910C 上已复跑的 W8A8 与 32K 分页 Attention，首轮移植从 Qwen3 MoE 的 W8A8 expert Down 开始。

[GEMM、Attention、Softmax、RMSNorm 和 SwiGLU 的交接文档](docs/handoff-910c.md)列出通用 kernel、910C 特化源码、测试用例及厂商基线。通用代码包括 Qwen3 QKV 投影前的残差 RMSNorm 与逐 token INT8 定标。

在昇腾上开工时，从 [910C 负责人上手手册](docs/910c-owner-quickstart.md) 获取登录、选卡、容器、首测和基线恢复命令。

在目标芯片的 FlagTree 和 PyTorch 环境中，从仓库根目录执行同精度正确性检查。下面使用昇腾设备名。

~~~bash
python -m portable.verify --device npu
~~~

910C 上已有 32,768 输入 token、128 输出 token 的单板双 die TP=2 对照。部署机可通过 `/data/flagos-qwen3-int8-2507/tools/replay-32k.sh` 复跑 BF16 和 W8A8，按阶段记录 Prefill、Decode 和整请求。
