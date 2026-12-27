# 海光 BW1000 上的 Attention PV 量化

[阶段报告](REPORT.md) · [芯片负责人接手](HANDOFF.md) · [复跑数据表](TABLES-1119.md) · [关键路径和数据布局](TRANSFER.md) · [逐层误差与复查](TRAJECTORY.md)

建议从 **family 82 / variant 1119** 继续开发。实机验证的源码固定在 [5127edd](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/5127edd18feab2a8a46bd7b46d2c82518c8741df/research/bw1000_pv)，后续审计、回归和个人开发工具都在本研究分支。直接运行[原交接入口](../../docs/bw1000-owner-quickstart.md)仍得到冻结的 124 / 123。使用[交接手册](HANDOFF.md)第 1 节的独立工具与源码树复跑新方案。

单张 BW1000，Qwen3-30B-A3B-Instruct-2507，TP=1，并发 1，输入 32,768，输出 128，分块 8,192。vLLM 保持 `FULL_DECODE_ONLY`，每次请求重放原 Decode 图 127 次。独立算子用设备图计时。整模速度对照为官方 AITER BF16，精度对照为原生 W8A8，正式 Attention 单算子对照为同卡厂商 FP16。

| 主测，384 题自然生成 | Prefill s | Decode s | 整请求 s | 对 BF16 | 严格命中 |
|---|---:|---:|---:|---:|---:|
| 官方 AITER BF16 | 4.2938 | 1.8405 | 6.1385 | 1.000× | 198 |
| 原生 W8A8 | 4.1426 | 1.5868 | 5.7334 | 1.071× | 196 |
| 冻结 W8A8，浮点 PV | 2.9408 | 1.1331 | 4.0780 | 1.505× | 202 |
| **1119，混合 PV** | **2.3068** | **1.1454** | **3.4563** | **1.776×** | **204** |

- 换卡独立复跑为 1.770×。另在同一引擎里逐题轮换三种实现，六种顺序各 64 题。1119 比冻结版平均少用 629 ms，集中在 Prefill。[整模同题证据](evidence/triad-1119-summary.json)
- 32K 尾块 FP16 完整计时为 26.999 → 11.869 ms，对应 **2.275×**。冻结版为 17.701 ms。包含定标、写页、重排、恢复和回退。[尾块图计时](evidence/b82h-tail.json)
- 384 个自然生成请求共核对 73,728 份整张量，PyTorch 同合同相对 L2 最坏 **0.09031%**，仅 PV 最坏 **0.83639%**，四项检查均无超过或等于 1% 的张量。按可见查询和键的位置对加权，95.61% 用 INT8 PV。[全量记录](evidence/grid-1119-summary.json)
- [隔离指数开销](EXPONENT.md)。同一引擎交替执行 384 组，保持硬件 `exp2` 的 1125 相对冻结版整请求平均省 345.48 ms，换成 1119 后再省 283.08 ms。独立加载时，1125 相对同卡官方 BF16 为 1.637×。
- 另取 240 题独立检索，1119、原生 W8A8 各命中 126、122。两组下游对照的 95% 区间都包含零，观测得分接近，不能证明等效。评测预算和抽样限制见[评测说明](EVALUATION.md)。

## 常用入口

| 需要做什么 | 入口 |
|---|---|
| 重编冻结版、验证候选、继续开发 | [交接手册](HANDOFF.md) · [固定版本驱动](reproduce.py) · [个人开发流程](workflow.py) |
| 了解跨芯片共性与限制 | [天垓、昇腾、海光的对照](TRANSFER.md) · [矩阵与访存微基准](METHOD.md) |
| 查模型实际派发 | [生产派发](pv_worker.py) · [风险窗口与覆盖](risk.py) · [运行回执](receipt.py) |
| 审核 P127 的完整数值定义 | [V 定标和暂存](pv_stage.py) · [HIP 主核](pv_wave.hip) · [PyTorch 参考](pv_ref.py) · [重算参考](rescue_proof.py) |
| 定位一次超标 | [5 题开发回归](TRAJECTORY.md#开发期的快速排查) · [按层定位](locate.py) · [保护策略](SENSITIVITY.md) |
| 看硬件指数或旧调度 | [1125 与 1119](EXPONENT.md) · [1099 旧判据](TABLES-1099.md) · [1091 硬件指数](TABLES-1091.md) · [1017 原调度](TABLES.md) · [928 三块接管](TABLES-928.md) · [迭代记录](ITERATIONS.md) |

## 数据与适用范围

物理 K、V 保持每页 64 token 的动态逐 token、逐 KV 头 INT8。首块前 2,048 个查询、前缀和因果边缘使用 FP16 PV。内区采用 INT8 QK、FP32 分段线性指数、浮点分母、P127、逐通道居中 V 和 INT8 PV，INT32 局部累积后恢复。按 V 裁剪损失扩展浮点窗口。输出 BF16。四个分块各接管 48 层，不代表所有位置都做整数 PV。仅验证上述模型和请求形状。

在完整 Git 检出中用 Python 3.10 及以上和 NumPy 离线核实记录，不需要加速卡。下列命令从仓库根目录执行。

~~~bash
python3 -B research/bw1000_pv/test_protocol.py
python3 -B research/bw1000_pv/review.py
~~~

`evidence/` 含脱敏时延、聚合误差、派发、核验摘要和逐题对照。题目、原始输出、激活、权重和访问凭据均不随源码发布。单个实验在同一张空闲卡上完成，换卡时重新建立本组配对。
