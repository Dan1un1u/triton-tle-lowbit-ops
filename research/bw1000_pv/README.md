# 海光 BW1000 上的 Attention PV 量化

本目录是 [冻结交接版](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/b899412a36015f4cf0a3cfec50007c085612b040)的独立研究入口。推荐复跑 **family 74 / variant 1017**，实现提交 [f1bc51a](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv)。运行官方脚本仍得到原有 124 / 123。启用新方案请使用[交接手册](HANDOFF.md)的独立流程。

单张 BW1000，Qwen3-30B-A3B-Instruct-2507，TP=1，并发 1，输入 32,768，输出 128，8,192 分块。vLLM 保持 `FULL_DECODE_ONLY`，每次请求重放原 Decode 图 127 次。独立算子使用设备图计时。整模的浮点参照为官方 AITER BF16，尾块的正式单算子参照为同卡厂商 FP16。

[1017 四组自然生成、复测与单算子](TABLES.md) · [928 保留首块的对照](TABLES-928.md) · [真实层级验证方法](TRAJECTORY.md) · [离线检查](review.py)

## 从哪里看起

| 需求 | 入口 |
|---|---|
| 重编冻结版、运行候选、继续开发 | [交接手册](HANDOFF.md) · [固定实现驱动](reproduce.py) · [个人开发流程](workflow.py) |
| 天垓、昇腾与海光的共性，各 GPU 的数据流 | [迁移方法与数据布局](TRANSFER.md) · [矩阵指令和微基准](METHOD.md) |
| 查明某一层实际执行的程序 | [生产派发](pv_worker.py) · [风险窗口与覆盖](risk.py) · [实机回执](receipt.py) |
| 查看 P127 与浮点保护的完整数值定义 | [V 定标和暂存](pv_stage.py) · [HIP 主核](pv_wave.hip) · [PyTorch 参考](pv_ref.py) · [重算参考](rescue_proof.py) |
| 了解误差和工程取舍 | [保护策略](SENSITIVITY.md) · [迭代及失败实验](ITERATIONS.md) |
| 重建真实题集的评分、核对命中与时延 | [评测设计](EVALUATION.md) · [同题统计](stage.py) · [独立复跑核对](replication.py) |

## 本次迁移的边界

1. 物理 K、V 仍在同一组 64-token 页中，按 token、KV 头动态量化为 INT8。Decode 沿用既有布局。候选在 Prefill 生成自己的临时分块表示。
2. QK 和内部页的 PV 均使用带 INT32 累加的 INT8 矩阵指令。P 含义是逐行、每 128 个键共享步长的未归一化权重。浮点分母使用编码前的权重。中间块用 FP32 分段指数，保护区和数值重算使用硬件指数。交回整模的输出是 BF16。
3. 1017 接管四个分块，每块 48 层。接管包含主动保护和必要时的重算。首块前 2,048 个查询、受保护前缀和因果边缘仍用 FP16 PV。不可将全层派发数解读为全位置均在做 INT8 PV。
4. 928 保留首块原路径。1014 用于解释首块离群值，存在超出 1% 的 PV 算法误差。1091 用于分离硬件指数和分段近似的影响。实验目录中还有诊断内核，部分会刻意省略计算。请从上列固定版本开展开发。

## 证据如何保存

`evidence/` 存放派发、计数、聚合对拍和逐题脱敏记录。原始激活、题目、答案、模型、访问凭据均不随源码发布。运行结果保留原二进制摘要、定标代码版本、分块覆盖和请求哈希。复测可换空闲卡，每次对照内固定同一张卡。先核对实际派发和完整计时，再看自然生成。
