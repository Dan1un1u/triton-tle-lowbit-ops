# Qwen3-30B 低比特算子交接

2026-12-15。交接从 Qwen3-30B-A3B-Instruct-2507 的 W8A8 和 32K 推理继续。算子负责人维护逻辑合同和 PyTorch 参考，芯片负责人通过同一组用例验证通用 kernel，再按目标芯片优化。项目 leader 根据模型实际调用确认精度、用例、计时边界和验收基线。

模型隐藏宽度为 2,048，单专家中间宽度为 768，head dim 为 128。当前 TP=2，每个 rank 的专家中间宽度为 384，Attention 为 16 个 Q 头与 2 个 KV 头。 [Qwen3 模型配置](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/main/config.json)

## 源码入口

| 算子 | 通用入口 | 910C 特化源码 |
| --- | --- | --- |
| GEMM/MAC | [Qwen3 W8A8 GEMM](../qwen3_int8/int8_gemm.py) | [MoE Down/Gate Cube、索引与运行入口](../backends/ascend_910c/replay/profile-32k-native-expert-down-cube-v1-input/) · [整模派发](../backends/ascend_910c/replay/c8-decode-host-compat-v2/w8a8-input/) |
| Attention | [稠密及分页 Triton-TLE 实现](../quant_attention/attention.py) · [PyTorch 参考](../quant_attention/reference.py) | [生产 C8 主核开发与 A/B](../backends/ascend_910c/replay/c8_attention/README.md) · [C8 Prefill/Decode 与 vLLM overlay](../backends/ascend_910c/replay/c8-decode-host-compat-v2/w8a8-input/) · [32K QK/因果尾块回放](../backends/ascend_910c/replay/c8-tail-score-replay-v1/input/) · [INT8 PV 候选](../backends/ascend_910c/replay/c8-paged-int8-pv-build-v11/input/) |
| Softmax | [标准及 log2/NR64](../quant_attention/softmax.py) · [PyTorch 参考](../quant_attention/reference.py) | [910C 向量路径](../quant_attention/softmax_ascend.py) · [32K 固定派发实验](../backends/ascend_910c/replay/nr64-fixed-dispatch-input/) |
| RMSNorm | [Qwen3 QKV 投影前的残差 RMSNorm 与 INT8 定标](../portable/rmsnorm.py) | [Prefill QKV Norm/定标 Vector](../backends/ascend_910c/replay/profile-32k-oproj-reduce-qkv-norm-native-vector-v3-input/) · [vLLM 图内接入点](../backends/ascend_910c/replay/c8-decode-host-compat-v2/w8a8-input/qkv_native_prefill_pass.py) |
| SwiGLU | [FP16 输入到逐 token INT8](../portable/swiglu.py) | [C8 Prefill Gate/Up 与 SwiGLU 流水](../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/README.md) · [SwiGLU Vector 源码、Triton 对照及基准](../backends/ascend_910c/replay/profile-32k-swiglu-quant-native-vector-v1-input/) |

交接仓库保存 32K 运行入口、依赖源码和流水版本的二进制与实测样本。部署机提供模型权重、实机输入、C8 runtime 依赖和编译缓存。按下文的入口可在封存镜像与部署数据上复跑。

## 输入输出合同

| 路径 | 输入、数值规则和输出 | 建议首轮用例 |
| --- | --- | --- |
| W8A8 GEMM | 激活 `[M,K]` 和逻辑权重 `[N,K]` 均为有符号 INT8，零点为零。激活 scale 动态按 token 生成，权重 scale 静态按输出通道加载。INT32 累加乘两者 scale 后写 FP16/BF16，按投影实际边界选择。MoE 另需记录 expert 分组、token 路由及收集边界。 | 先测 TP=2 单专家 Down 的 `M=1/8,N=2048,K=384`，随后用 Qwen3 实际路由分布测分组、写回和合并。 |
| 通用分页 Attention | 输入 Q 和页式 K/V 的码值、逐行 FP32 scale、设备页表、KV 长度和 query 前缀偏移。INT4 为有符号双码打包，展开到 INT8 点积。默认 INT32 QK、在线 Softmax、分块 INT8 PV，并在累加中补偿 P 的零点。参考沿用相同 `block_keys`、GQA、掩码和页序。输出 `[总 query 数,Hq,Dv]`。 | 长度尾块、页表非顺序、零 KV、单 token decode、8,192 新 query 配 32,768 总 KV。 |
| 910C 当前 Attention | 首个 8K 子块走原生，16K 走 F16 分数路径，24K 和 32K 走 S8 分数路径。S8 用 INT8 QK、浮点指数及归约、BF16 PV，保留异常分组回退。Decode 用现有 INT8 KV 写页和 CANN FIA 图更新。与通用 INT8 PV 分别固定 P/V 类型、尺度、页布局及参考。 | 同一组真实分页数据上测正常和强制回退，随后以 32K 请求记录两个阶段的实际派发。 |
| 独立 Softmax | INT8 或打包 INT4 logits、逐行 scale、可选有效前缀长度，写所选浮点 dtype 的概率，掩码位置为零。标准 Softmax 和 log2/NR64 各用自己的参考。NR64 将指数饱和到 15，使用 64 项查表和一次 Q30 Newton–Raphson 更新，输出 U8 概率码对应的 `code/255`。 | 小行、奇数宽度、全掩码及 32,768 列。整模的在线 Softmax 计入融合 Attention。 |
| QKV 投影前的 RMSNorm + INT8 定标 | BF16 激活与残差 `[M,2048]`、BF16 gamma `[2048]`。FP32 残差和用于按行计算 RMS，`eps=1e-6`，单位向量和乘 gamma 后的结果各舍入一次到 BF16。采用 `maxabs/127`、最近偶数舍入及 `[-127,127]` 饱和，输出 INT8 码、逐 token FP32 scale 和更新后的 BF16 残差。全零行写零码与零 scale。 | 先验证相消零行和多行输入，再用 32K Prefill 的融合入口核对定标及残差。 |
| 通用 SwiGLU + INT8 定标 | 连续 FP16 `[M,2H]`，前半 gate、后半 up。FP32 算 SiLU(gate) × up，再舍入为 FP16。每行 scale 为 `maxabs/127`，最近偶数舍入、饱和到 `[-127,127]`，输出 INT8 `[M,H]` 和 FP32 `[M]`。全零行输出零码和零 scale。 | `H=384`、全零行、token 尾块和实际 MoE 路由形状。 |
| 910C C8 Prefill Gate/Up → SwiGLU | Gate/Up 使用 INT8 激活与权重，INT32 累加。Fixpipe 应用逐通道权重尺度，写出 FP16 `[262144,768]`。Vector 以 FP32 应用逐行激活尺度和计算 SwiGLU，乘积舍入到 FP16 后做 `maxabs/127` 动态定标。输出 INT8 `[262144,384]` 和逐行 FP32 scale 给 Down。 | 32K Prefill 的两个 TP rank 和第 0、47 层，共四组实机路由。 |

交付时固定舍入、饱和、累加精度、scale 的生成位置和输出类型。物理页布局、Cube/Vector 数据传递、分块、核心映射和图调度由目标后端配置记录。通用分页 Attention 与 910C BF16 PV 当前是两份可运行的合同。做同合同 A/B 时先对齐 PV 中间精度、V 的尺度折叠和写页接口。

通用 Q、K、V 和 logits 的逐行量化用 `qmax=7/127`、`scale=maxabs/qmax`、最近偶数舍入及对称饱和，零行的 scale 为 1。INT4 偶数值位于低四位，奇数宽度的最后半字节补零。分页 Q 逻辑形状为 `[总 query 数,Hq,Dq]`，K/V 码的页内顺序为 `[slot,Hkv,存储宽度]`，scale 按 `[slot,Hkv]` 存储。页表 `[B,块数]`、KV 长度 `[B]` 和 query 偏移 `[B+1]` 为设备端 INT32 或 INT64 张量。偏移从零开始累加，因果 query 默认对应本次 KV 的尾部。

## 验收口径

| 层级 | 基线和要求 |
| --- | --- |
| 算子正确性 | PyTorch 同量化精度、同 scale/零点、同舍入/饱和及同实现。对逻辑输出检查相对 L2 `‖Y−Yref‖₂ / ‖Yref‖₂ < 1%`，零参考要求输出全零。输出含码值与 scale 时另核对它们，并对按合同恢复的数值计算 L2。 |
| 单算子性能 | 在同一张目标芯片上，以厂商优化的 FP16 对应算子为对照，验证五算子分别满足执行时间 ≤ 基线的 83%。基线和候选用同形状、掩码、布局语义和输出边界，保留重复样本及中位时间。 |
| 端到端性能 | 任务书要求五款国产芯片上的 4 bit 模型推理平均相对原全精度模型 ≥1.5×。固定相同模型、请求、硬件拓扑、runtime、图及并发口径，分报 Prefill、Decode 及整请求。保留实际 kernel 派发证据。 |
| 长序列模型得分 | 任务书要求在 32K 及以上任务上，4 bit 模型平均任务得分降幅 <3%。这一项单独由模型任务评测给出，本交接记录覆盖算子数值验证。 |

**计时记录两条边界。** 一次从约定输入就绪起，到输出可由下游消费为止。另一次从真实上游输出起，把候选新增的量化、打包、布局整理、KV 写页和必要同步计进去。模型中有融合时，同时记录被替换的整段开销。以 `FP16 基线中位时延 / 候选中位时延` 表示加速，并注明边界。

芯片负责人为每个提交保留设备型号和单卡/die 拓扑、FlagTree/SDK 版本、输入 shape/dtype、scale 粒度、计时边界、测试原始样本和实际 dispatch。先过同精度参考，再比同卡厂商基线，最后接入现有 runtime 跑同一组 32K 请求。性能回退用 profiling 定位到计算、搬运或等待后再改。

## C8 Prefill SwiGLU 更新

当前交接的 32K W8A8 配置采用 8 段流水。每段覆盖 16 个专家。Cube 使用原 `128×256×128` 分块、专家调度和双缓冲。Fixpipe 写完一段后发事件，Vector 处理这段时 Cube 可推进下一段。整模两臂使用同一套 `arg_cache` 和 Decode 图，每个 rank 每请求重放 127 次。

同 die 的四组 Gate/Up→SwiGLU 回放，8 段流水从串行直写的 2.15–2.18 ms 降至 1.77–1.83 ms，96 对全胜，与串行直写的中间值、输出码和 scale 逐元素一致。同合同最大相对 L2 为 0.6305%。

| 32K/128 整模 | 串行直写 P50 | 8 段流水 P50 | 配对净省 P50 |
| --- | ---: | ---: | ---: |
| Prefill | 1731.34 ms | 1715.45 ms | 15.79 ms |
| Decode | 1000.23 ms | 998.90 ms | −0.18 ms |
| 整请求 | 2734.25 ms | 2716.99 ms | 15.55 ms |

配对净省取每对 A/B 时延差的中位数。真实整模输入从 Gate/Up 起算的抽样最大相对 L2 为 0.787%，通过 1% 门槛。交付类型是混合精度 SwiGLU + INT8 动态量化。上表为融合路径及本轮整模 A/B。SwiGLU 的 5×5 一栏按独立算子边界与厂商 FP16 对照，INT4 按对应合同另行验证。 [复跑说明](../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/README.md) · [原始整模样本](../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/evidence/e2e.json)

## 12 月 2 日冻结基线

新机迁移复验使用 Qwen3-30B-A3B-Instruct-2507，32,768 输入、128 输出、并发 1、单板双 die TP=2、vLLM 0.20.2 和 `FULL_DECODE_ONLY`。下表为冻结标签中 W8A8 组合路径对同机 BF16 的 12 次固定轨迹中位数。正式 4 bit 端到端指标留待同口径测量。

| 阶段 | BF16 | W8A8 | 加速比 |
| --- | ---: | ---: | ---: |
| Prefill | 2,095.85 ms | 1,740.39 ms | 1.204× |
| Decode | 1,579.46 ms | 1,055.13 ms | 1.497× |
| 整请求 | 3,685.15 ms | 2,799.00 ms | 1.317× |

自然生成的 Decode 为 1.506×。32K Attention 完整输出对同实现参考的最大相对 L2 为 0.00792%，覆盖正常与强制回退。

交接源码的 910C 验证使用 FlagTree `0.7.0+ascend3.5`。独立 Softmax 的 4 bit 和 8 bit 各 16 个用例通过，涵盖标准、log2 和 NR64、行宽至 32,771，最大相对 L2 为 0。

Qwen3 合同的小用例在 910C 对拍通过。BF16 残差 RMSNorm 与定标的 10,240 项 INT8 码逐码一致，scale 相对 L2 为 0，BF16 残差一致。SwiGLU 的 1,920 项码值和尺度一致。W8A8 expert Down 的 `M=1/8,N=2048,K=384` 两个用例相对 L2 均为 0。用例按模型的实际张量形状生成输入。

使用已部署的真实 Down 权重，TP=2 的两个 rank 各测 `M=1/8`，四组同精度相对 L2 均为 0。CANN FP16 对照入口已在这四组跑通。 [单算子复跑命令](chip-kernel-development.md#接手一个算子)

通用分页 Attention 的默认 Q32×K64 在 32K 测试中由编译器报告 UB 溢出，约需 286 KiB，可用 192 KiB。改用 Q16×K32 后，4 bit 和 8 bit 各 11 个用例通过，覆盖非规则页表、32K 分块 Prefill 和单 token Decode，最大相对 L2 为 0.01368%。其中 32K 分块用例使用 13 和 33 个新 query，910C 的 8,192 新 query 和整模 32K 回放已有特化路径实测。

整模证据位于部署目录的 `reports/quant-attention-resume-migration-bpGYpi`。部署机使用 `tools/replay-32k.sh` 复跑同场对照，每次生成独立结果目录。脚本使用原计时循环和后一版归档的诊断 RPC 修复。

910C 上的 Git 检出位于 `/data/flagos-qwen3-int8-2507/source/triton-tle-lowbit-ops`，通过离线 Git bundle 同步。组员从 GitHub 的 `handoff/910c-kernels` 分支开始适配。

## 芯片负责人上手

910C 的登录、个人容器、Qwen3 实权重首测及 GitHub 基线恢复见 [910C 负责人开发上手](910c-owner-quickstart.md)。

1. 装对应芯片的 FlagTree 后端和 PyTorch，记录版本。每款芯片独立验证通用候选的编译和数值结果。 [FlagTree 官方安装文档](https://docs.flagos.io/projects/FlagTree/zh-cn/latest/getting_started/install.html)
2. 从仓库根目录跑验收入口，先跑小用例。下例用昇腾设备名，其他芯片根据 PyTorch 后端选择 `--device`。

   ```bash
   python -m portable.verify --device npu
   python -m quant_attention.verify --reference-only
   python -m quant_attention.verify --device npu --operator softmax --output-dtype float16 --nr64
   python -m quant_attention.verify --device npu --operator paged --output-dtype float16 --block-queries 16 --block-keys 32
   ```

3. 以共享合同挂接目标芯片的 tile、布局和流水。通用路径通过后优先测厂商 FP16 对照，再跑 32K。每次改动在提交中关联芯片配置、精度结果、计时和 dispatch 日志。

当前优先按 [C8 Attention 开发手册](../backends/ascend_910c/replay/c8_attention/README.md) 复现生产主核，核对 32K 尾块和整模派发。独立分页和 INT8 PV 实验单独记录。
