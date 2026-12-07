# SwiGLU 融合优化合同

## 一、跨芯片方法

### 改写依赖链，保留数值接口

设 `g` 和 `u` 为完成输入定标后的 Gate 和 Up，`d = 1 + exp(−g)`。将 `(g / d) × u` 改写为 `(g × u) × reciprocal(d)`。乘积 `g × u` 与分母计算相互独立，可以提前发射。各后端根据本机除法、倒数乘法的实测延迟和精度选择指令序列，并用同输入对拍评估浮点重排带来的舍入差异。

保留下游实际使用的激活精度、舍入位置、定标规则、打包布局和尺度语义。需要逐行动态量化时，先按合同规定的精度舍入激活，再做行峰值 `max(abs(p))`、生成尺度和打包。若后端支持先取绝对值再做一次行最大值归约，可以合并原有的行最大值、最小值两路归约。

### 按工作量调度，维持融合边界

将 SwiGLU 和紧随其后的量化安排在 Gate/Up 到 Down 的融合路径内。后端尽量在片上缓冲复用中间量，由寄存器、共享存储或本机数据搬运单元完成可合并的传输。上游生产、行定标和下游消费按依赖顺序同步。

| 阶段 | 调度原则 |
| --- | --- |
| Prefill | 按连续行块分工，选择能容纳工作区并支撑吞吐的 tile。若行内计算只依赖已定标的激活和行尺度，可在当前已就绪区间内跨专家边界处理，减少碎 tile。把尺度和打包输出按既定布局批量写回，将搬运与计算重叠。 |
| Decode | 按实际的小行宽专用化。路由行少时可以给每个执行单元分派独立的行，直接使用已知的有效范围，减少扫描和通用 tile 开销。若合并 Gate/Up 发布能减少同步和阶段交接，并且整模验证支持这种调整，就把小批行一次发布给 SwiGLU。 |

移植时将 tile、缓冲位置、搬运步长和同步点映射到目标芯片。性能验收先对同一输入做完整算子配对计时，再分别检查 Prefill 首 token、Decode 每轮和整段延迟。下文记录昇腾 910C 的 W4A4 和 W8A8 适配及实测结果。

## 二、昇腾 910C W4A4 适配

Qwen3.6-35B-A3B W4A4 Hadamard64 采用 **Prefill 倒数融合与步长 DMA + Decode 单行倒数融合与 DMA**。两个阶段共用 `tle-fused`，各自加载专用 `mega.so`。SwiGLU 与路由专家 Gate/Up、动态 INT4 量化和 Down 保持在一次 mega 发射内。模型执行路径和 MTP2 尾轮图见 配套的模型执行合同 `qwen3.6-w4a4-h64-execution-contract.md`。当前 W4A4 产物采用下文的精度修正版。

### 执行与接口

| 项目 | 约定 |
| --- | --- |
| 运行环境 | vLLM Ascend `v0.23.0-a3`，TP=4，HCCL AIV，共享专家多流，greedy，关闭 prefix cache |
| 引擎参数 | `max_num_seqs=1`，`max_num_batched_tokens=16384`，`max_model_len=32896`，开启 chunked prefill，`async_scheduling=False`，`mamba_cache_mode="none"`，`quantization="ascend"`，浮点分支 BF16 |
| Prefill | 每请求 32,768 token，依次处理两个 16,384-token chunk，第二个 chunk 产出首 token |
| Decode | 输出总计 128 token，MTP2，target 捕获 1、2、3 行 ACLGraph。Top-8 路由对应 8、16、24 个专家行 |
| Stage 3 输入 | Cube 以 INT4 乘加、INT32 累加执行 Gate/Up。FIXPIPE 应用逐输出通道权重尺度，写出 FP16 `[R,256]`。前、后各 128 列分别为 Gate、Up，`R` 为专家行数。输入激活的 FP32 行尺度位于 `row * 32` |
| Stage 3 输出 | 每行写 128 个有符号 INT4 码，共 64 字节，偶数列占低四位、奇数列占高四位。FP32 Down 行尺度写到 `row * 32` |
| 派发条件 | target Prefill 的 16,384-token chunk 和 target Decode 的 1、2、3 行图使用阶段专用库。draft 与其余形状交回原生派发 |

### 计算与硬件调度

设 `g = FP32(Gate) × s_x`，`u = FP32(Up)`，其中 `s_x` 为输入激活的行尺度。SwiGLU 分母为 `d = 1 + exp(−g)`。在此适配中，Gate 的行尺度在指数计算前生效，Up 的行尺度并入下文的 Down 尺度写回。

| 路径 | FP32 运算顺序 |
| --- | --- |
| 冻结 exp/div | `q = g / d`，`p = q × u` |
| 首版倒数融合 | `t = g × u`，`r = vrec(d)`，`p = t × r` |

Gate 和 Up 的 FP16→FP32 转换共用一次 `PIPE_V` 同步。`TEXP` 和独立的 `g × u` 在同一向量段发射，再计算分母的 FP32 倒数和最终乘积。两版的实数表达式相同，浮点舍入位置随运算顺序而变。

首版将 `p` 舍入为 FP16 `h`，按行取 `m = max(abs(h))`。打包路径用 FP16 `m × FP16(1/7)` 归一化 `h` 后执行 `CAST_RINT`。Down 行尺度为 `(FP32(m) × (1.0f/7.0f)) × s_x`。Cube 使用打包值做 Down 投影，并用该行尺度恢复幅值。

- **Prefill** 保留 `32 × 128` 的满 tile 和原有两段 Cube–Vector 流水。每个向量核连续处理分到的行，省去段内逐专家切 tile。`TABS` 和一次 `TROWMAX` 得到行峰值。Down scale 由 Vector 计算，按 `row * 32` 的步长用 MTE3 成批写回。
- **Decode** 对 8、16、24 个路由行，将两个 Gate/Up 分段在 B2 同步前一起发布，随后启动一次 Stage 3。每个向量核处理一个路由行，MTE2 搬入该行 Gate/Up 和输入尺度，两次搬运共用一次就绪同步。MTE3 写回打包码及 Down scale，沿用原输出布局。

Triton-TLE 描述显式 UB 搬运、倒数和行峰值计算，FlagTree 生成 TTIR。阶段专用构建器核对 TTIR 计算图，将对应 PTO 向量指令和 Decode 调度写入原生 mega。 配套源码为 `swiglu_reciprocal_tle.py`、`prefill-silu-scale-fold/build_tle_fused_swiglu.py` 和 `swiglu_graph_runtime.py`，随原实验工作目录保存。


### 精度修正版

消融回放显示，硬件倒数近似是恢复值误差的主要来源。只修倒数时，五组恢复值相对 L2 降至 0.584%–0.998%，部分单样本仍高于 1%。原 FP16 归一化及以乘近似常数替代 `m / 7`，也会使半整数附近的值改变舍入方向。

- **门控计算** 使用 `vrec` 生成 FP32 初值 `r₀`，执行一次 Newton 修正 `r = r₀ × (2 − d × r₀)`，再计算 `p = (g × u) × r`。对极小的门控输出限制指数上界，避免倒数修正出现无效的无穷大乘零。
- **INT4 定标** 将 `p` 舍入到 FP16 后求行峰值 `m`，通过 FP32 残差补偿得到按 FP32 舍入的 `s = m / 7`。用 FP32 归一化，Decode 以融合乘加补偿归一化商的残差。先做最近偶数舍入，再转入 INT4 打包路径。全零行写零码和零尺度，其他行写 `s_down = s × s_x`。
- **派发与产物** 沿用首版的 Prefill 连续行 tile、步长 DMA 和 Decode 单行派发。修正版按阶段构建。将 `artifact_dir` 指向服务器 `/data/codex/w4a4-h64-32k-20261202/swiglu-precision-fix-ovz3CN/contract/deploy/`，该目录包含 `prefill/mega.so` 和 `decode/mega.so`。对应的构建脚本、补丁和原始结果位于同一实验根目录。

### 首版构建与接入

在 FlagTree 环境运行第一条命令，在 vLLM Ascend 环境构建两个库。两个环境使用同一产物目录。

```bash
python compile_swiglu_tle.py "$artifact_dir" --reciprocal-rows 131072 24
python prefill-silu-scale-fold/build_tle_fused_swiglu.py \
  "$artifact_dir/swiglu-reciprocal-131072.ttir" "$artifact_dir/prefill" --prefill-scale-dma
python prefill-silu-scale-fold/build_tle_fused_swiglu.py \
  "$artifact_dir/swiglu-reciprocal-24.ttir" "$artifact_dir/decode" --decode-single-dma
```

在 worker 图捕获前，向 `swiglu_graph_runtime.install(mega, "tle-fused", artifact_dir)` 传入同时包含 `prefill/mega.so` 和 `decode/mega.so` 的父目录。Decode 库专用于上述 1、2、3 行 target 派发。组合产物在远端 `/data/codex/w4a4-h64-32k-20261202/swiglu-stage3-all-dma-TDoemn/deploy/`。冻结基线 SHA-256 为 `f032a3996a4c868f60fd5dfb519ff6a39c8d9a67a0291c54dd3bd3bda8db8f0f`。按上述命令复建的两个库与实测二进制逐字节一致。

## 三、测试方案

所有对照均使用同一台昇腾 910C，基线为冻结 exp/div。整模以 3 条固定 32K prompt 配对，在同一个预热引擎中交替开跑顺序。P50 加速比为原版除以最终版，P50 降幅为相对原版的延迟降幅，配对省时为同对原版耗时减最终版耗时。

| 测试 | 设备与输入 | 样本与计时 |
| --- | --- | --- |
| 单算子 Prefill | 设备 4，两个 16K chunk 的末层 target MoE，各从 4 个 TP rank 采样，共 24 份，每份 131,072 路由行 | 每个 chunk 配对 40 次，每图 24 次发射，等权汇总 80 对 |
| 单算子 Decode | 设备 4，target 1、2、3 行分别为 8、16、24 个路由行，共 16、24、192 份输入 | 每种宽度配对 40 次，每图 384 次发射 |
| 端到端，输出 1 token | 设备 0–3，32K 输入分两个 16K chunk | 预热 18 条，正式 60 对。首 token 从入队前计至返回，每个 chunk 单独计引擎步耗时 |
| 端到端，输出 128 token | 设备 0–3，相同 Prefill，随后运行 MTP2 Decode | 正式 36 对。Decode 从首 token 后计至第 128 个 token，每轮耗时按请求除以实际校验轮数，总耗时为同请求的首 token 与 Decode 窗口之和 |

单算子从三套整模实测库的同源代码提取完整 Stage 3，两版回放相同的 Gate/Up、输入尺度和专家累计行数。ACLGraph 的 NPU Event 耗时除以图节点数，计入独立发射、SwiGLU、FP16 舍入、行定标、INT4 打包及写回。端到端核对两个 Prefill chunk 及每 rank 的调用数，128-token 请求另核对 target 和 draft 图回放数。端到端 95% 区间按同一重复轮次的三条 prompt 成组重采样。

## 四、测试结果

前两张表记录首版倒数融合与 DMA 的性能。修正版的精度和性能见本节末尾。

### 单算子加速

| 阶段 | 输入形状 | P50 原版 → 最终版 | P90 原版 → 最终版 | P50 加速比 | 配对省时中位数及 95% 区间 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | 第 1 个 16K chunk | 607.192 → 433.561 µs | 607.390 → 433.912 µs | **1.400×** | +173.668 µs [+173.365, +173.820] |
| Prefill | 第 2 个 16K chunk | 608.043 → 434.062 µs | 608.466 → 434.410 µs | **1.401×** | +174.027 µs [+173.872, +174.184] |
| Prefill | 两个 chunk 汇总 | 607.852 → 433.815 µs | 608.205 → 434.265 µs | **1.401×** | +173.867 µs [+173.765, +173.968] |
| Decode | 1 target token / 8 路由行 | 11.067 → 7.533 µs | 11.115 → 7.567 µs | **1.469×** | +3.531 µs [+3.520, +3.539] |
| Decode | 2 target token / 16 路由行 | 11.763 → 8.066 µs | 11.788 → 8.081 µs | **1.458×** | +3.695 µs [+3.681, +3.717] |
| Decode | 3 target token / 24 路由行 | 11.834 → 7.660 µs | 11.852 → 7.670 µs | **1.545×** | +4.171 µs [+4.164, +4.181] |

### 端到端加速

| 阶段 | 指标 | P50 原版 → 最终版 | P50 降幅 | P90 原版 → 最终版 | 配对省时中位数及 95% 区间 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | 首 token（输出 1 token） | 1,112.78 → 1,103.84 ms | **0.80%** | 1,115.56 → 1,107.63 ms | +8.81 ms [+8.04, +9.58] |
| Prefill | 第 1 个 16K chunk（输出 1 token） | 518.47 → 513.96 ms | 0.87% | 520.38 → 515.41 ms | +4.44 ms [+4.05, +4.74] |
| Prefill | 第 2 个 16K chunk（输出 1 token） | 592.50 → 588.32 ms | 0.71% | 594.11 → 590.51 ms | +4.14 ms [+3.72, +4.71] |
| Prefill | 首 token（输出 128 token） | 1,090.93 → 1,081.30 ms | **0.88%** | 1,270.39 → 1,285.58 ms | +8.52 ms [+6.87, +9.59] |
| Decode | 每轮 | 16.296 → 15.835 ms | **2.83%** | 20.926 → 20.241 ms | +0.447 ms/轮 [+0.399, +0.548] |
| Decode | 整段 | 938.71 → 902.26 ms | **3.88%** | 1,140.14 → 1,127.18 ms | +24.71 ms [+4.31, +54.58] |
| 合计 | Prefill + Decode | 2,029.17 → 1,982.59 ms | **2.30%** | 2,430.93 → 2,419.05 ms | +30.21 ms [+0.98, +61.17] |

W4A4 实验数据随原实验工作目录保存。单算子与 128-token 端到端数据见 `swiglu-stage3-dma-validation-results.json`，1-token 端到端数据见 `swiglu-prefill-dma-e2e-results.json`。


### 精度修正版复测

使用 24 份 Prefill 和 232 份 Decode 实机输入复跑完整 Stage 3。独立 PyTorch 参考按 FP32 门控、FP16 激活舍入、FP32 定标与最近偶数舍入计算。计时沿用同卡冻结 exp/div 基线，单算子边界包含 SwiGLU、INT4 定标、打包及写回。

| 阶段 | 输入形状 | 修正版相对 L2 | 单样本最大 L2 | P50 原版 → 修正版 | P50 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill | 第 1 个 16K chunk | 0.256% | 0.290% | 614.625 → 506.520 µs | **1.213×** |
| Prefill | 第 2 个 16K chunk | 0.279% | 0.334% | 612.273 → 508.180 µs | **1.205×** |
| Prefill | 两个 chunk 汇总 | — | — | 613.613 → 507.638 µs | **1.209×** |
| Decode | 1 target token / 8 路由行 | 0.00393% | 0.01834% | 10.322 → 7.480 µs | **1.380×** |
| Decode | 2 target token / 16 路由行 | <0.00001% | 0.00001% | 11.547 → 7.662 µs | **1.507×** |
| Decode | 3 target token / 24 路由行 | 0.122% | 0.979% | 11.939 → 8.252 µs | **1.447×** |

256 份实机输入的 SwiGLU 恢复值相对 L2 均低于 1%，全零、负大值及半整数临界用例通过。用检查点第 39 层真实 INT4 权重独立计算 Down 时，各组相对 L2 均低于 1%，最高为 0.226%。24 行 Decode 的单样本最大 Down 投影 L2 为 1.009%。

32,768 输入、128 输出，TP=4、MTP2，同一引擎对 3 条固定 prompt 交替运行，共 36 对。修正版的 Prefill 和 Decode 派发均已核对。

| 阶段 | 指标 | P50 原版 → 修正版 | P50 加速比 |
| --- | --- | ---: | ---: |
| Prefill | 首 token | 1,088.35 → 1,082.60 ms | **1.0053×** |
| Decode | 整段 | 910.79 → 892.00 ms | **1.0211×** |
| 合计 | 全请求 | 2,001.46 → 1,975.18 ms | **1.0133×** |

完整报告见服务器 `/data/codex/w4a4-h64-32k-20261202/swiglu-precision-fix-ovz3CN/report.md`。

## 五、昇腾 910C W8A8 适配

Qwen3-30B-A3B-Instruct-2507 W8A8 在昇腾 910C 上采用 **Prefill 32 行倒数融合与树形归约 + Decode 按路由行直读专家 ID**。两阶段均将门控重排为 `(gate × up) × reciprocal(1 + exp(−gate))`，输出有符号 INT8 `[R,384]` 和逐行 FP32 scale `[R]`，供 Down 投影消费。 [W8A8 量化合同](qwen3-w8a8-contract.md)

| 阶段 | 执行方案 |
| --- | --- |
| Prefill | Gate/Up 以 FP16 `[R,768]` 交给 AIV。将 tile 从 `16 × 384` 扩为 `32 × 384`，复用输入 UB 缓冲执行倒数融合及树形行峰值归约。激活先舍入到 FP16，再取行峰值并生成 INT8 码和 FP32 scale。 |
| Decode | 1 个 token 对应 8 个路由行。每行由一个 Triton program 处理，直接读取路由阶段已有的排序专家 ID，省去逐行扫描 128 项专家前缀。沿用冻结路径的 INT32 Gate/Up 累加输入、FP32 反量化及激活定标，尾部按最近偶数舍入写出 INT8。 |

### 单算子加速

基线为同 die 上冻结 W8A8 的 SwiGLU 与动态 INT8 定标。计时从 Gate/Up 输出与所需尺度、路由数据就绪起，到 INT8 码和 FP32 scale 可被 Down 消费为止。每个用例交错配对 64 轮，Prefill 和 Decode 的 ACLGraph 每图分别发射 1 次和 96 次。Prefill 测试使用逻辑 die 12，Decode 使用逻辑 die 13。

| 阶段 | 输入形状 | P50 原版 → 最终版 | P50 加速比 |
| --- | --- | ---: | ---: |
| Prefill | 65,536 路由行，rank 0，第 0 层 | 178.560 → 143.090 µs | **1.248×** |
| Prefill | 65,536 路由行，rank 1，第 0 层 | 174.560 → 141.910 µs | **1.230×** |
| Prefill | 262,144 路由行，rank 0，第 0 层 | 741.630 → 598.500 µs | **1.239×** |
| Prefill | 262,144 路由行，rank 0，第 47 层 | 740.600 → 600.680 µs | **1.233×** |
| Prefill | 262,144 路由行，rank 1，第 0 层 | 744.230 → 604.110 µs | **1.232×** |
| Prefill | 262,144 路由行，rank 1，第 47 层 | 741.160 → 602.450 µs | **1.230×** |
| Decode | 8 路由行，rank 0，第 0 层，样例 1 | 3.257 → 2.529 µs | **1.288×** |
| Decode | 8 路由行，rank 0，第 0 层，样例 2 | 3.327 → 2.597 µs | **1.281×** |
| Decode | 8 路由行，rank 0，第 0 层，样例 3 | 3.241 → 2.510 µs | **1.291×** |
| Decode | 8 路由行，rank 1，第 47 层，样例 1 | 3.329 → 2.604 µs | **1.279×** |
| Decode | 8 路由行，rank 1，第 47 层，样例 2 | 3.252 → 2.526 µs | **1.287×** |
| Decode | 8 路由行，rank 1，第 47 层，样例 3 | 3.326 → 2.609 µs | **1.275×** |

12 个用例均超过 **1.20×**。恢复值相对独立参考的最大 L2 为 **0.631%**，全零行对拍通过。将 Gate/Up 投影纳入计时后，Prefill 加速比为 1.053–1.068×，Decode 为 1.003–1.030×。

### 端到端加速

32,768 输入 token、128 输出 token、并发 1，使用同一张 910C 的逻辑 die 12、13，TP=2，vLLM `FULL_DECODE_ONLY`。两版使用相同的固定 token 轨迹交替计时，共 6 对。已核对候选的 Prefill 调用及每个 rank 的 Decode 图派发。

| 阶段 | 指标 | P50 原版 → 最终版 | P50 降幅 | P50 加速比 |
| --- | --- | ---: | ---: | ---: |
| Prefill | Prefill 时段 | 1,740.513 → 1,733.129 ms | 0.42% | **1.0043×** |
| Decode | 整段 | 1,037.071 → 1,036.892 ms | 0.02% | **1.0002×** |
| 合计 | 全请求 | 2,781.828 → 2,772.875 ms | 0.32% | **1.0032×** |

原始样本、候选源码及接入补丁位于服务器 `/data/flagos-qwen3-int8-2507/reports/quant-attention-resume-swiglu-120x-DMOA1h/`，汇总文件为 `report.md`。
