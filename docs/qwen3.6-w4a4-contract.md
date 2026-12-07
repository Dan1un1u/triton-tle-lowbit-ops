# Qwen3.6-35B-A3B W4A4 量化合同

本合同以 `Mocchibird/Qwen3.6-35B-A3B-W4A4-Hadamard64` 的文本解码器为准。Prefill、分块 Prefill 和 Decode 共用同一量化语义。张量形状按模型全局逻辑维度描述，量化归约范围随张量接口传递。 [检查点](https://huggingface.co/Mocchibird/Qwen3.6-35B-A3B-W4A4-Hadamard64) · [模型配置](https://huggingface.co/Mocchibird/Qwen3.6-35B-A3B-W4A4-Hadamard64/blob/main/config.json)

## 量化范围与权重

| 部件 | 合同 |
| --- | --- |
| 路由专家 | 每层 256 个专家，每 token 选 Top-8。仅各专家的 Gate、Up、Down 使用 W4A4。Gate、Up 权重各为 `[512,2048]`，Down 为 `[2048,512]`，轴顺序为 `[输出通道,输入通道]`。 |
| 权重 | 有符号 INT4，零点 `0`，每个专家、每个投影、每个输出通道各有一个静态 FP32 scale。装载已发布的 `weight`、`weight_scale` 和对应的零 `weight_offset`，重排或分片时保持码值和尺度的对应关系。 |
| 浮点路径 | 模型隐藏状态接口、路由器、共享专家、Attention、GDN 的浮点投影、归一化、嵌入和 LM head 沿用 BF16 路径及原有累加精度。全注意力的 K/V 沿用 16 位浮点缓存，GDN 卷积及递推状态沿用模型原精度。 |

权重采用免校准 RTN，按整条输出通道取输入轴上的 `maxabs`，尺度以 `maxabs/7` 为基础，码值范围为 `[-8,7]`。已发布的码值和尺度是兼容性基准，包含零通道的尺度下限和舍入临界点的结果。从 BF16 重制同一检查点时，以逐码、逐尺度核对或分片哈希为准。 [检查点量化方案来源](https://github.com/vllm-project/vllm-ascend/pull/10488/files)。发布权重校验记录见实验归档 `evidence/published-disk-verify.log`。

若加载检查点自带的 MTP 层，其路由专家投影也按本合同读取，其他 MTP 权重沿用检查点的 BF16。MTP 权重清单见实验归档 `profile-32k-eager-c16k-d108-mtp/mtp-weight-audit.json`。

## 从模型输入到专家输出

`M` 为 token 行数，`R` 为有效路由行数，每个路由行标识一个 `(token, expert)` 对及其路由权重。

| 接口 | 计算和输出 |
| --- | --- |
| RMSNorm → 路由与共享专家 | 以归一化后的 BF16 `[M,2048]` 作为输入。浮点路由对 logits 做 FP32 Softmax，选 8 个专家并对选中概率重新归一化。共享专家使用同一份输入并保留自身的 Sigmoid 门控。 |
| Hadamard64 → Gate/Up | 沿隐藏维对连续 64 列施加归一化 Walsh–Hadamard，旋转结果按 FP16 参考接口进入第一次动态量化。每 token 产生 `[2048]` 个 INT4 码和一个 FP32 行尺度 `s_x`，同一 token 的八条路由行共用。Gate/Up 用有符号 `INT4 × INT4 → INT32` 计算，分别应用权重尺度后以 FP16 交给 SwiGLU，`s_x` 随行传递。 |
| SwiGLU → Down | 每条路由行的 SwiGLU 可在 FP32 中重排为 `p = (g × u) × r`，其中 `r` 为 `1 / (1 + exp(−g))` 的 FP32 倒数，逻辑宽度为 `512`。将 `p` 舍入到 FP16 后做动态 INT4 定标，输出有符号 INT4 码和供 Down 消费的 FP32 行尺度。Down 同样用有符号 `INT4 × INT4 → INT32`，对各量化片段应用相应的激活尺度和 Down 权重的逐输出通道尺度，再合并部分结果。 |
| 专家合并 → 模型 | 将 Down 输出按原 token 索引反排，对 8 个路由专家的输出乘对应路由权重并求和，再加上门控后的共享专家输出，交回 BF16 `[M,2048]` 接口。 |

设 `H` 为沿输入轴排列的归一化块对角矩阵。每块的元素为 `(-1)^popcount(i & j) / 8`，其中 `i,j` 为 `0…63`。Gate 和 Up 的权重在离线量化前已乘 `H`，运行时仅对这两路的激活施加同一旋转。量化前有 `(xH)(WH)ᵀ = xWᵀ`。Down 直接消费 SwiGLU 定标后的结果，路由和共享专家使用原浮点输入。 [模型路由实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)

### 动态定标和舍入

对进入定标的有限浮点行 `v`，参考定义为 `m = max(abs(v))`、`s = FP32(m/7)`、`q = clip(RNE(v/s), -8, 7)`。`RNE` 为最近偶数舍入，恢复值为 `q × s`。全零行的逻辑输出约定为零码、零尺度和零恢复值，除法前处理该分支。两次动态定标分别使用自己的归约值。

对 W4A4 投影的路由行 `r` 和输出通道 `c`，整数点积为 `acc[r,c] = Σₖ q_act[r,k] × q_w[c,k]`。逻辑恢复值为 `acc[r,c] × s_act[r] × s_w[c]`。Gate 和 Up 分别应用权重尺度后舍入到 FP16，记为 `g0`、`u0`。令 `g = FP32(g0) × s_x`、`u = FP32(u0)`、`d = 1 + exp(−g)`。独立浮点参考以 FP32 计算 `SiLU(g) × u`。倒数融合可独立计算 `t = g × u` 和 `d`，再以 FP32 计算 `p = t × r`。若后端使用近似倒数 `r₀`，可用 `r = r₀ × (2 − d × r₀)` 修正，并按同一参考验收。两条路径均在得到乘积后舍入到 FP16。

设舍入结果为 `h`，按约定的通道范围取行峰值 `m = max(abs(h))`。对非零行，先将 `FP32(m) / 7` 的商舍入到 FP32，记为 `s`。以 FP32 计算 `FP32(h) / s`，再做最近偶数舍入并裁剪到 `[-8,7]`。使用倒数乘法实现归一化时，按参考核对半整数临界值的舍入结果。Down 使用 FP32 行尺度 `s_down = s × s_x` 恢复幅值。Gate 的输入尺度在指数前生效，Up 的输入尺度并入 Down 行尺度。 [SwiGLU 跨芯片优化方法](swiglu-optimization-contract.md#一跨芯片方法)

### 定标范围与分片

- 第一次激活定标覆盖一个 token 的完整隐藏维 `2048`。分片实现仍需取得同一个全行峰值，Hadamard 的连续 64 列块边界也随原通道编号保持。
- 第二次激活定标覆盖一条路由行在 Down 输入上独立量化的通道范围。整行路径覆盖 `512` 列，已有分片路径按通道片段分别求峰值。对拍须固定同一组通道范围。即使换用不同数量的设备，也能用相同的逻辑范围复现尺度。不同尺度的 Down 部分点积先各自恢复幅值，再按输出通道相加。权重 scale 始终使用原检查点对应通道的值。

## Attention 与状态

10 层全注意力沿用模型的浮点 Q/K/V/O、Q/K Norm、RoPE、因果掩码、Softmax、PV 和输出门控。全局为 16 个 Q 头、2 个 KV 头，head dim 为 256。Prefill 和 Decode 按相同的逻辑 token 位置写入和读取浮点 K/V。其余 30 层 GDN 沿用原因果卷积和递推状态的更新规则，跨 Prefill 分块和 Decode 延续同一请求的状态。 [模型配置](https://huggingface.co/Mocchibird/Qwen3.6-35B-A3B-W4A4-Hadamard64/blob/main/config.json)

## 后端适配与对拍

各后端可自行选择物理打包、张量布局、算子融合、调度和整数执行指令。缺少原生 INT4 指令时，可无损展开到 INT8 再累加到 INT32。测试记录实际量化范围与浮点舍入点，确保改动后的生产方和消费方使用同一组码、尺度和逻辑索引。

1. 使用独立 PyTorch 参考，固定检查点、输入、路由和通道片段。重排后的权重解包后逐码、逐尺度核对。相同整数操作数的 INT32 点积须逐元素一致。逐项核对激活码与尺度。对倒数和归一化的近似实现，单独核对舍入临界点，记录码值差异并对拍恢复值。
2. 对拍 Hadamard 后的激活、SwiGLU 后的恢复值、Down 输出和专家合并输出。整段算子的相对 L2 `‖Y−Yref‖₂ / ‖Yref‖₂` 验收门槛为 `<1%`。参考全零时要求输出全零。覆盖量化舍入临界点、全零行、路由重排、不同通道峰值和分片归并。 [验收口径参考](qwen3-w8a8-contract.md#后端适配与对拍)
3. 整模用固定 token 序列检查 Prefill 到 Decode 的衔接，核对 logits、逻辑 KV 位置和 GDN 状态。与 BF16 原模型的质量差异单独测量。
