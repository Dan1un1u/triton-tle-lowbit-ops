# RMSNorm 算子量化合同

2026-12-10 · 评审稿

**合同采用浮点 Add+RMSNorm，低比特激活由投影或专家入口生成。** 两款模型均在 910C TP4 上验证了大块 BF16 Pre-Attention Add+RMSNorm 优化，继续向原生 Attention 或 GDN 投影交付 BF16。Post-Attention 侧，Qwen3-30B-A3B-Instruct-2507 W8A8 优化 BF16 Norm 并保留原生路由动态 INT8 定标，Qwen3.6-35B-A3B W4A4 Hadamard64 融合 Norm 和 FP16 Cast，由专家入口完成旋转、定标和打包。第 3 节定义跨芯片数值接口和对拍，第 4、5 节分别记录性能与整模精度。 [W8A8 总合同](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/main/docs/qwen3-w8a8-contract.md) · [W4A4 量化合同](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/fc7e4fd7ab24dda5a03db162220d84200807edb3/docs/qwen3.6-w4a4-contract.md)

## 默认路径与候选状态

| 路径 | 状态 | 启用条件与交接 |
| --- | --- | --- |
| W8A8 原生 Norm + 原生路由 | 默认集成基线 | BF16 `Y` 交给浮点 router，原生路由生成 INT8 码和 FP32 scale。 |
| W4A4 原生 Norm + 独立 Cast | 默认集成基线 | BF16 `Y` 交给 router 和共享专家，独立 Cast 的 FP16 `Y` 交给路由专家入口。 |
| W8A8 Post-Attention BF16 Norm | 性能候选，原生兼容筛选与性能实测通过，整模精度待定 | 大块带残差调用保留原生路由。单请求 NarrativeQA 掉点区间上限为 **+3.62 pp**。 |
| W4A4 Post-Attention Norm+Cast | 性能候选，Cast 交接与性能实测通过，整模精度待定 | 大块带残差调用要求路由专家能直接消费融合写出的 FP16 缓冲。4 并发 NarrativeQA 扩测掉点区间上限为 **+0.47 pp**。 |
| W8A8 Pre-Attention BF16 Norm | 算子验收通过，ACLGraph 端到端有收益，整模精度待补 | 第 1–47 层 `input_layernorm` 的大块带残差调用，BF16 接原生 QKV 动态 INT8 定标。 |
| W4A4 Pre-Attention BF16 Norm | 算子验收通过，ACLGraph 四并发整波 P50 加速 **1.009×**，整模精度待补 | 第 1–39 层 `input_layernorm` 的大块带残差调用，BF16 接全 Attention QKV 或 GDN QKVZ/BA。 |
| W8A8 Post-Attention Norm+INT8 | 实验候选，固定输入逐位对拍通过，端到端回退 | 大块带残差调用的 BF16 给 router，预量化 INT8 码与 FP32 scale 交给支持直通的路由重排。4 并发较仅替换后置 Norm 增加 **490.32 ms/波**。 |

大块指每个 rank 的连续 BF16 `[16384,2048]`。上述候选的实测范围覆盖纯 Prefill 与命中该形状的混合步，使用 `eps=1e-6` 的无加性 bias 接口。默认生产派发须通过第 5 节对应路径的整模增量精度门槛。

**派发前。** 第 0 层独立 RMSNorm、Q/K Norm、末层 Norm，以及小批、无残差或纯 Decode 均使用对应模型的原生路径。生产接入时也应在选用融合前确认下游消费接口兼容。

**派发后。** 已选中候选时，现有实验实现对输入校验失败或已生成的融合缓冲交接校验失败直接报错。W4A4 Cast 和 W8A8 路由的具体处理见第 2 节。

文中的 `/job/…` 是昇腾 910C 实验容器内的绝对路径。宿主机上对应 `/data/codex/w4a4-h64-32k-20261202/…`，后续子目录和文件名相同。

第 `l` 层的 Pre-Attention Norm 接收上一层 MoE 合并后的 BF16 `X_pre` 和对齐后的 BF16 `R_post[l−1]`，产出 `Y_pre` 和 `R_pre`。`Y_pre` 经投影与 Attention/GDN 得到 BF16 `X_post`。同层 Post-Attention Norm 接收 `X_post` 和 `R_pre`，将 `Y_post` 交给 MoE，将 `R_post[l]` 交给下一层 Pre-Attention Norm。这些层间激活和残差都是设备上的 BF16 `[M,H]` 张量。

除注明全局规格外，所有形状均为 TP4 单 rank 逻辑形状。`M` 是当前调用的模型 token 行数，`H=2048` 是完整隐藏维，`R_e` 是本 rank 物化的有效专家行数。权重与有效增益常驻当前 rank 的设备全局内存（HBM）。层间激活、残差、路由输出、若干专家中间张量位于本次调用的设备缓冲区。页式 KV 或 GDN 状态位于跨请求步复用的设备缓冲区。同一调用内部的临时浮点值可走向量核 UB 或寄存器。

```mermaid
flowchart LR
    Prev["上一层 MoE 合并"] -->|BF16 X_pre| Pre["Pre-Attention Add+RMSNorm"]
    Skip["上一层残差"] -->|BF16 R_post| Pre
    Pre -->|W8A8 BF16 Y_pre| Qkv8["原生动态 INT8 定标 + QKV"]
    Pre -->|W4A4 BF16 Y_pre| Qkv4["浮点 Attention QKV 或 GDN QKVZ/BA"]
    Qkv8 --> Attn["Attention 或 GDN"]
    Qkv4 --> Attn
    Attn -->|BF16 X_post| Norm["Post-Attention Add+RMSNorm"]
    Pre -->|BF16 R_pre| Norm
    Norm -->|BF16 R_post| Next["下一层 Pre-Attention Norm"]
    Norm -->|BF16 Y| Router["浮点 Router"]
    Norm -->|W4A4 BF16 Y| Shared["浮点共享专家"]
    Router -->|top-8 与路由权重| W8["W8A8 路由定标和重排"]
    Norm -->|W8A8 BF16 Y| W8
    Router -->|top-8 与路由权重| W4["W4A4 Hadamard64、定标和重排"]
    Norm -->|W4A4 FP16 Cast 输出| W4
    W8 -->|INT8 和 FP32 行尺度| Experts["路由专家 Gate/Up → SwiGLU → Down"]
    W4 -->|INT4 和 FP32 行尺度| Experts
    Experts --> Merge["按 token 合并与 TP 归并"]
    Shared --> Merge
    Merge -->|BF16 激活| Next
```

## 1. Add+RMSNorm 单算子

Pre-Attention 与 Post-Attention 共用下列算术和张量接口。当前层的增益 `gamma` 是 BF16 `[H]`，W8A8 直接读取对应 Norm 权重，W4A4 按模型约定准备 BF16 有效增益 `1 + weight`。已验证的 AOT 路径使用 `eps=1e-6`，适用于无加性 bias 的接口。

```text
T       = fp32(X) + fp32(R)
rstd    = rsqrt(sum(T * T, dim=-1, keepdim=True) / H + eps)    # FP32 [M,1]
N       = bf16(T * rstd)
Y       = bf16(fp32(N) * fp32(gamma))
R_out   = bf16(T)
```

平方和沿完整 hidden 行在 FP32 中归约，使用舍入前的 `T`。`rstd` 保留隐藏维的单列轴，以 `[M,1]` 广播到 `[M,H]`。保留乘增益前的 BF16 舍入点。模型层返回 `Y, R_out`。`rstd` 可在算子对拍中单独观测。

| 张量 | dtype 和布局 | 存储与消费者 |
| --- | --- | --- |
| `X, R` | BF16 `[M,2048]`，行优先，元素步长 `[2048,1]`，每元素 2 字节 | Pre-Attention 的 `X` 来自上层 MoE，Post-Attention 的 `X` 来自本层 Attention/GDN。`R` 来自上述残差链。均在 HBM，本 rank 已有完整 hidden 行。 |
| `gamma` | BF16 `[2048]`，步长 1，按隐藏通道索引 | 从本层常驻 HBM 权重搬到 UB，各行共享。 |
| `T, N, rstd` | `T` 为 FP32 四行工作块，`N` 舍入到 BF16，平方和及 `rstd` 均用 FP32 | 中间过程留在 UB 或寄存器。对拍用的 `rstd[M,1]` 以连续 FP32 写入 HBM。 |
| `Y, R_out` | BF16 `[M,2048]`，行优先，步长 `[2048,1]` | HBM 独立输出缓冲。前置的 `Y` 接投影、`R_out` 接同层后置 Norm。后置的 `Y` 接 MoE、`R_out` 接下一层前置 Norm。 |

### 910C 优化方法

对大块 `[16384,2048]`，48 个 program 均分连续四行块，各自完成整行归约。TLE 搬运使用两级 UB 缓冲，将下一块输入搬运与当前块向量计算交叠。大块的 `X`、`R`、`R_out` 各占 64 MiB，分别通过 L2 旁路读、读、写，减少大流量张量进入 L2。旁路映射与普通地址指向同一物理缓冲，生产者和后继消费者仍用普通地址。`Y`、增益、`rstd` 使用普通映射，保留数据依赖和当前流顺序。

服务器上的 BF16 实现在 `/job/phase16-norm-cast-qvnXC8/norm_cast.py`，单算子产物在 `/job/phase16-norm-cast-qvnXC8/kernels/standalone-pipe2-native-rounding.npubin`。L2 旁路启动逻辑在 `/job/phase27-read-scalar-MEcjaw/launch.py`，W8A8 整模接入在 `/job/phase34-w8a8-nMPHSC/aot-src/model_worker34.py`。

### Pre-Attention Norm 接入

Phase 37 将同一个 BF16 AOT 单算子接到 `input_layernorm`。用紧邻上一层 MoE 的输出地址核对 `X`，沿用模型的 residual 对齐逻辑，再检查 `X`、`R` 和 `gamma` 的 BF16 连续布局。在 910C 上按进程可见设备索引取对应 rank 的 L2 旁路映射，在当前流启动。`X` 和 `R` 读及 `R_out` 写用旁路映射，投影读取普通地址的 BF16 `Y`，同层后置 Norm 通过普通地址读取 `R_out`。

| 模型路径 | `Y_pre` 生产后到投影完成的 TP4 数值接口 |
| --- | --- |
| W8A8 · 全 Attention | QKV 入口消费 HBM 中的 BF16 `[M,2048]`，沿用原生投影逐 token 动态定标。设备工作区存 INT8 `[M,2048]`，每码一字节，另存 FP32 `scale[M]`，与 token 行一一对应。QKV 的 INT8 权重与激活做 INT32 点积，应用权重和激活尺度后写 BF16 `[M,1280]`。 |
| W4A4 · 全 Attention | `qkv_proj` 从 HBM 读取 BF16 `[M,2048]`，走原生浮点投影并写 BF16 `[M,2560]` 到设备缓冲。该入口直接消费按 token 排列的 BF16 行。 |
| W4A4 · GDN | `in_proj_qkvz` 与 `in_proj_ba` 读取同一 BF16 `[M,2048]`，原生浮点投影分别写 BF16 `[M,3072]` 与 `[M,16]` 到设备缓冲，按原 token 行交给 GDN 后续计算。 |

W4A4 的 FP16 Cast、Hadamard64 和 INT4 激活定标位于后置 Norm 及路由专家接点。W8A8 的 QKV 动态 INT8 定标与后置 Norm 的专家路由定标是两个独立生产点。Pre-Attention 候选的 KV 和 GDN 状态沿用两臂共同的模型配置。

Phase 37 两款模型使用同一 `standalone-pipe2-native-rounding.npubin`，二进制指纹见第 3 节。接入及评测代码位于 `/job/phase37-pre-norm-oYipke/l2-audit-tDqKT9/src/`，前置接入、固定输入评测和对拍汇总分别为 `pre_worker.py`、`bench_pre_norm.py`、`report_l2.py`。W4A4 ACLGraph 的启动和测量方式见第 4 节。

### 独立 FP16 与早期 INT8 回放

独立 FP16 验收用单行和小批专用核覆盖小形状，采用 FP16 输入、增益及矩阵输出，以及 FP32 归约与 `rstd`。整模 A/B 的纯 Decode 走原生路径。

早期独立 INT8 RMSNorm 走混合计算。FP32 残差相加后按行取峰值，按 `s=maxabs/127` 生成整数码 `q`，整数累加 `sum(q²)`，再以 FP32 恢复实数 RMS 并乘增益，写 FP16 输出与残差。倒数尺度版本把 `eps/s²` 移到码域再求倒平方根。最快的最近偶数舍入候选按真实调用次数加权后耗时 **30.04 ms**，同组厂商 FP16 为 **25.56 ms**。

早期 INT8 实验位于 `/job/phase13-int8-round-rho-q7lBVJ/`。该目录下的实现和评测脚本为 `int8_round_rho.py`、`export_round_rho.py`、`bench_round_rho.py`、`summarize_round_rho.py`，原始运行数据在 `final/`，结果在 `final-summary.json`。

## 2. Norm+Cast 融合与下游接口

本节的融合点位于 Post-Attention Norm 与 MoE 之间。Pre-Attention Norm 使用第 1 节的单算子和 BF16 投影接口。

### W4A4 · BF16 Norm + FP16 Cast

- **生产。** 保留第 1 节的 BF16 `Y`、BF16 `R_out` 和 FP32 `rstd`，同一内核另写 `A16 = fp16(Y)`，形状为 `[M,H]`，行顺序与 `Y` 相同。Cast 的输入是已经舍入的 BF16 `Y`。
- **消费。** Router 和浮点共享专家读取 BF16 `Y`。`A16` 替代路由专家入口原有的 BF16→FP16 转换，后续沿用原有路由映射和专家实现。Gate/Up 输入在专家路径完成 Hadamard64 与动态 INT4 定标，Down 消费按 SwiGLU 合同重新定标的输出。Norm 的 FP16 写回接口只有激活张量。
- **派发与交接。** 在 910C TP4 上，融合用于符合首页条件的连续 BF16 `[16384,2048]` Post-Attention Norm。专家入口找不到对应融合缓冲时执行独立 Cast。找到缓冲后，消费层、BF16 输入步长或 FP16 缓冲形状校验失败时直接报错。

融合核复用四行块中已舍入的 BF16 `Y`，就地转换成 FP16，再将 BF16 与 FP16 分别写入连续的 HBM 缓冲。一个大块对应一个同调用的 FP16 缓冲，步长为 `[2048,1]`，由原 Cast 接点在同一层消费一次。这样省去独立 Cast 的 kernel 发射和从 HBM 重读 64 MiB BF16 `Y`。`A16` 的 64 MiB 写回仍计入融合时间。Router 和共享专家的数据来自同一份 BF16 `Y`。

| 消费步骤 | 输入、计算与输出 | 布局与尺度 |
| --- | --- | --- |
| Router / 共享专家 | BF16 `Y[M,2048]`。浮点 router 为每行产生 256 个专家 logits，FP32 Softmax 选 top‑8 并重归一化。共享专家走 BF16 投影和浮点门控，得到 BF16 `[M,2048]`。 | top‑8 ID、权重和专家分组索引按 token 对齐，保存在设备工作区。 |
| Hadamard64 / Gate、Up 输入定标 | FP16 `A16[M,2048]`，沿连续 64 列应用归一化旋转，FP16 旋转值按全行取峰值，得到有符号 INT4 `[M,2048]` 与 FP32 scale `[M]`。 | 零点 0，`s_x=FP32(maxabs/7)`，最近偶数舍入，裁剪到 `[-8,7]`。每行 1024 字节，打包为每字节两个码，等价于 256 个 32 位字。按专家重排后，同一 token 的专家副本共用行尺度。 |
| Gate、Up → SwiGLU | TP4 内每个专家的 Gate、Up 都取 128 个输出通道。两路 INT4×INT4→INT32，先乘各自静态权重 scale，组合成 FP16 `[R_e,256]`，按 Gate、Up 两段各 128 列交给向量核。 | Gate/Up 权重先离线旋转再做有符号 INT4 RTN，Down 直接离线定标。权重 scale 按专家、投影和输出通道存 FP32，TP 分片用原通道的 scale。 |
| SwiGLU → Down | Gate 乘 `s_x` 后用 FP32 算门控，Up 的 `s_x` 并入 Down 行尺度。乘积舍入至 FP16 后按本 rank 的 128 列取峰值并重定标，输出 INT4 `[R_e,128]` 及 FP32 `s_down[R_e]`。 | `s_down=FP32(s_x × s_swiglu)`。910C 后端每行 64 字节，偶数列低四位，奇数列高四位。原 mega 段内保留行尺度的步长槽位。Down 读取打包码和 scale 做 INT32 点积及反量化。 |
| 专家合并 | 各 rank 对 `[R_e,2048]` 的 Down 部分结果恢复幅值，按 token 与路由权重合并，再加共享专家并完成 TP 归并。 | 输出 BF16 `[M,2048]`，按原 token 顺序写回模型缓冲。 |

**W4A4 权重的磁盘与设备格式。** 发布检查点用 INT8 容器每字节保存一个有符号 INT4 权重码，Gate、Up 各为 `[512,2048]`，Down 为 `[2048,512]`，轴顺序为输出通道、输入通道。各投影伴随 FP32 逐输出通道 scale 和对应零 offset。运行时按 TP 分片，将合并后的 Gate/Up 与 Down 转成 K-major `[256,2048,256]`、`[256,128,2048]`，再按 `[E,N/64,K/16,16,32]` 打包到设备 HBM 的连续 FRACTAL_NZ 字节缓冲。同一字节的低四位和高四位分别存内层相邻偶数列和奇数列。每 rank 的两个 FP32 权重尺度矩阵为 `[256,256]` 和 `[256,2048]`。

该模型低比特范围是路由专家权重和两处专家激活定标。10 层全注意力的全局 Q/KV 头数分别为 16/2，头维 256，K/V 用 16 位浮点设备缓存。30 层 GDN 的卷积与递推状态沿用原浮点精度，跨 chunk 和 Decode 按请求延续。Norm/Cast 层间接口为 BF16/FP16。 [SwiGLU Stage 3 打包与尺度](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/fc7e4fd7ab24dda5a03db162220d84200807edb3/docs/swiglu-optimization-contract.md)

固定轨迹下，旧融合与新增 `X` 旁路的版本在 BF16 `Y`、BF16 `R_out`、FP32 `rstd` 和 FP16 `A16` 上均逐位一致。性能和整模精度分别见第 4、5 节。

W4A4 检查点在 `/job/model-published/`，原生专家库在 `/job/mega-original.so`。融合产物在 `/job/phase16-norm-cast-qvnXC8/kernels/fused-pipe2-native-rounding.npubin`，实测使用的接入代码在 `/job/phase31-fused-p9kbWZ/src/model_worker.py`。固定轨迹对拍见 `/job/phase31-fused-p9kbWZ/diagnostic-clean/model-requests.jsonl`。

### W8A8 · BF16 交接与动态 INT8 定标

**默认激活交接。** Post-Attention Norm 写 BF16 `Y`。Router 用 `Y` 算 top‑8，原生路由以 `quant_mode=1` 生成并重排动态 INT8 激活 `[R_e,H]` 和 FP32 scale `[R_e]`，供专家 Gate/Up 消费。仅替换 BF16 Norm 的候选沿用这条交接路径。Pre-Attention 的 QKV 接点见第 1 节。

| 消费步骤 | TP4 张量与计算 | 布局与尺度 |
| --- | --- | --- |
| Attention 前 Norm → QKV | BF16 `[M,2048]` 在 QKV 入口按 token 定标为 INT8 `[M,2048]` + FP32 行尺度。INT8 QKV 权重每 rank 逻辑 `[1280,2048]`，INT32 点积后应用激活尺度和权重尺度，写 BF16 `[M,1280]`。 | 1280 列按 1024/128/128 拆为 Q `[M,8,128]` 和 K、V 各 `[M,1,128]`。Q/K Norm 与 RoPE 在浮点路径，Attention 按自身后端合同管理 KV 页。 |
| Attention → O → Post-Attention Norm | Attention 返回 BF16 `[M,8,128]`，展平为 `[M,1024]`。O 入口定标为 INT8 + FP32 行尺度，W8A8 投影恢复到 BF16 `[M,2048]`，TP 归并后作为 `X`。 | 各阶段激活位于当前 rank 的设备缓冲。量化尺度与对应投影的输入 token 行对齐。模型残差在 BF16 层间接口传递。 |
| Router 与专家行重排 | BF16 `Y[M,2048]` 经浮点路由选 top‑8。实测 128 个专家，ID 为 INT32 `[M,8]`。原生路由物化 INT8 `[R_e,2048]`、FP32 `[R_e]`、INT32 行映射 `[R_e]`、INT64 专家计数 `[128]`。 | INT8 每码一字节、行优先，步长 `[2048,1]`，全行动态对称定标。大块测试 `R_e=131072`，单 token Decode 为 8，按专家分组而非 token 原顺序存放。 |
| Gate/Up → SwiGLU | 运行时权重视图 INT8 `[128,2048,384]`，权重 scale FP32 `[128,384]`。192 路 Gate、192 路 Up 的点积用 INT32，应用两类 scale 后走浮点 SwiGLU，生成 INT8 `[R_e,192]` + FP32 `[R_e]`。 | 384 是本 rank 的 Gate/Up 总宽。Prefill 的 16 位浮点门控接口在专家实现内部，融合核可直接衔接重新定标。SwiGLU scale 根据本次路由行的激活峰值独立生成。 |
| Down 与合并 | Down 权重运行时视图 INT8 `[128,192,2048]`，在归档 TP4 运行时以 BF16 `[128,2048]` 传入静态权重 scale。INT32 点积乘行 scale 与通道 scale，输出 BF16 `[R_e,2048]`。 | 路由权重加权、还原 token 行顺序并做 TP 归并，得到 BF16 `[M,2048]`。权重属于检查点的静态逐通道定标，SwiGLU 和专家入口的行 scale 随本次调用生成。 |

**W8A8 权重与 KV。** 检查点每个权重码占一个 INT8 字节，按输出通道保存静态 BF16 scale，例如单专家 Gate `[768,2048]` 配 `[768,1]`，Down `[2048,768]` 配 `[2048,1]`。设备适配器在 TP 分片和专家堆叠后按上表的 K-major 视图交给 grouped GEMM，并按内核入口选择原 BF16 或扩为 FP32 的尺度。Phase 33–37 的 Norm 对照使用同一 W8A8 检查点和 BF16 KV。团队 910C 冻结 C8 Attention 路径另外规定，将 K、V 两套设备页按层、头内通道校准为 INT8，以 `maxabs/127` 生成 BF16 scale，KV 页物理布局和读写由 Attention 后端负责。 [团队 W8A8 Attention 与 KV 合同](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/main/docs/qwen3-w8a8-contract.md#attention-与-kv-缓存)

W8A8 检查点在 `/job/phase33-w8a8-ghA9mx/checkpoint/`，两种检查点的权重头信息在 `/job/phase36-rmsnorm-quality-n8V6Ar/layout-evidence.json`。W8A8 运行时张量的形状、步长和消费接点在 `/job/phase33-w8a8-ghA9mx/final/runtime.json`，逐形状路由耗时在同目录的 `routing-shapes.csv`。

**预量化融合候选。** 保留 BF16 `Y` 给 router，在 Norm 端从同一个已舍入的 `Y` 按 token 生成有符号 `Q[M,H]` 和 FP32 `S[M]`，使用对称定标、零点 0。标度覆盖完整 hidden 行。

```text
V       = fp32(Y)
peak    = max(abs(V), axis=hidden)
S       = round_fp32(peak / 127)
divisor = where(S == 0, 1.0, S)
Q       = int8(clip(round_to_nearest_even(fp32(V / divisor[:, None])), -127, 127))
V_hat   = fp32(Q) * S[:, None]
```

scale 除法按最近偶数正确舍入至 FP32，码值计算使用 FP32 除法和最近偶数取整。全零行输出零码和零 scale。910C 接入用 `quant_mode=-1` 消费同一 rank、层和调用生成的预量化结果。同一 token 只定标一次，各专家副本的码和 scale 用同一 token→专家行映射重排，保留原路由的专家顺序、重排索引和专家计数。没有预量化缓冲时沿用原生路由。已有缓冲时，实验实现校验当前 BF16 `Y` 的地址和原生路由参数，校验失败直接报错。以原生路由输出为兼容参考，直接替换成通用 `npu_dynamic_quant` 时，实测存在相差 1 的码值。

候选核按以下顺序执行。第一步沿用 BF16 单算子的四行归约并写出 `Y`。第二步按 256 列分块重读 `Y` 求每行峰值，用非负 BF16 峰值的位编码查表获得正确舍入的 FP32 scale。第三步再按 256 列重读，用 FP32 除法、舍入和裁剪生成 INT8，按原 token 顺序写出。大块的 INT8 矩阵为 32 MiB，scale 是连续 FP32 `[16384]`、64 KiB。实现将 128 KiB 的只读查表数据与 scale 输出合用一个设备参数，路由只消费 scale 的有效区间。独立 INT8 缓冲及 scale 视图与对应 BF16 `Y` 同步交接一次。

单行版本降低了 UB 用量，但变动了浮点归约顺序，200 个抽样点有 32 个改变 top‑8。保留四行归约后，512 列版本需要 2,031,872 bit UB，高于实测可用的 1,572,864 bit。已通过校验的实现用 256 列和一级缓冲适配 UB，写回和重读占据主要新增时间。

四行归约候选在 200 个真实点上通过逐位校验，覆盖 `Y`、`R_out`、`rstd`、top‑8 和重排后的码、scale、索引及专家计数。两次重读 BF16 `Y` 的开销超过预量化节省的路由时间，性能见第 4 节。现阶段将此路径保留为实验候选。

预量化实验在 `/job/phase35-w8a8-eHK9JM/`。以下路径以该目录为基准。

| 用途 | 文件位置 |
| --- | --- |
| 原型、模型接入与评测代码 | `src/bounded_tile_quant.py`、`src/single_row_quant.py`、`src/quant_worker.py`、`src/fusion_bench.py`、`src/report_fusion.py` |
| 编译结果和 256 列候选产物 | `bounded-lut/compile-results.json`、`bounded-lut/tle-chunk256-pipe1.npubin` |
| 单行对照与四行候选的原始记录 | `fusion-test/waves.jsonl`、`fusion-lut/config.json`、`fusion-lut/waves.jsonl`、`fusion-lut/traces/` |
| 四行候选对拍及计时汇总 | `lut-results/fused-correctness.csv`、`lut-results/fused-device.csv`、`lut-results/fused-device-pairs.csv`、`lut-results/summary.json` |

## 3. 跨芯片量化范围、数值接口与对拍

| 对象 | Qwen3.6 W4A4 Hadamard64 | Qwen3 W8A8 |
| --- | --- | --- |
| Norm 与层间残差 | 前后置 Norm 均用 FP32 残差相加、平方和及 `rstd`，按第 1 节的舍入点交付 BF16 `Y` 和 `R_out`。后置融合可同时交付同形状 `FP16(Y)`。 | 前后置均使用相同的浮点配方和 BF16 交付，`gamma` 取对应的检查点权重。前置的 `Y` 接 QKV，后置的 `Y` 接 router 和专家路由。 |
| 投影权重 | Attention 与 GDN 输入投影为浮点。路由专家 Gate、Up、Down 为静态对称 INT4，权重 scale 按专家、投影及输出通道保存。Gate/Up 的权重与对应激活使用相同的 Hadamard64 通道块。 | QKV、O 和专家投影使用静态对称 INT8，权重 scale 按输出通道保存，专家之间各自保存。 |
| 投影激活 | Attention 与 GDN 直接消费前置 Norm 的 BF16。专家侧在 Hadamard64 后按完整 token 隐藏行动态定标，在 SwiGLU 后按约定的 Down 输入通道片段再次定标。两次均从 FP16 产生 INT4 码与 FP32 scale。 | QKV、O 及路由专家输入按行动态定标。SwiGLU 在约定的 16 位浮点舍入后再次定标。各点产出有符号 INT8 码和 FP32 scale。 |
| KV 或递推状态 | Attention 使用 16 位浮点 K/V，GDN 状态沿用模型浮点精度。 | 本文实测整模配置使用 BF16 KV。启用团队 C8 Attention 配置时，由 Attention 后端生产和消费独立的 INT8 KV 码与 scale。 |

W4A4 的 Hadamard64 沿隐藏维的连续 64 列应用归一化旋转，块内系数为 `(-1)^popcount(i & j) / 8`，其中 `i,j=0…63`。权重离线旋转和激活在线旋转使用相同的原始通道编号及分块。

对称激活定标先在约定的浮点精度舍入，再按规定通道求 `m=max(abs(v))`。INT4 用 `s=FP32(m/7)`、码域 `[-8,7]`，INT8 用 `s=FP32(m/127)`、码域 `[-127,127]`。两者零点均为 0。在 FP32 中计算 `v/s`，按最近偶数取整后裁剪。全零行直接写零码和零 scale。消费者按 `FP32(q) × s` 恢复幅值。下表标出这一定义在哪些接口生效，以及现有实机对拍使用的参考。

### 生产者、舍入点和参考版本

| 接口 | 生产者 → 消费者 | 通道范围、舍入与参考 |
| --- | --- | --- |
| W4A4 Norm → Cast | Post-Attention Norm 交付 BF16 `Y[M,H]`，Cast 交付同 token 顺序的 FP16 `A16[M,H]` 给 Hadamard64 入口 | 固定同一次 Norm 生成的 BF16 `Y`，对 `Y` 执行独立 BF16→FP16 Cast 得到逐位参考。定标发生在随后 Hadamard64 的 FP16 结果上，专家库的码和尺度按冻结版本或所选 SwiGLU 精度规格单独对拍。 |
| W8A8 Pre-Attention Norm → QKV | Norm 交付 BF16 `Y[M,H]`，原生 QKV 入口按完整 token 行生成 INT8 `[M,H]` 和 FP32 `[M]` | 从已舍入的 BF16 `Y` 定标。对比原生 Norm 和候选时，在实际 QKV GEMM 入口抓取两臂的码和尺度，各自按 `FP32(q) × s` 恢复后做整张量相对 L2。逐位码、尺度和 scale 单元素误差单列诊断。 |
| W4A4 Pre-Attention Norm → Attention / GDN | 同一 BF16 `Y[M,H]` 供全 Attention QKV，或同时供 GDN QKVZ 与 BA | 以同权重、同投影配置的原生 Norm 为参考，分别对拍 Norm `Y` 和实际 BF16 投影输出。各投影用自身完整逻辑张量计算相对 L2。 |
| W8A8 Post-Attention Norm → 原生路由 | Norm 交付 BF16 `Y[M,H]`，`MoeInitRoutingCustom(quant_mode=1)` 产生并重排 INT8 `[R_e,H]` 和 FP32 `[R_e]` | 固定已舍入的 BF16 `Y` 与 top‑8，量化范围为完整隐藏行。Phase 34 归档的原生路由输出是当前 910C 兼容参考。 |
| W8A8 Norm+INT8 实验候选 → 直通路由 | 候选从已舍入的 BF16 `Y` 生成 `Q[M,H]` 与 `S[M]`，`quant_mode=-1` 只执行行重排 | 按完整 token 隐藏行计算尺度，FP32 商最近偶数取整。对同一 BF16 `Y` 和同一 top‑8，以原生 `quant_mode=1` 的码、尺度、索引、计数为逐位参考。实测通用 `npu_dynamic_quant` 每组有 360 个重排码相差 1，尺度也有差异。 |

W4A4 的 Phase 31/36 实测使用原生专家库，SHA‑256 为 `f032a3996a4c868f60fd5dfb519ff6a39c8d9a67a0291c54dd3bd3bda8db8f0f`，指纹记录在 `/job/phase31-fused-p9kbWZ/results-final/summary.json`。W8A8 兼容配置在 `/job/phase34-w8a8-nMPHSC/aot/config.json` 和 `/job/phase35-w8a8-eHK9JM/abc/config.json`。BF16 Norm 候选二进制 SHA‑256 为 `37a2cfa732633a9695d9d076fc95b958e4dd750d8de572e310587910eb3fb2ce`，预量化候选为 `85aad6b5d3f5b79d9a5b00745c0d516cd787c18af6e5763cdaef903f20bdb59f`。上表的逐位结论按冻结版本和对应输入解释。更换原生路由、Cast 或专家库时，按各自边界重新对拍。

原生路由的探测代码在 `/job/phase34-w8a8-nMPHSC/aot-src/routing_probe.py`。12 处真机原生路由与直通的比较在 `/job/phase34-w8a8-nMPHSC/aot-results/routing-live.json`，对应运行记录在 `/job/phase34-w8a8-nMPHSC/aot/waves.jsonl`。

### 张量轴、分片与路由行映射

| 逻辑对象 | 必须保留的索引关系 |
| --- | --- |
| Norm `[M,H]`、增益 `[H]`、`rstd[M,1]` | 第 0 轴是 token，第 1 轴是模型隐藏通道，`rstd` 与输入 token 同序。隐藏维分片时先合并同一 token 的各片 FP32 平方和，再除以全局 `H`，每片使用同一个 `rstd`。 |
| token 码 `Q[M,H]` 与 scale `S[M]` | `S[t]` 对应 `Q[t,:]`。需要全行定标时先合并各片峰值，再按同一个尺度定标。Hadamard64 块按原始通道编号对齐，分片跨块时完整计算该块再写各片。 |
| 路由行 `[R_e,H]` 与 scale `[R_e]` | 在当前 TP4 已展开的路由中，原槽位 `j=t×K+k` 表示 token `t` 的第 `k` 个 top‑K 结果。行映射 `P[j]` 是该槽位在专家分组后的目的行。将 `Q[t,:]` 和 `S[t]` 同时写入目的行 `P[j]`。合并阶段用同一个 `P[j]` 取专家结果，并乘原槽位的路由权重。每个专家的计数等于其分组行数，计数之和为 `R_e`。 |
| W4A4 Down 输入与权重尺度 | 910C TP4 的 128 列是每个 rank 实际单独定标的连续通道片段，整个专家的 SwiGLU 宽度为 512。对拍该配置时固定原来的四个片段边界。改动边界时重新生成对应的参考码和尺度，分别反量化部分点积再求和。静态权重尺度始终按原专家、投影和输出通道索引。 |

后端可选择设备打包、步长、分块、缓存和融合方式。移植两处 Norm 时先按第 1 节对齐残差轴、完整隐藏维 FP32 归约和 BF16 舍入点，再按生产者与消费者的边界对拍。逻辑轴、解包码与对应尺度须保持一致的含义。对 L2 旁路等物理地址优化，还要验证普通地址消费者读取的残差与原生一致。要求兼容冻结 910C 路由时，还需匹配该版本组内顺序和返回的索引。上表的 `P` 对应实测路由的 `row_idx_type=0`，其他方向的后端索引应在交接处换算成等价的取值关系。

### 数值边界样例

- **零残差。** 取 `H=2048`、`eps=1e-6`，令一行的 `X=R=0`、`gamma=1`。预期 `Y`、`R_out` 与可选的 FP16 `A16` 均为零，`rstd` 为参考的 `rsqrt(FP32(1e-6))`，约 1000。启用预量化时，预期该行 INT8 码和 FP32 scale 均为零。
- **舍入中点与重排。** INT8 定标输入为两个已舍入的 BF16 token 行，前五列分别为 `[127, 2.5, 1.5, -2.5, -1.5]` 和 `[254, -7, 5, 7, -5]`，其余列补零。预期 scale 为 `[1,2]`，码的前五列分别为 `[127,2,2,-2,-2]` 和 `[127,-4,2,4,-2]`。用逻辑样例 `K=2`、专家 ID `[[1,0],[0,1]]`，采用专家 ID 升序且组内保持原槽位顺序，得到 `P=[2,0,1,3]`。专家行的来源 token 为 `[0,1,0,1]`，scale 为 `[1,2,1,2]`，专家计数为 `[2,2]`。INT4 中点用输入 `[7,2.5,1.5,-2.5,-1.5]`，预期 `s=1`、`q=[7,2,2,-2,-2]`。

### 对照与通过条件

独立参考使用 PyTorch 显式执行第 1 节的 FP32 运算和 BF16 舍入点，以及第 3 节的 FP32 定标公式。相对 L2 定义为 `||actual-ref||₂ / ||ref||₂`，按**一次调用、同一输出张量的完整逻辑元素**计算。每次调用分别判定，并记录逐行最大值用于定位。参考整张量或测试的零行全零时，直接检查对应输出为零。对恢复值同时按各自码和尺度反量化后比较，参考为同精度、同定标定义的恢复值。

| 对照 | 通过条件与证据 |
| --- | --- |
| **独立参考 · 算子数值** | `Y` 和量化恢复值的相对 L2 各严格低于 **1%**，`R_out` 逐位一致。BF16 `rstd` 取逐行最大相对误差，评审暂定 **≤0.4%**，沿用 910C W8A8 原生兼容筛选的数值。确定性定标同时核对解包码和 FP32 尺度，固定整数操作数时 INT32 点积逐元素一致。当前实机报告中的 FP16/BF16 Norm 误差来自下述原生对照，独立参考的实机矩阵待补。 |
| **原生兼容 · Norm 输出** | Phase 30/33 FP16 回放以同卡原生 FP16 为参考，历史筛选的 `Y`/最大 `rstd` 相对误差上限分别为 `M=16384` 时 **1.5% / 3.0%**，小批时 **0.2% / 0.1%**。Phase 34 W8A8 后置 BF16 筛选采用 **0.2% / 0.4%**，并要求输出有限、`R_out` 逐位相同。实测 BF16 的 200 个抽样点中，残差全部逐位一致，`Y` 和 `rstd` 按容差通过。 |
| **原生兼容 · 前置 Norm 和投影** | Phase 37 要求每次调用的 BF16 `Y` 和表列投影张量的相对 L2 各严格 **<1%**，`R_out` 及其普通地址原生消费者输出逐位一致。W8A8 检查 QKV 反量化输入，W4A4 检查实际投影输出。`rstd` 在三臂抽样中用于定位差异。逐 rank 累计 Norm 设备耗时加速另须 **≥1.2×**。 |
| **原生兼容 · 后置消费接口** | W4A4 固定 BF16 `Y` 时，`A16` 与独立 Cast 逐位相同。W8A8 的仅 Norm 候选按上表的 Norm 输出口径比较 `Y`。预量化候选先与仅 Norm 候选对齐 `Y`、残差、`rstd` 和 top‑8，再以该 `Y` 和 top‑8 对比原生动态定标与直通路径。后一步的码、FP32 尺度、重排索引和专家计数逐位比较。 |
| **整模质量 · 默认启用** | 固定检查点、KV 配置和原生专家库，以同位置的原生 Norm 对候选做 A/B。前置优化的 A/B 两臂使用相同后置路径。按第 5 节指定任务与并发分别检查配对 95% 区间上限。每组上限均 **≤** 团队确认的增量掉点门槛时，该候选才通过对应配置的质量验收。门槛当前待定。 |

## 4. 昇腾 910C TP4 性能实测

| 验证项 | 当前证据与结论 |
| --- | --- |
| **FP16 回放** | 两种轨迹、两个并发档的逐 rank 累计比较均达到历史 1.2× 筛选目标。按任务书的精确时间比 `T_优化/T_厂商≤0.83` 复核，这批 FP16 回放也均满足该时间比。纯 Decode 优化只验证了独立 FP16 核。 |
| **910C 后置 Norm 接入** | W4A4 Norm+Cast 与 W8A8 BF16 Norm 的收益来自大块 Prefill 和命中形状的混合步。整模纯 Decode 走原生路径。 |
| **910C 前置 Norm 接入** | 两款模型的 AOT L2 旁路通过 Phase 37 算子验收，均在 ACLGraph 下测得增量端到端收益。四并发整波 P50 加速 W8A8 为 **1.008×**、W4A4 为 **1.009×**。W8A8 数据使用 BF16 KV，冻结 C8 INT8 KV 配置的收益与精度需对应配置验证。 |
| **任务书低比特验收** | 仍需对应 4-bit、8-bit 算子路径的格式、独立同精度参考和同卡计时证据，按 `T_优化/T_厂商≤0.83` 判定。现有结果归入 FP16 回放及 910C 浮点 Norm/融合接入。 |

### 单算子 FP16 同卡验收

使用同一组真实上游输入准备 FP16 缓冲，固定输入和 token 轨迹，对比厂商 `aclnnAddRmsNorm` 与优化的 FP16 Add+RMSNorm。时间为每个 rank 在一波请求中累计的 kernel 设备耗时，再对各轮取平均。表内范围来自四个 rank，加速比先在同 rank 上相除。W4A4 和 W8A8 行分别使用各自模型的真实调用轨迹。

| 调用轨迹 | 并发 | 厂商 FP16（ms/波/rank） | 优化 FP16（ms/波/rank） | 同 rank 加速 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.6 W4A4 Hadamard64 | 1 | 23.366–23.872 | 17.798–18.021 | 1.312–1.325× |
| Qwen3.6 W4A4 Hadamard64 | 4 | 71.372–71.722 | 53.456–54.813 | 1.308–1.337× |
| Qwen3 W8A8 | 1 | 27.895–28.218 | 20.839–21.202 | 1.316–1.351× |
| Qwen3 W8A8 | 4 | 84.429–85.718 | 62.687–63.394 | 1.332–1.364× |

W8A8 轨迹的 540 个原生 FP16 对照抽样点中，`Y` 最大相对 L2 为 **0.134%**，`rstd` 最大相对误差为 **0.343%**。真实 BF16 原生对照的 200 个抽样点中，`Y` 最大相对 L2 为 **0.00146%**，`rstd` 最大相对误差为 **0.0000251%**。两组的抽检残差各自逐位一致。

| 实验 | 服务器代码、原始数据和结果 |
| --- | --- |
| W4A4 轨迹 FP16 | `/job/phase30-fp16-wooQJs/` 下，单请求用 `src/bench.py`、`src/worker.py`、`src/report.py`，四并发用 `c4-src/` 下的对应文件。单请求结果为 `verify-inputs-write/summary.json`，四并发结果为 `c4-verify/summary.json`。两组各自的配置、波次和设备跟踪在同目录的 `config.json`、`waves.jsonl`、`traces/`。逐阶段和逐形状记录见对应的 `summary.json`。 |
| W8A8 轨迹 FP16 | `/job/phase33-w8a8-ghA9mx/` 下，代码为 `src/w8_bench.py`、`src/w8_worker.py`、`src/w8_report.py`。原始输入和跟踪在 `first/prompt-tokens.json`、`first/waves.jsonl`、`first/traces/`，运行配置为 `first/config.json`。结果为 `final/acceptance.csv`、`final/fp16-shapes.csv`、`final/quality.csv`。 |

#### 逐 rank 的 Prefill、混合步与 Decode

TP4 的四个 rank 编号为 0–3。每格为厂商 FP16 → 优化 FP16 的算子平均单次设备耗时（**µs/次**），括号内为同 rank、同阶段的加速比，按未舍入的厂商耗时除以优化耗时计算。各阶段按实际调用次数对输入形状加权，混合步独立统计。调用次数为每个 rank、每波、每臂的次数。

| 调用轨迹 | 并发 | 阶段 | 调用次数 | rank 0 | rank 1 | rank 2 | rank 3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| W4A4 | 1 | 纯 Prefill | 80 | 184.36 → 137.03（1.345×） | 189.45 → 136.77（1.385×） | 183.60 → 136.05（1.350×） | 182.03 → 135.41（1.344×） |
| W4A4 | 1 | 纯 Decode | 5120 | 1.73 → 1.37（1.261×） | 1.70 → 1.38（1.231×） | 1.72 → 1.36（1.263×） | 1.72 → 1.36（1.264×） |
| W4A4 | 4 | 纯 Prefill | 80 | 186.46 → 137.14（1.360×） | 186.29 → 136.10（1.369×） | 186.78 → 138.92（1.345×） | 186.49 → 135.59（1.375×） |
| W4A4 | 4 | 混合步 | 280 | 160.49 → 118.22（1.358×） | 160.30 → 117.28（1.367×） | 160.56 → 119.61（1.342×） | 160.27 → 116.92（1.371×） |
| W4A4 | 4 | 纯 Decode | 5120 | 2.32 → 2.00（1.157×） | 2.26 → 1.96（1.154×） | 2.31 → 1.99（1.157×） | 2.28 → 1.93（1.182×） |
| W8A8 | 1 | 纯 Prefill | 96 | 183.25 → 133.19（1.376×） | 184.88 → 131.19（1.409×） | 184.86 → 130.90（1.412×） | 185.97 → 132.05（1.408×） |
| W8A8 | 1 | 纯 Decode | 6144 | 1.68 → 1.37（1.224×） | 1.69 → 1.37（1.238×） | 1.69 → 1.35（1.258×） | 1.69 → 1.37（1.229×） |
| W8A8 | 4 | 纯 Prefill | 96 | 182.92 → 133.09（1.374×） | 184.39 → 131.37（1.404×） | 184.54 → 130.88（1.410×） | 185.61 → 132.20（1.404×） |
| W8A8 | 4 | 混合步 | 336 | 158.02 → 114.52（1.380×） | 159.31 → 113.10（1.409×） | 159.57 → 112.68（1.416×） | 160.36 → 113.71（1.410×） |
| W8A8 | 4 | 纯 Decode | 6144 | 2.24 → 1.98（1.135×） | 2.32 → 1.96（1.181×） | 2.32 → 2.08（1.114×） | 2.28 → 1.98（1.154×） |

### Post-Attention · BF16 单算子与 Norm+Cast

形状均为 `[16384,2048]`。每格为原生 → 优化的设备耗时，按每个 rank 的单次平均计，单位为 **µs/次**。W4A4 计原生 BF16 Norm 与独立 Cast 的设备耗时之和，对比融合。W8A8 计原生 `AddRmsNormBias` 与仅替换 BF16 Norm 的设备耗时，两臂使用相同的原生路由和动态 INT8 定标。

| 模型 | 并发 | 阶段 | 调用次数/波/rank | rank 0 | rank 1 | rank 2 | rank 3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| W4A4 | 1 | 纯 Prefill | 80 | 399.51 → 204.57 | 399.51 → 202.40 | 395.04 → 202.77 | 398.05 → 205.50 |
| W4A4 | 4 | 纯 Prefill | 80 | 399.16 → 204.58 | 399.42 → 202.66 | 395.17 → 202.97 | 397.50 → 205.25 |
| W4A4 | 4 | 混合步 | 240 | 399.40 → 204.73 | 399.33 → 202.53 | 395.34 → 202.78 | 397.96 → 205.49 |
| W8A8 | 1 | 纯 Prefill | 96 | 368.18 → 181.65 | 366.24 → 181.52 | 363.72 → 182.72 | 365.19 → 181.29 |
| W8A8 | 4 | 纯 Prefill | 96 | 368.93 → 181.57 | 366.49 → 181.72 | 363.67 → 182.82 | 365.09 → 181.30 |
| W8A8 | 4 | 混合步 | 288 | 361.74 → 182.47 | 360.51 → 182.29 | 357.17 → 183.53 | 359.43 → 181.97 |

W4A4 单请求纯 Prefill 的原生 Norm 为 346.10–348.82 µs/次，独立 Cast 为 48.93–51.32 µs/次。从 Norm 启动到路由专家 FP16 输入就绪为 **478.48–484.48 → 278.46–281.83 µs/次**。所有实测阶段的 Norm 与 Cast 设备时间合计加速 1.94–1.97×，到专家输入就绪加速 1.71–1.74×。W8A8 的 BF16 Norm 单算子在实测阶段加速 1.946–2.032×，单请求纯 Prefill 从 Norm 启动到专家输入就绪为 **1337.72–1347.30 → 1151.26–1154.20 µs/次**，对应加速 1.160–1.167×。

整模替换在纯 Decode 走原生路径。W8A8 原生 BF16 Norm 的独立 Decode 参考记录，每波每 rank 为 6144 次调用，按 rank 0–3 顺序，单请求累计设备耗时为 **12.943 / 12.841 / 12.890 / 12.768 ms**，4 并发为 **15.572 / 15.625 / 15.621 / 15.572 ms**。小批 FP16 专用核的收益按上节独立验收口径列报。

| 实验 | 服务器代码、原始数据和结果 |
| --- | --- |
| W4A4 Norm+Cast 设备计时 | `/job/phase31-fused-p9kbWZ/` 下，代码为 `src/bench.py`、`src/report.py`。原始记录在 `diagnostic-clean/model-requests.jsonl`、`diagnostic-clean/model-traces/`，逐 rank 报表为 `results-diagnostic/device-phase-rank.csv`、`results-diagnostic/device-paired-deltas.csv`。 |
| W8A8 BF16 Norm 设备计时及对拍 | `/job/phase34-w8a8-nMPHSC/` 下，评测代码为 `aot-src/ab_bench.py`、`aot-src/ab_report.py`，波次和设备跟踪在 `aot/waves.jsonl`、`aot/traces/`，结果为 `aot-results/phase-shapes.csv`、`aot-results/comparison.csv`、`aot-results/quality.csv`。原生 Decode 参考值来自 `/job/phase33-w8a8-ghA9mx/final/native-shapes.csv`。 |

### Post-Attention · 端到端时延

每个模型沿用自己的检查点与专家实现。输入 32,768 token，首 token 后执行 128 步 Decode。单请求 18 个配对轮次，4 并发 12 个配对波次。每个时间格为 **P50 / P95**。TTFT 为入队到首 token，TPOT 为首 token 后每输出 token 的平均时间。请求总耗时和整波耗时分别按请求及按整波统计，单位均为 ms。

| 模型 | 并发 | 指标 | 原生 | 优化 |
| --- | ---: | --- | ---: | ---: |
| W4A4 | 1 | TTFT | 1061.61 / 1065.77 | 1049.00 / 1052.41 |
| W4A4 | 1 | TPOT（ms/token） | 14.46 / 14.54 | 14.47 / 14.55 |
| W4A4 | 1 | 请求总耗时 | 2914.16 / 2922.44 | 2902.41 / 2913.85 |
| W4A4 | 4 | TTFT | 3124.80 / 4373.31 | 3087.38 / 4326.21 |
| W4A4 | 4 | TPOT（ms/token） | 26.19 / 41.83 | 26.06 / 41.55 |
| W4A4 | 4 | 请求总耗时 | 6476.29 / 6519.33 | 6425.75 / 6472.73 |
| W4A4 | 4 | 整波耗时 | 6520.24 / 6536.61 | 6470.61 / 6480.81 |
| W8A8 | 1 | TTFT | 1340.95 / 1343.45 | 1322.33 / 1323.51 |
| W8A8 | 1 | TPOT（ms/token） | 14.90 / 14.99 | 14.91 / 15.06 |
| W8A8 | 1 | 请求总耗时 | 3248.68 / 3260.83 | 3231.37 / 3249.32 |
| W8A8 | 4 | TTFT | 3831.19 / 5317.91 | 3775.98 / 5244.98 |
| W8A8 | 4 | TPOT（ms/token） | 29.16 / 48.08 | 29.00 / 47.66 |
| W8A8 | 4 | 请求总耗时 | 7563.08 / 7605.28 | 7490.16 / 7532.23 |
| W8A8 | 4 | 整波耗时 | 7605.85 / 7618.52 | 7532.83 / 7544.38 |

逐轮先相减再取中位数，W4A4 的单请求总耗时节省 **12.80 ms**，4 并发整波节省 **48.53 ms**。W8A8 分别节省 **18.66 ms** 和 **70.17 ms**。W8A8 预量化融合相较仅优化 BF16 Norm，路由约省 120–130 µs/次，Norm 启动到专家输入就绪的耗时由 **1.146–1.156 ms/次**增至 **2.389–2.417 ms/次**。4 并发整波 P50/P95 从 **7532.83 / 7544.38 ms** 变为 **8023.35 / 8129.97 ms**，同轮配对中位耗时增加 **490.32 ms**。

W4A4 端到端与上表设备计时共用 `/job/phase31-fused-p9kbWZ/src/` 下的评测及汇总代码。32K 输入 token 在 `/job/phase5-moe-20261204/model-native-16k/prompt-32768.json`，设备跟踪使用的固定生成轨迹在 `/job/phase29-time-split-I21Vgk/diagnostic/diagnostic.jsonl`。请求原始记录在 `/job/phase31-fused-p9kbWZ/measure-clean/model-requests.jsonl`，结果位于 `/job/phase31-fused-p9kbWZ/results-final/`，文件为 `summary.json`、`per-request.csv`、`per-wave.csv`。

W8A8 端到端三臂实验在 `/job/phase35-w8a8-eHK9JM/`。该目录下，代码为 `src/bench_e2e.py`、`src/graph_worker.py`、`src/report_e2e.py`。原始配置、波次和冒烟预测为 `abc/config.json`、`abc/waves.jsonl`、`abc/quality-smoke.jsonl`。结果目录为 `abc-results/`，包含 `summary.json`、`percentiles.csv`、`paired-summary.csv`、`paired-rounds.csv`、`per-request.csv`、`per-wave.csv` 和 `aclgraph.csv`。

### Pre-Attention · BF16 单算子与投影链路

Phase 37 使用物理卡 4–7，重放 32K Prefill 加 128 步 Decode 的固定输入和 token 历史。两款模型均在各自的后置优化配置上，逐一测量原生前置 Norm、普通地址 AOT 和 L2 旁路 AOT。每个并发档、每臂交错跑三轮。并发 1 的大块命中均来自纯 Prefill，并发 4 另命中混合步，纯 Decode 的替换命中为 0。

每格为原生 → AOT L2 旁路的三轮平均累计 Norm 设备耗时，单位为 **ms/波/rank**。括号内为同 rank 的加速比。调用数分列纯 Prefill 与混合步。

| 模型 | 并发 | 纯 Prefill / 混合步调用数 | rank 0 | rank 1 | rank 2 | rank 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A8 | 1 | 94 / 0 | 32.445 → 17.096（1.898×） | 32.403 → 17.138（1.891×） | 32.773 → 17.147（1.911×） | 32.755 → 17.252（1.899×） |
| W8A8 | 4 | 94 / 282 | 129.812 → 68.380（1.898×） | 129.651 → 68.538（1.892×） | 131.048 → 68.587（1.911×） | 130.977 → 69.001（1.898×） |
| W4A4 | 1 | 78 / 0 | 27.740 → 15.001（1.849×） | 27.862 → 14.787（1.884×） | 27.422 → 14.991（1.829×） | 27.679 → 14.956（1.851×） |
| W4A4 | 4 | 78 / 234 | 111.055 → 60.009（1.851×） | 111.412 → 59.139（1.884×） | 109.783 → 59.959（1.831×） | 110.755 → 59.840（1.851×） |

下表取两档并发、四个 rank 与有命中阶段的单次平均耗时范围，单位为 **µs/次**。投影链路由 Norm 启动计到投影完成，W8A8 包含原生动态定标，GDN 计到 QKVZ 和 BA 两路均完成。

| 路径 | Norm 原生 / 普通地址 AOT / L2 旁路 AOT | 到投影完成 原生 → L2 旁路 AOT |
| --- | ---: | ---: |
| W8A8 · QKV | 344.72–348.65 / 188.83–190.51 / 181.85–183.59 | 630.37–635.84 → 465.47–466.97 |
| W4A4 · 全 Attention QKV | 351.57–357.01 / 211.51–212.42 / 189.34–192.96 | 927.68–931.46 → 749.55–754.67 |
| W4A4 · GDN QKVZ/BA | 351.56–357.27 / 210.85–212.16 / 189.53–192.25 | 1032.64–1042.67 → 852.31–860.44 |

地址对照另用厂商 `aclnnAddRmsNormBias` 保持原生算术，只改变 L2 访问地址。Norm 耗时下降 **1.7%–1.9%（W8A8）**、**3.1%–3.4%（W4A4）**。表中 AOT 的总体加速包含内核实现替换与旁路两项变化。

设备计时归档位于 `/job/phase37-pre-norm-oYipke/`。AOT 三臂原始配置、波次和设备跟踪在 `w8-measure/`、`w4-measure/`，逐阶段及逐 rank 结果在 `w8-measured-results/timings.csv`、`w4-measured-results/timings.csv`。原生算术地址对照在 `w8-exact/`、`w4-exact/`，汇总在 `w8-exact-results/`、`w4-exact-results/`。评测和汇总代码在 `src-exact/`。逐 rank 累计验收结果在同一实验根下的 `l2-audit-tDqKT9/w8-report/speedups.csv`、`l2-audit-tDqKT9/w4-report/speedups.csv`。

### Pre-Attention · 增量端到端时延

A 使用原生前置 Norm，B 只增加前置 Norm 的 AOT L2 旁路。两臂分别固定 W8A8 后置 BF16 Norm 或 W4A4 后置 Norm+Cast，沿用各自的路由、投影与 KV 配置。关闭 profiler，单请求跑 18 个配对轮次，4 并发跑 12 个配对波次。各臂用相同输入和生成设置独立生成 token。P50/P95 在各臂独立计算，配对中位差先逐轮算 `A−B` 再取中位数，正值表示节省。表中耗时均为 ms。

| 模型与执行模式 | 并发 | 指标 | A P50 / P95 | B P50 / P95 | 配对中位节省 |
| --- | ---: | --- | ---: | ---: | ---: |
| W8A8 · ACLGraph | 1 | TTFT | 1322.98 / 1325.52 | 1307.46 / 1309.21 | 15.69 |
| W8A8 · ACLGraph | 1 | 请求总耗时 | 3209.42 / 3214.69 | 3192.72 / 3200.66 | 17.05 |
| W8A8 · ACLGraph | 4 | TTFT | 3777.14 / 5247.66 | 3731.12 / 5186.79 | 42.81 |
| W8A8 · ACLGraph | 4 | 整波耗时 | 7545.00 / 7550.79 | 7486.24 / 7491.63 | 57.85 |
| W4A4 · ACLGraph | 1 | TTFT | 1048.64 / 1050.05 | 1034.72 / 1038.13 | 14.23 |
| W4A4 · ACLGraph | 1 | 请求总耗时 | 2908.52 / 2912.68 | 2895.85 / 2901.43 | 13.13 |
| W4A4 · ACLGraph | 4 | TTFT | 3085.92 / 4324.76 | 3045.32 / 4268.38 | 37.83 |
| W4A4 · ACLGraph | 4 | 请求总耗时 | 6438.87 / 6484.96 | 6384.13 / 6428.04 | 55.38 |
| W4A4 · ACLGraph | 4 | 整波耗时 | 6486.75 / 6491.69 | 6429.75 / 6437.79 | 56.48 |

两款模型四并发整波均为 **12/12** 波改善，对应的整波 P50 增量加速分别为 **1.008×（W8A8）** 和 **1.009×（W4A4）**。W4A4 的单请求总耗时 **18/18** 轮改善。两款模型在正式测速中均验证了四个 rank 的纯 Decode 实际图重放，每臂每 rank 在并发 1、4 分别重放 2304、1536 次。

W4A4 在启动 Python 前设置 `W4A4_GRAPH_STREAM_MODE=current`，将 `/job/phase2-graph-20261203/` 加入 `PYTHONPATH`，由 `sitecustomize.py` 将 MoE 的流绑定到 `torch.npu.current_stream`。四个 rank 均以 `FULL_DECODE_ONLY` 成功捕获 batch 1、2、4。先对 A 跑两档并发短测，再启用 B。每臂、每档短测的每个 rank 均实际调用 `NPUGraph.replay()` 128 次，B 的前置 AOT 每波每 rank 在并发 1、4 分别命中 78、312 次。

W8A8 端到端归档在 `/job/phase37-pre-norm-oYipke/l2-audit-tDqKT9/`。该目录下，代码为 `src/bench_e2e.py`、`src/e2e_worker.py`，原始配置和波次在 `w8-e2e/config.json`、`w8-e2e/waves.jsonl`，报告在 `w8-e2e-report/`。

W4A4 ACLGraph 归档在 `/job/phase37-pre-norm-oYipke/w4-graph-n8oNWn/`。启动、评测和接入代码为 `run.sh`、`src/bench_e2e.py`、`src/e2e_worker.py`，汇总代码在 `/job/phase35-w8a8-eHK9JM/src/report_e2e.py`。原始配置、波次和捕获日志为 `ab/config.json`、`ab/waves.jsonl`、`ab.log`，报告在 `ab-report/`。两款模型的报告目录均含 `summary.json`、`percentiles.csv`、`paired-summary.csv`、`paired-rounds.csv` 和 `aclgraph.csv`，可查完整时延、TPOT 及逐 rank 重放次数。

## 5. 910C TP4 整模精度补测

后置 Norm 的 Phase 32/36 正式评测使用原实验容器和物理 die 0–3，固定模型、原生专家库、每对请求的输入 token、评分和 greedy 生成设置，在各任务与并发组交替执行 AB/BA。选用固定版本 LongBench 里的完整原文，依各检查点 tokenizer 生成 17,408–32,768 token 的输入。检索按段落编号算 EM，NarrativeQA 用归一化 token F1。掉点定义为 A−B，单位为百分点。团队手册的长序列 3% 降幅对应 32K 及以上的 4bit 整模相对 FP16 验收。同量化检查点的 Norm 改动用单独的增量门槛。 [团队验收口径](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/main/docs/project-workflow.md#任务书验收口径) · [LongBench 固定版本](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)

| 候选 | 主判定 | 检索检查 | 增量掉点门槛 |
| --- | --- | --- | --- |
| W8A8 Post-Attention BF16 Norm | Phase 36 NarrativeQA F1，并发 1 和 4 分别判定 | Phase 36 检索 EM，并发 1 和 4 分别判定 | 待团队确认 |
| W4A4 Post-Attention Norm+Cast | 并发 1 用 Phase 32 NarrativeQA F1，并发 4 用 Phase 36 扩测 F1 | Phase 32 检索 EM，并发 1 和 4 分别判定 | 待团队确认 |
| W8A8 / W4A4 Pre-Attention BF16 Norm | 固定对应后置优化，对前置候选补测并发 1 和 4 的 NarrativeQA F1 | 同一 A/B 补测检索 EM，报告配对 95% 区间上限 | 待团队确认 |

拟启用某个并发配置时，按该档的 F1 与 EM 分开比对配对区间上限，并以归档中的未取整数值判定。覆盖两档时，两档均需通过。W4A4 的 Phase 32 四并发 F1 保留作历史对照，扩测使用不同样本并各自报告区间。门槛确认前按首页的原生默认派发与候选状态登记。

两组补测使用的 LongBench 原文及答案归档为 `/job/phase32-quality-dJKIHP/data/data.zip`。Phase 36 的代码和结果根目录为 `/job/phase36-rmsnorm-quality-n8V6Ar/`。该目录下的评测与评分脚本为 `src/phase36_rmsnorm_quality/bench_quality.py`、`src/phase36_rmsnorm_quality/report_quality.py`，选题和评分规则实现在 `src/phase32_model_quality/cases.py`、`src/phase32_model_quality/report.py`。W8A8 复用 `src/phase35_w8a8_e2e/bench_e2e.py` 的标注样本入口，W4A4 复用 `src/phase32_model_quality/bench.py` 与 `src/phase32_model_quality/quality_worker.py`。

### W8A8 · 原生后置 Norm 对仅替换后置 BF16 Norm

共 204 个配对波次、480 条生成记录。A 和 B 均使用原生路由与动态 INT8 定标。并发 1 按原文成组计算区间，并发 4 按同轮成组。A 的替换命中数均为 0，B 的样本皆命中，表中次数是各 rank 分别按实际波次累计的 kernel 替换次数。

| 任务 | 并发 | 样本 / 波次 | A / B 分数 | 掉点 | 配对 95% 区间 | 区间上限 | B 各 rank 命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 检索 EM | 1 | 96 / 96 | 100.00% / 100.00% | 0.00 | [−4.46, +4.46] | +4.46 | 4608 / 4608 / 4608 / 4608 |
| 检索 EM | 4 | 24 / 6 | 100.00% / 100.00% | 0.00 | [−39.30, +39.30] | +39.30 | 1152 / 1152 / 1152 / 1152 |
| NarrativeQA F1 | 1 | 96 / 96 | 30.99% / 29.11% | **+1.87** | **[+0.13, +3.62]** | **+3.62** | 4608 / 4608 / 4608 / 4608 |
| NarrativeQA F1 | 4 | 24 / 6 | 28.97% / 31.87% | −2.90 | [−6.95, +0.40] | +0.40 | 1392 / 1392 / 1392 / 1392 |

单请求问答的按原文配对区间全部为正，观测到退步。四并发问答按原文重算的敏感性区间为 [−8.89, +0.69]。检索在这批样本中全对，四并发只有 6 波，零差异对应较宽的区间。BF16 Norm 优化的算子对拍和性能结果维持通过，整模精度验收待确定掉点上限。W8A8 预量化融合维持实验候选。

W8A8 补测结果位于 `/job/phase36-rmsnorm-quality-n8V6Ar/w8a8/`。该目录下用 `config.json`、`plan.json`、`manifest.jsonl` 查看运行配置、配对顺序和样本清单，用 `waves.jsonl` 查看逐题生成与逐 rank 命中，汇总在 `summary.json`、`per-sample.csv`。

### W4A4 · 原生后置 Norm + 独立 Cast 对后置 Norm+Cast

A 为原生 Norm 加独立 Cast，B 为当前 Norm+Cast 融合。扩测使用 76 道上轮四并发未测过的题，共 19 个配对波次，覆盖 11 篇原文。其中 1 篇此前未进入四并发评测，两轮合计覆盖 12 篇。扩测每波从同一原文取四道题，主区间按原文聚类，保留按请求波次的敏感性结果。

| 评测 | 任务 | 样本 / 波次 | A / B 分数 | 掉点 | 配对 95% 区间 | 区间上限 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Phase 32 单请求 | 检索 EM | 96 / 96 | 100.00% / 100.00% | 0.00 | [−4.46, +4.46] | +4.46 |
| Phase 32 四并发 | 检索 EM | 24 / 6 | 100.00% / 100.00% | 0.00 | [−39.30, +39.30] | +39.30 |
| Phase 32 单请求 | NarrativeQA F1 | 96 / 96 | 28.75% / 29.17% | −0.42 | [−2.078, +0.995] | +0.995 |
| Phase 32 四并发 | NarrativeQA F1 | 24 / 6 | 34.21% / 32.76% | +1.45 | [−1.11, +3.89] | +3.89 |
| Phase 36 四并发扩测 | NarrativeQA F1 | 76 / 19 | 24.81% / 27.16% | **−2.36** | **[−5.65, +0.47]** | **+0.47** |

扩测点估计改善 2.36 个百分点，按波次重算的区间为 [−5.56, +0.28]。全部 76 道题命中融合，B 四个 rank 分别执行 3720 次优化调用，A 各 rank 为 0。融合的数据流对拍和性能结果维持通过，整模精度验收待确定掉点上限。

Phase 32 的 W4A4 原始数据位于 `/job/phase32-quality-dJKIHP/full/`，包括 `config.json`、`manifest.jsonl`、`subsets.json`、`predictions.jsonl` 和 `fixed-audit.json`。表中 Phase 32 的分数及区间由这些服务器文件按本节口径计算。

W4A4 扩测结果位于 `/job/phase36-rmsnorm-quality-n8V6Ar/w4a4/`。文件为 `config.json`、`plan.json`、`manifest.jsonl`、`waves.jsonl`、`summary.json` 和 `per-sample.csv`。运行前冻结的样本与配对计划位于 `/job/phase36-rmsnorm-quality-n8V6Ar/w4a4-plan/`。

### Pre-Attention · 逐调用数值验收与整模冒烟

Phase 37 补测对每个命中调用固定同一次真实 BF16 输入、残差和增益，以原生前置 Norm 为参考。覆盖两档并发、四个 rank 和全部大块命中层。累计 Norm 加速各 rank 均达到 **1.2×**，下列各张量逐调用的完整逻辑相对 L2 均严格 **<1%**。

| 模型 | 对拍张量 | 最大相对 L2 | 超标调用 / 观测调用 |
| --- | --- | ---: | ---: |
| W8A8 | Norm BF16 `Y` | 0.005321% | 0 / 1880 |
| W8A8 | QKV GEMM 入口 `FP32(INT8) × scale` | 0.030234% | 0 / 1880 |
| W4A4 | Norm BF16 `Y` | 0.004800% | 0 / 1560 |
| W4A4 | 全 Attention QKV BF16 输出 | 0.003778% | 0 / 400 |
| W4A4 | GDN QKVZ BF16 输出 | 0.003787% | 0 / 1160 |
| W4A4 | GDN BA BF16 输出 | 0.005030% | 0 / 1160 |

两款模型的 `R_out` 在合计 **3440 次**中均逐位一致。固定同层 Attention/GDN 的输出，将两份 `R_out` 分别用普通地址交给原生后置 Norm，其输出也全部逐位一致。三臂抽样中，普通地址与 L2 旁路 AOT 的差异统计相同，差异最早见于 FP32 `rstd`。AOT 使用 Triton 归约后 `rsqrt`，厂商原生核采用自身的 FP32 归约顺序和 `Sqrt`、`Div`。W8A8 的抽样里 2984 个 INT8 元素相差 1，40 个 FP32 scale 不同，scale 单元素最大相对误差为 **1.212%**。QKV 兼容验收的 **0.030234%** 是用两臂各自的码和尺度恢复后的整张量最大相对 L2。

四道带答案的长上下文检索题在两款模型的两档并发上均为 **A 4/4、B 4/4**。单独自由生成中，W8A8 单请求的 129 个 token 完全一致，W8A8 四并发及 W4A4 两档出现 token 分叉。整模 NarrativeQA F1、检索 EM 与配对 95% 区间上限仍待分别补测，目前通过的是前置算子验收。

逐调用原始波次与配置在 `/job/phase37-pre-norm-oYipke/l2-audit-tDqKT9/` 的 `w8-audit/`、`w4-audit/`。验收汇总在 `w8-report/`、`w4-report/` 的 `summary.json`、`calls.csv`、`per-stage-rank.csv`。首轮逐位抽样的 `correctness.csv` 在上一级 `w8-measured-results/`、`w4-measured-results/`。两款模型的带答案冒烟逐题结果分别在 `/job/phase37-pre-norm-oYipke/l2-audit-tDqKT9/w8-e2e/quality-smoke.jsonl` 和 `/job/phase37-pre-norm-oYipke/w4-graph-n8oNWn/ab/quality-smoke.jsonl`。
