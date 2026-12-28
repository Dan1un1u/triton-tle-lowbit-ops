# Qwen3-30B W8A8 量化合同

2026-12-04

当前统一采用 **W8A8 投影、INT8 KV 缓存、浮点 Softmax 和浮点 PV**。适用于 Qwen3-30B-A3B-Instruct-2507 在昇腾 910C 和天垓 150 的阶段基线。新芯片先沿用下文的模型接口与计算边界，再选择本芯片的 KV 定标、页布局和特化实现。

### P800 的补充约定（2026-12-29）

P800 采用同一模型接口，内部按历史区域混合 PV。详见 [P800 交接](p800-owner-quickstart.md)与[阶段配置](../src/lowbit_ops/backends/kunlun_p800/native/p800_pv_config.hpp)。

- Gate/Up 和 Down 的权重步长在厂商转换前各自独立复制。自研路径用原步长，厂商将原参数乘 127 后以最大值使用。缓存不得共享原参数的底层存储。
- 每块 8,192 个 token，Q 为 BF16 [8192,32,128]，K/V 各为 BF16 [8192,4,128]。Q/K Norm 和 RoPE 后接入 Attention。Q 定标为 INT8，K/V 写入 INT8 物理页，按 token 和头保存 FP32 尺度。QK 为 INT8 × INT8 → INT32。分数定标和指数采用 EW16 查表插值，分母与部分和按浮点恢复。不能用理想 FP32 Softmax 代替同实现参考。
- 8K、16K 采用 FP16 PV。24K、32K 按层、KV 头和长度选择 640-key 历史面板，首个面板及未选中区域保留浮点。参与量化的 P 是归一化前的指数权重。每组 64 行用峰值映射到 [0,127]，V 在对应 KV 头上用前缀样本确定增益，重编码为有符号 INT8。物理 KV 缓存的尺度与此处的内部 V 增益用途不同。
- 选中区域用 INT8 PV。分子按 P、V 两项增益恢复，分母复用相同 P 码值。与浮点部分合并后归一化，触发保护的区域重算，最终 BF16 [8192,32,128]。Decode 沿用同一缓存及整数 QK，FP16 分数交接发生在整数点积之后。

## 从残差到专家输出

下表形状按单板双 die、TP=2 的单个 rank 记录。`M` 是本次调用处理的 token 数，`R` 是按专家路由展开后的本地行数。权重、激活和缓存均在当前 rank 的设备内存中，形状表示逻辑顺序。

| 链路 | 输入、计算和输出 |
| --- | --- |
| 残差与 RMSNorm → QKV 或专家 Gate/Up | BF16 激活和残差 `[M,2048]`。计算残差与 RMS 时使用 FP32，写回 BF16 残差，归一化结果以 BF16 交给浮点消费者，同时按 token 定标生成 INT8 `[M,2048]` 和 FP32 scale `[M]`，供投影使用。RMSNorm 暂用浮点计算。 |
| QKV 投影 → Q/K Norm、RoPE | INT8 权重逻辑形状为 `[2560,2048]`。INT32 累加，应用激活和权重 scale，输出 BF16 `[M,2560]`。拆为 Q `[M,16,128]` 和 K、V 各 `[M,2,128]`。Q/K 完成浮点 Norm 和 RoPE 后再进行 Attention 定标。V 从投影结果定标写页。 |
| 分页 Attention → O 投影 | Attention 返回 BF16 `[M,16,128]`，展平为 `[M,2048]`。O 投影前生成逐 token INT8 码和 scale，经 W8A8 GEMM 和 TP 归并回到 BF16 `[M,2048]`。 |
| 专家 Gate/Up → SwiGLU → Down | 浮点路由输出专家索引和合并权重。按专家分组读取路由后的 INT8 激活 `[R,2048]` 及其逐行 scale。W8A8 Gate/Up 写出 `[R,768]`，昇腾 Prefill 用 FP16，天垓用 BF16。按最后一维拆成两个 `[R,384]`，SwiGLU 暂用浮点算 `SiLU(gate) * up`，尾部动态生成 INT8 `[R,384]` 和 FP32 scale `[R]`。Down 消费该 INT8 输出，做 W8A8 GEMM，再按路由权重和 TP 归并回到 BF16 `[M,2048]`。 |

投影权重使用检查点内的有符号 INT8 码和静态逐输出通道 scale，专家权重按专家分别保存尺度。激活采用动态逐 token 对称定标，零点为 0。当前自研激活定标用 `scale=maxabs/127`，最近偶数舍入，饱和到 `[-127,127]`。GEMM 将 INT8 激活与 INT8 权重乘加到 INT32，乘逐行激活 scale 和逐通道权重 scale，再按下游合同写出 BF16 或 FP16。RMSNorm 和 SwiGLU 的自研定标尾部对全零行写零码和零 scale。SwiGLU 在浮点门控结果按约定的 BF16 或 FP16 舍入后取 `maxabs`。

## Attention 与 KV 缓存

共用入口接收 RoPE 后的 Q、K 与投影后的 V，以及设备端页表、KV 长度和 query 偏移。TP=2 时每 8 个 Q 头对应 1 个 KV 头。K、V 页的逻辑形状各为 `[页数,页长,KV 头数,head_dim]`。一个 INT8 码占一字节。页表按逻辑位置索引物理页，写入时使用本次 token 的 slot。Q 的码与尺度只服务于当前计算，量化 Q 的 FP32 scale 逻辑形状为 `[M,16]`。

自研 Prefill 采用 `INT8 × INT8 → INT32` 的 QK，按后端合同应用 Q/K scale 和 `1/sqrt(128)`，再做因果掩码与浮点 Softmax。指数、归约和归一化使用 FP32。指数权重 P 按 tile 转到 16 位浮点后交给 PV，V 从 INT8 缓存按所定 scale 恢复到浮点计算。PV 用浮点乘法和 FP32 累加，归一化后输出 BF16。融合实现按 tile 产消分数和 P，必要时按 tile 回退到稳定的在线 Softmax。独立 Softmax 单测保留自己的量化、近似和参考，整模的 Softmax 随 Attention 计时。

两个冻结基线的 Q/K/V 码使用对称 INT8、最近偶数舍入和 `[-127,127]` 饱和。下表的分段长度指该段结束时的总 KV 长度。

| 接口 | 昇腾 910C 冻结基线 | 天垓 150 冻结基线 |
| --- | --- | --- |
| KV 定标与物理布局 | C8 的 K、V 分别逐层、逐 KV 头内通道定标。首次 32K 校准按现有 KV 取每通道 `maxabs/127`，各保留 BF16 scale `[2,128]`，后续写入复用。INT8 NZ 页物理形状为 `[页数,2,4,512,32]`。Prefill 计算以 128 token 为内部页单位。 | K、V 各按 token、按 KV 头取 `maxabs/127`，使用 FP32 scale，零行 scale 为 1。vLLM 页长为 128，K 码按 `[页,slot,KV 头,通道]`，V 码按 `[页,KV 头,通道,slot]` 存在预留页中。两者的 scale 按 `[页,slot,KV 头]` 对齐。 |
| Prefill 派发 | 投影的 `M=32768`，Attention 内拆 4 个 8K query 段。首个 8K 段用 CANN BF16 Attention，后 3 段用自研 INT8 QK 与浮点 PV。 | vLLM 以 8,192 token 分块，投影的 `M=8192`。四段都用自研 INT8 QK 与浮点 PV。 |
| 自研 Prefill 计算 | 逐通道 K scale 乘到对应 Q 的通道上，然后按 token、按 Q 头定标。16K 段用 `f16` 分数交接，24K、32K 段用 `s8` 分数交接，Vector 恢复尺度后算浮点 Softmax。INT8 V 展开到 BF16 暂存供 PV，稳定回退用 FP16 PV。 | Q 按 token、按 Q 头动态定标。8K、16K 段用 FP16 PV，24K、32K 段用带按 tile 回退的 BF16 PV。 |
| Decode | CANN 融合 Attention 接 BF16 Q、C8 INT8 K/V 和对应的逐通道反量化尺度。 | Q 按 token、按 Q 头定标后执行 INT8 QK，沿用 Prefill 写出的 INT8 K/V 页。V 的 scale 并入浮点指数权重，再用 FP16 PV 和 FP32 累加。 |

天垓保留 **Prefill 直接写 INT8 V 页，Decode 复用该页**。32K 对照中，Prefill 写 BF16 V、末尾转回 INT8 的方案把 Prefill 中位时延从 4.317 s 变为 4.320 s，端到端约 6.17 s。末尾转换已计入 Prefill。

## 后端适配与对拍

- 应用同一份模型接口。物理分块、页内布局、尺度折叠、写回和融合方式记录在各后端配置中。变更 KV 的定标粒度、码值、舍入或转换点时，同步确认写页方和 Prefill、Decode 的消费方式，再更新该路径的参考。核内 BF16/FP16 转换、910C 的 `s8` 分数交接和 tile 回退也纳入对应参考。
- 用独立 PyTorch 实现同精度、同定标和同计算合同，比较完整输出，要求相对 L2 `‖Y−Yref‖₂ / ‖Yref‖₂` **严格低于 1%**。参考输出全零时，实际输出也须全零。输出含量化码和 scale 时另外核对两者，并比较按合同恢复后的值。浮点模型对照用于计时，任务得分另行评测。
- 单算子同时测输入就绪和含动态定标、布局转换、写页的两条边界，对同卡厂商 FP16。整模用 32,768 输入、128 输出、并发 1、单板双 die TP=2、vLLM `FULL_DECODE_ONLY`，固定 token 轨迹并分报 Prefill、Decode 和全请求。每端在自己的固定配置上对照锁定的原始 BF16 模型，记录实际派发和回退。 [项目协作手册](project-workflow.md#算子与端到端迭代)

冻结复跑入口以两个基线标签为准。 [昇腾 910C 交接](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/e81c7955c1dac4d8b2b8198fe3554ff1cb598ded/docs/910c-owner-quickstart.md) · [天垓 150 交接](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/57f900dcea0206a31b7153f955b3c9768dd3477e/docs/tiangai150-owner-quickstart.md)
