# 实验记录

## M00 封存与候选入口

原始对照沿用 handoff 的只读导出与锁定环境。候选从相同导出起步，按显式清单覆盖 MoE 文件。在已接入 PV 的运行时只允许替换 moe 函数体。共享投影变更会报错，七个 PV 源文件不开放覆盖。测评样本从离线清单读取，历史 warmup 素材和样本独立。每次校验分片内输入摘要。首次构造候选时以 install 为边界遗漏了 cache 装饰器，已修正并在加载前检查。

无数值改动的探针将展开 kernel 改名。双 rank 都记录到 192 次 `_probe_expand_expert_input`，整份 ELF 摘要变动，可执行段摘要保持一致。两 rank 每请求各 192 次专家调用和 127 次 Decode 图重放。三题的输入输出摘要逐条匹配封存复跑。启动期 JIT 捕获只用于首次预热，正式计时前移除。证据见 [探针源](evidence/probe_input.json)、[探针派发](evidence/dispatch_probe.json)、[原版派发](evidence/dispatch_frozen.json)。

## M01 基线分析

[完整诊断](evidence/trace.json) 的 Prefill 使用设备事件，Decode 在 1、19、37、55、73、91、109、127 步读取图内事件。统计时区分同步和设备时间。另从第一条 32K 自然样本按分块抽取第 0、12、24、47 层。两 rank 路由分布逐项相同，激活与权重按 rank 单独验证。边界案例覆盖均匀、偏斜含空专家、全零与异常幅值。独立参考用不超过 512 个 INT8 乘积的精确 FP32 部分和，转 INT32 后求和，并抽样与 CPU INT32 相乘核对。

[IXKN](evidence/counters.json) 对尾块第 47 层 rank 0 做独立详细重放。Gate/Up 和 Down 的 TCU 效率分别 46.8%、22.2%，驻留率 12.18%、24.51%，内存依赖等待 21.35%、36.96%。Gate/Up 的共享内存为 64 KiB，Down 为 16 KiB。两个核都无本地内存 spill。展开有 40.77% 的内存限流等待。SwiGLU 和归并内存依赖等待分别为 41.15%、48.59%。这些是硬件诊断，不能直接相加推算墙钟。

## M02 分块与尾块调度

保持 INT8 输入、INT32 累加与现有 BF16 舍入。首个尾层用 [两端分块测试 A](evidence/tilesa.json) 逐项改变 Gate/Up 与 Down，再以 [另一 rank](evidence/tilesb.json) 复查。Gate/Up 缩减到 128 行虽然降低单线程寄存器占用，却降低激活复用。一个 stage 的 256×256 用 1.787 ms，原版双缓冲为 1.256 ms。Down 去除散写只省 17 µs，不能说明后续归并会获益。改成 128×256×64、8 个 warp、一级流水、预填查找表和 64 行尾块，四层均有稳定改善。固定量化合同，八组完整激活至归并回放均逐位相同。详见 [rank 0](evidence/pipeline0.json)、[rank 1](evidence/pipeline1.json)。

## M03 Gate/Up 与 SwiGLU

尝试三个物理边界。重排权重将相邻列组成一对并保留投影输出。随后在同一个矩阵块里直接激活，写 BF16 [65536,384]，由后续核定标。最后尝试将三个 128 通道分块全部留到一个程序内执行逐行量化。第 47 层分别为 1.562、1.586、1.618 ms，均慢于本轮 1.479 ms。把全融合的行块从 128 提到 256，寄存器计数达到 256，spill 计数 224。IXKN 报每线程 896 字节本地内存，时延达到 4.006 ms。参见 [实测](evidence/partial.json) 和 [内存计数](evidence/spill.json)。

有效路径保留原 [128,768,2048] 权重。每次加载一个输入 tile，分别与 Gate 和 Up 的 128 列权重做 INT8 点积。两个 INT32 累加器在 epilogue 乘行尺度、列尺度，显式舍入 BF16 后在 FP32 中计算 SwiGLU，再舍入到 BF16。下一核按一行一个 warp 读回三个 128 通道组，以 32 位字读取成对 BF16，执行一次全行归约并写成对 INT8。与封存版相比，投影与量化之间的逻辑中间张量从 96 降到 48 MiB，单请求单 rank 计一写一读少 18 GiB。无权重预排、无离线准备成本。参见 [双累加](evidence/paired.json) 和 [硬件记录](evidence/dual_counters.json)。在 8 组实机输入中，全子图均值从 3.724 降到 3.556 ms，叠加宽列 Down 后降到 3.463 ms。见 [rank 0](evidence/dual0.json) 和 [rank 1](evidence/dual1.json)。

## M04 搬运与通信反例

把 Down 输出按列分成 2、4、8 份，逐份完成 8 路加权归并和 TP 两 rank BF16 AllReduce。保证每列上的顺序不变。纯局部分两段额外增加约 0.24 ms。实机通信对照中，未分段用 3.16 ms，两段串行、独立流、异步工作句柄分别需要 3.49、3.50、3.50 ms。trace 中第一份通信占用 944 至 1,759 µs，第二份矩阵核在 1,761 µs 开始，未见目标重叠。两条非默认流加 8 条运行时连接仍没有改善。该实验使用相同板卡上的 PyTorch 进程组重放，保留原本的 vLLM TP 逻辑。数据见 [本地成本](evidence/seg.json)、[TP0](evidence/tp0.json)、[TP1](evidence/tp1.json)、[非默认流](evidence/tp_streams.json)。

另测 [展开和归并](evidence/route.json)、[Down 分带](evidence/band.json)。16 种左右的展开配置中向量化读写与缓存策略的差距仅在微秒级。归并已接近约 0.51 ms，更改求和次序会引入少量 BF16 差异。缩短散写的行距或把无序读移入归并并没有消除主要成本。
