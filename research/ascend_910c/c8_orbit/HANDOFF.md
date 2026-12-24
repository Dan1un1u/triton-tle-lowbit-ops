# 910C 负责人首周任务

**目标**　从当前 Orbit 融合版建立个人可复现基线，判断是否值得继续做跨 Query 块 KV 复用。完成[两种模式](README.md)的实机验证，给出有数据支持的继续或停止建议。首周不要求创出新纪录。

## 第一天 · 复跑封存版本

在个人分支运行 reproduce。每次按空闲情况自行选板，develop 可以另选，一次 A/B 内保持同一物理板。Qwen3-30B-A3B-Instruct-2507 W8A8，单板双 die、TP=2、vLLM 图模式，32,768 输入、128 输出，Prefill 每块 8,192 个新 token。8K 首块沿用原路径。原分支组员 S8 的 8.876 ms、独立 low_bit_paged_attention、生产 C8 冻结回放均不能用作本次开发基线。

| 指标 | 融合版历史参考 | 怎么核实 |
|---|---:|---|
| 32K 尾块完整单算子 | 7.014 ms | graph68.json 的 var1，分别报两个 rank 输入，先取中位数再平均 |
| Prefill | 1,435.77 ms | paired.json 的 zw.medians_ms.prefill_s |
| Decode | 951.92 ms | zw.medians_ms.decode_s，127 次图重放 |
| 整请求 | 2,390.53 ms | zw.medians_ms.wall_s，含额外调度 |
| 同合同 L2 | 0.139%、0.134% | graph68-r0.json、graph68-r1.json，l2 为比值，逐份小于 0.01 |

历史时延只用来发现异常。当日收益以同进程、同板、同轨迹的配对数据为准。每个 rank 的 hits 中 108 次为目标摘要、24 次为保护层、12 次为特殊层。288 处影子对拍中有 216 处实际替换，其余 72 处是未改路径重跑。若摘要、分派、回退位或精度不符，先查入口，不进入性能结论。

## 第二天 · 跑通自己的内核

使用 README 的双段示例在独立练习分支运行 develop。此时 base 已经是融合版，zw 才是个人候选。两者在不同模式下含义不同。以 paired.json 的 config.workflow、original、candidate 为准。练习完成后从干净的 main 另建研究分支。不要直接修改生成目录，也不要把示例混在后续方案里。

| [可编辑源码](candidate/) | 负责内容 |
|---|---|
| [Cube](candidate/c8_paged_int8_pv_cube.cce) | QK、P/V 加载、L1、Fixpipe 和跨流水事件 |
| [Vector](candidate/c8_paged_int8_pv_vector.cce) | Softmax、编码、部分和与分母、保护页 |
| [布局](candidate/c8_paged_int8_pv_layout.h) | tile、槽位、页宽和缓冲偏移 |
| [任务调度](candidate/lower_c8_paged_int8_pv.py) | 24 个执行位置、逻辑任务映射和同步 |
| c8_band_pv_cube.cce、c8_inner_float_control.cce、c8_stream_pv_pack.cce | 编译所需的辅助代码和对照路径 |

保持 INT8 QK、FP16 分数交接、混合 PV 的编码与补偿、保护页和回退规则。开发入口针对调度优化，不能修改共享 ABI、页格式或新增工作区。修改数学合同前先和项目负责人对齐。

## 第三至五天 · 判断是否值得重构

先读[五组缓存实验](evidence/window.json)。下表是同一 die 上重放两份真实输入的完整时间，每份各 96 轮。胜场相对 var1。

| 方案 | 两份中位数均值 | rank 0 / rank 1 胜场 |
|---|---:|---:|
| var0 原 Orbit | 7.030 ms | 29 / 24 |
| var1 融合版，每头首段 | 7.012 ms | — |
| var2 同头两段 K/V | 7.004 ms | 50 / 59 |
| var3 四段 V | 7.017 ms | 45 / 44 |
| var4 四段 K | 7.008 ms | 52 / 51 |

双段只省约 8 微秒，未证明稳定提速。此实验只重新分配了 256 KiB L1，未实现多个 Query 任务同时推进。按当前静态布局，Vector UB 已排到 192 KiB，另一份 FP32 部分和还需 32 KiB。若重排缓冲，先给出生存期与地址范围。

1. 在融合版 8K 新 Query、32K 总 KV 主核上单独采集 profiling，分别报 Cube、Vector、MTE2、Fixpipe、跨核等待和墙钟。保留实际对象摘要。不同流水会重叠，不能将活跃时间简单相加。
2. 用同卡对照确认 KV 加载减少是否缩短关键路径。若额外状态写回或等待抵消收益，量化代价并说明停止理由。已有双段实验不必另起炉灶重做。
3. 若数据支持，先设计两个 Query 块共享 KV 的方案，明确是否减少分块、状态是否溢出片上。单算子通过再做整模，Decode 不改。正式计时关掉 profiler。

**提交物**　个人分支提交号、命令、板号和 die、两次 manifest.json、graph68.json、两份 L2、paired.json、profiling 表及结论。区分输入就绪和含定标写页两种时间。整模列出 Prefill、Decode、整请求和 24 对胜场。六对相同请求的自然生成一致不能代替下游任务评测。只提交脱敏摘要，不上传原始请求、张量或容器。
