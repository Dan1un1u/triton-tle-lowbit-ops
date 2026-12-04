# 昇腾 910C 与天垓 150 共用分页 Attention

2026-12-03。目标形状取自 Qwen3-30B-A3B-Instruct-2507 在单板双 die TP=2 时每个 rank 的 Prefill 调用。单算子在每张板的一个 die 上运行。输入为 8,192 新 query、32,768 总 KV、16 个 Q 头、2 个 KV 头，head dim 与页长均为 128。两端用同一生成种子和乱序物理页。厂商基线分别为 CANN TND 分页 FIA 和 ixFormer 分页 FlashAttention。

## 共用入口与数值合同

两端使用 `quant_attention.attention.low_bit_paged_attention` 的同一 `_attention` 源码。Q、K 使用逐 token、逐头对称 INT8 码和 FP32 scale，QK 按 INT32 累加。在线 Softmax 使用 FP32。每个 KV tile 的 P 和 V 转至 FP16，PV 累加为 FP32，再写合同指定的 FP16 或 BF16。试验的通用分块为 Q128×K64、流水深度 1。使用 PyTorch 按相同 INT8 码、尺度、因果掩码和在线归一化锚点重算 FP16 PV 操作数，检查抽样行的相对 L2。

固定 V 逐头尺度时，可设置 `fold_value_scale=True` 并传入 `value_head_scales`。KV 写页时用同一逐头尺度生成 V 码。Softmax 循环直接把 P 转成 FP16，PV 累加完成后按头乘 V 尺度。两组对照采用同一组 V 码、同一尺度，分别在每个 P tile 和 PV 累加后应用尺度。这个开关依赖模型提供的有效固定 V 尺度，逐 token V 路径可继续使用 Q128×K64。

## 双端输入就绪对照

| 8K 新 query、32K 总 KV | 910C（ms） | 天垓 150（ms） |
| --- | ---: | ---: |
| 同卡厂商 FP16 | 12.63 | 25.58 |
| 通用 Q16×K32 | 5,643.47 | 1,002.97 |
| 通用 Q64×K64，2 级流水 | 1,364.08 | 293.01 |
| 通用 Q64×K64，1 级流水 | 1,368.91 | 272.43 |
| 通用 Q128×K64，1 级流水 | 653.23 | 150.26 |

同为 K64 和 1 级流水时，扩大 Q tile 将 910C 时延降至 47.7%，天垓降至 55.2%。Q tile 数由 2,048 降到 1,024，KV tile 读入及在线状态更新的次数随之减少。两端的对照支持共用这一分块。先前 910C 交接中 Q32×K64 的 UB 溢出对应原有低比特 PV 选项，本轮两端均用 FP16 PV。

| 其余候选 | 910C（ms） | 天垓 150（ms） |
| --- | ---: | ---: |
| Q64×K64，逐次调用前展开 V 码到 FP16 | 1,320.85 | 319.09 |
| Q64×K64，KV 每 8K 分段和归并 | 6,809.85 | 271.90 |
| Q128×K64，固定 V 头尺度在每个 P tile 中应用 | 655.29 | 150.97 |
| Q128×K64，相同固定 V 头尺度移到 PV 之后 | 415.64 | 147.29 |

8K 分段时有 131,072 个待归并输出行。归并入口沿用 910C 量化写页的 65,535 program 单次 launch 上限，按 65,535、65,535、2 行分三次。归并独立回归用例的逐行输出全部与 PyTorch 一致。主路径选择 Q128×K64 的直接在线归并。

### 910C 含写页边界与核内复采

从浮点 Q/K/V 就绪开始，计入新 token 的 Q 定标和 KV 量化写页。每组采用同进程交替计时五轮。每行均为 8K 新 query。

| 总 KV | Q64×K64（ms） | Q128×K64（ms） |
| --- | ---: | ---: |
| 8K | 216.23 | 103.18 |
| 16K | 586.39 | 330.73 |
| 24K | 1,094.48 | 506.10 |
| 32K | 1,489.24 | 713.24 |

固定 V 头尺度的五轮交替对照中，移出尺度乘法把输入就绪时延从 684.65 ms 降到 427.25 ms，含写页时延从 760.72 ms 降到 541.91 ms，抽样相对 L2 为 0.00142%。

910C 另行采集 `PipeUtilization`。Q128×K64 直接路径的 `_attention` 中位设备时间为 765.78 ms，8K 分段时为 4,585.76 ms。分段的三次 `_merge_attention` 合计用时的中位数为 9.62 ms。直接路径 `aic_mac_ratio` 为 0.7%，`aiv_scalar_ratio` 为 57.1%，`aiv_mte2_ratio` 为 47.6%，`aic_fixpipe_ratio` 为 27.2%。各管线可同时运行。分段前后变化集中在主核，当前的优化重点是每个 KV tile 的控制与数据传递开销。[CANN 算子性能指标](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0069.html)

910C 结果在 `/data/flagos-qwen3-int8-2507/reports/` 的 `shared-prefill-base-a`、`shared-prefill-candidates-a`、`shared-prefill-fold-a` 和 `shared-prefill-confirm-a`。最后一组保存交替样本与原始 `kernel_details.csv`。

### 天垓含写页边界

8K 新 query、32K 总 KV，五轮交替计时。浮点 Q/K/V 就绪后，Q64×K64 为 291.82 ms，Q128×K64 为 149.89 ms。固定 V 头尺度的对照中，后移尺度乘法从 150.99 ms 降到 147.33 ms，计入定标和写页后从 151.18 ms 降到 145.66 ms。固定头尺度后移对同实现 FP16 输出的相对 L2 为 0.00634%。Q128×K64 的另一个 BF16 输出用例相对 L2 为 0.11653%。交替样本位于 `u79:/data1/flagos-qwen3-tiangai150/reports/shared-prefill-confirm-a/`。

## 天垓 32K 整模复验

沿用五类通用算子完整接入、Qwen3-30B-A3B W8A8、单板双 die TP=2、vLLM `FULL_DECODE_ONLY`。输入 32,768、输出 128、并发 1，复用固定生成轨迹。两组均预热一轮，关闭 profiler 独立计时三轮。两 die 的 48 层派发计数一致，每条请求各重放 127 次 Decode 图。

| Prefill 分块 | Prefill（s） | Decode（s） | 全请求（s） | rank 0 Prefill Attention 累计（s） |
| --- | ---: | ---: | ---: | ---: |
| Q64×K64 | 63.089 | 7.573 | 70.669 | 31.929 |
| Q128×K64 | 47.574 | 7.572 | 55.156 | 16.475 |

Q128×K64 使全请求加速 1.281×。四个 8K 分块的 Attention 设备时间分别为 1.084、3.095、5.116 和 7.179 s，共 192 次 kernel。分组专家 GEMM 累计为 12.908 s。整模采用逐 token V 尺度，固定 V 头尺度的后移对照采用单算子计时。厂商原生 W8A8 同口径全请求为 7.892 s。

记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/portable-full-q128k64-common-r2/`。沿用整模启动脚本并设置 `FLAGOS_T150_PREFILL_TILE=128x64` 可复跑。[天垓整模基线](tiangai150-qwen3-validation.md#48-层的通用算子接入)

## 复跑

两端从同一源码运行。910C 设 `device=npu`，天垓设 `device=cuda` 并向命令附加 `--native-paged-flash`。各输出文件对应一组独立对照。

```bash
for q in 64 128; do
  python -m quant_attention.benchmark --device "$device" --operator attention --paged \
    --queries 8192 --keys 32768 --bits 8 --fp16-pv --num-stages 1 \
    --block-queries "$q" --block-keys 64 --warmup 1 --repeats 3 \
    --output "prefill-q${q}k64.json"
done
```

固定 V 头尺度对照使用 `--value-scale head` 和 `--value-scale head-folded`。使用 `--include-kv-update` 从浮点投影输出开始计时。`--keys-per-split 8192` 复跑 KV 分段的对照。

两端均完成 `quant_attention.verify --operator paged --block-queries 16 --block-keys 32`。910C 的 4 bit、8 bit 各 11 例，最大相对 L2 为 0.01368%。天垓各 13 例，包含 Decode 图复验，最大相对 L2 为 0.01459%。

当前分块作为编译常量传给 FlagTree。Triton 自动调优可以按输入形状比较给定的分块和流水候选。测试时固定数值合同，记录候选在两端的编译、对拍和计时，再用同样的 vLLM 图请求复验较快的配置。[Triton 自动调优文档](https://triton-lang.org/main/python-api/generated/triton.autotune.html)

## 通用 Attention、Softmax 和 GEMM 的 FP16 对照

阶段门槛采用同卡同形状 `FP16 时延 / 通用实现时延 ≥ 1.0`。分别记录输入已就绪和含上游量化、转布局及写页的时延。候选输出与 PyTorch 同精度同实现参考对拍，要求相对 L2 < 1%。以下记录用于决定可接入的候选配置，正式项目指标见 [验收口径](handoff-910c.md#验收口径)。

### 共用分页 Attention

复测使用 8,192 新 query、32,768 总 KV、16 个 Q 头、2 个 KV 头和乱序物理页，计时从 Q 和分页 KV 就绪开始。昇腾同为 Q64×K128 时，FP16 PV 共用路径为 1,103.59 ms，INT8 PV 加预计算 V 码和为 111.13 ms。与后者同轮对照的 CANN FP16 为 11.92 ms。交替复测得到 111.47 ms 对 12.37 ms，候选抽样相对 L2 为 `9.14e-7`。天垓已测的 INT8 PV 候选比 FP16 PV 路径慢。Q256×K64 加 V 页转置和 4K KV 分段后的读页、计算及归并合计 110.54 ms，同场 ixFormer FP16 为 25.58 ms。

昇腾另行对相同 Q64×K128 的两条共用路径和厂商 FP16 采集 `PipeUtilization`。FP16 PV、INT8 PV 和 CANN FP16 的 Cube MAC 时间占比分别为 0.5%、3.7%、49.6%。两个共用版本的 Vector MTE2 时间占比由 57.7% 降至 10.9%。INT8 PV 的 V 码和预计算为 46.5 µs，Attention 主核仍为 110.55 ms。三条采样和原始计数器在 `/data/flagos-qwen3-int8-2507/reports/fp16-parity-final-asc-e/`。

### 天垓共用 GEMM

K 连续权重使用同一个 `scaled_int8_gemm` 入口。单行形状选择 INT32 向量归约，其余本次验证的形状选择较大的矩阵分块。交替采集 30 轮，预先量化和动态定标两种模式的抽样相对 L2 均为 0。单行还验证了输入变化后的图重放。

| M×N×K | FP16 输入就绪（µs） | INT8 输入就绪（µs） | FP16 同场基线（µs） | 动态定标加 INT8 GEMM（µs） |
| --- | ---: | ---: | ---: | ---: |
| 1×2,048×384 | 10.99 | 10.00 | 10.90 | 13.05 |
| 8×2,048×384 | 11.39 | 11.28 | 11.23 | 15.05 |
| 2,048×2,048×384 | 50.13 | 47.23 | 50.00 | 57.66 |
| 8,192×2,048×2,048 | 750.19 | 608.76 | 750.38 | 735.10 |
| 8,192×2,560×2,048 | 936.48 | 755.91 | 935.32 | 890.07 |

FP16 两列是分别与两个计时边界交替采到的厂商基线，FP16 路径的激活已经就绪。记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/fp16-parity-public-gemm-d/`。

### 昇腾 GEMM 对照

以 CANN FP16 Linear 为基线，测相同形状和各自输入就绪的时延。以下为并行共用 GEMM 候选的第一轮最短时延，核对了多次执行和抽样输出，抽样相对 L2 均为 0。

| M×N×K | CANN FP16（µs） | 通用 INT8 候选（µs） |
| --- | ---: | ---: |
| 1×2,048×384 | 52.08 | 74.78 |
| 8×2,048×384 | 48.28 | 75.72 |
| 2,048×2,048×384 | 58.94 | 103.78 |
| 8,192×2,048×2,048 | 224.28 | 517.54 |

扩大 K tile 至 256 后，8,192×2,048×2,048 候选为 421.11 µs，CANN FP16 为 225.89 µs，逐元素复核的四轮完整输出相对 L2 为 0。单行图重放的共用 GEMM 为 10.71 µs，配对配置的 CANN FP16 为 7.39 µs。该图一次重放包含 8 个同形状 GEMM，报告按单次调用折算。原始记录在昇腾 `/data/flagos-qwen3-int8-2507/reports/` 下的 `fp16-parity-probe-a/` 和 `fp16-parity-npu-gemm-g/`。

### 独立 Softmax

共用入口接收已经量化的 logits。昇腾 8K INT8 行用 8K 向量 tile，32K INT8 行用两个 16K tile。32K 路径将每个 tile 的局部指数权重暂存在 FP16 输出缓冲中，再按行最大值重新归一化。两台机器都复验了完整输出、零行、极小和较大 scale、奇数宽度以及全掩码。测试的最大相对 L2 低于 0.04%。

| 形状和格式 | 昇腾 CANN FP16（µs） | 昇腾共用版（µs） | 天垓 CoreX FP16（µs） | 天垓共用版（µs） |
| --- | ---: | ---: | ---: | ---: |
| 256×32,768 INT8 | 80.62 | 183.60 | 304.94 | 60.19 |
| 256×8,192 INT8 | 49.33 | 108.16 | 29.70 | 16.34 |
| 256×32,768 INT4 | 89.42 | 799.79 | 306.95 | 64.62 |

各组采集 16 轮交替样本。计时包含共用版的所有归约和写回。两端原始报告及验证脚本在各自部署根目录的 `reports/fp16-parity-public-softmax-f2/`。

### 分页读写与 Softmax 片上分块复测

天垓在同一组 8,192 新 query、32,768 总 KV 的乱序分页用例中，以块指针读取一页内的 K/V。V 转置时同时转换为 FP16 临时页，原 INT8 缓存和逐 token 尺度照常使用。临时页的转换计入单算子计时。Q256×K64 输入就绪用例从 110.57 ms 降到 51.44 ms。Q256×K128 的候选为 50.84 ms，同场 ixFormer FP16 为 25.59 ms。完整 8K 输出对同精度 PyTorch 参考的相对 L2 小于 0.004%。这组计时用于定位主核和选择候选配置。

连续 KV 诊断用相同的 INT8 码和 FP16 PV，耗时 115.78 ms。当轮乱序分页路径为 112.44 ms。PyTorch profiler 显示优化前每次调用约 109 ms 落在 `_attention` 主核，合并核约 1.2 ms。单独把 8 个 warp 改为 16 个，寄存器从每线程 223 个降到 149 个，时延反而增加到 155.59 ms。原始证据位于天垓 `reports/fp16-parity-attn-i3/`、`reports/fp16-parity-attn-corex-j/`、`reports/fp16-parity-attn-corex-k/` 和 `reports/fp16-parity-public-l/`。

昇腾独立 Softmax 的 32K INT8 使用两个片上半行，指数计算用 FP16，归约和归一化用 FP32。8K INT8 用 FP32 指数。32K INT4 使用每个字节对应两个指数权重的查表，归约后一次写出一对 FP16 结果。完整输出、零行、接近零和较大尺度、负尺度以及掩码输入通过同精度对拍。下表使用增量代码的公开入口。图内数字来自每次图重放的八次同形状调用，按调用折算。

| 形状和格式 | CANN FP16 图内（µs） | 通用图内（µs） | 图内加速比 |
| --- | ---: | ---: | ---: |
| 256×32,768 INT8 | 64.37 | 34.71 | 1.85× |
| 256×8,192 INT8 | 18.22 | 14.76 | 1.23× |
| 256×32,768 INT4 | 64.51 | 48.46 | 1.33× |

三组图内均达到同卡 FP16 时延线。最大边界用例相对 L2 是 0.082%。原始报告和对拍脚本位于昇腾 `reports/fp16-parity-public-m/`。

### GEMM 的 INT32 写回和定标对照

昇腾在同轮使用 8,192×2,048×2,048，CANN FP16 为 261.00 µs，通用 INT8 计算与 INT32 写回为 270.25 µs，融合逐行和逐列定标并写回 FP16 为 406.63 µs。完整输出与 PyTorch 同精度参考对拍通过。分核实验的向量定标用了逐元素索引，额外的临时写回和索引效率均计入该组数据。原始报告位于 `reports/fp16-parity-gemm-raw-j/`。

### 图模式性能对照

单算子性能以各自图重放的每次调用时延为准。Attention 使用单 die、8,192 新 query、32,768 总 KV。两家厂商基线均走原生分页 FP16。

| 分页 Attention 图重放 | 同卡 FP16（ms） | 通用实现（ms） |
| --- | ---: | ---: |
| 昇腾，输入就绪，Q64×K128 | 12.22 | 111.37 |
| 昇腾，含定标和 KV 更新 | 12.27 | 111.63 |
| 天垓，输入就绪，Q256×K128 | 25.58 | 50.85 |
| 天垓，含定标和 KV 更新，Q256×K64 | 25.71 | 52.34 |

天垓三组独立 Softmax 图重放分别由 298.19、26.81 和 299.84 µs 降至 62.19、13.25 和 62.97 µs，对应 32K INT8、8K INT8 和 32K INT4。两台机器的三个 Softmax 形状均达到时延门槛。

| 天垓 GEMM | 同卡 FP16（µs） | INT8 就绪（µs） | 动态定标加 GEMM（µs） |
| --- | ---: | ---: | ---: |
| 1×2,048×384 | 6.35 | 6.98 | 9.10 |
| 8×2,048×384 | 6.50 | 8.15 | 10.30 |
| 2,048×2,048×384 | 46.77 | 45.54 | 53.66 |
| 8,192×2,048×2,048 | 746.75 | 602.71 | 732.98 |
| 8,192×2,560×2,048 | 934.52 | 761.31 | 892.19 |

昇腾 8,192×2,048×2,048 的图内实验中，CANN FP16 为 231.34 µs，INT8 点积写出 INT32 为 212.97 µs，融合逐行和逐列定标为 320.02 µs。将 INT32 写回后用二维 tile 单独定标为 496.95 µs。两种输出均完成全量同精度对拍。另一个并行共用候选含动态定标为 378.80 µs，当轮 FP16 为 239.40 µs。原始资料位于各自部署的 `reports/fp16-parity-graph-n/` 与昇腾 `reports/fp16-parity-graph-fold-o/`。天垓的整模图配置复测见 [32K 图配置复测](tiangai150-qwen3-validation.md#页内块指针的-32k-图配置复测)。

昇腾图内复测还比较了固定指数锚点。在保持逐 token V 尺度时，试验主核的 profiler 时延由 111.24 ms 降至 102.93 ms，Cube MAC 占比由 3.7% 增至 4.0%。同场 CANN FP16 核为 12.25 ms，Cube MAC 占比为 49.65%。改用每头固定 V 尺度并折叠到输出处后，试验主核为 102.39 ms。该组证据指向 Cube、Vector 及数据交接的调度开销。原始图重放 profile 位于昇腾 `reports/fp16-parity-graph-pipe-q/`。

天垓固定锚点加溢出回退的试验核在随机输入上的图重放为 41.96 ms。真实请求 warmup 的首个 16K 上下文抽样对拍出现 3.10% 相对 L2，触发 1% 验收中止。当时检测条件给出的回退块数为 0。公开入口采用在线 Softmax 路径。试验记录位于天垓 `reports/fp16-parity-guarded-anchor-o2/` 和 `reports/fp16-parity-runtime-guarded-p/`。

后续将固定锚点从 3 调到 −5，在同一批真实 Q、K、V 上并行计算在线版本和 PyTorch 参考。16K 分块出现 1.047% 候选误差，同样触发验收中止。在线版在这一轮的最大相对 L2 为 0.0111%。随后以公开 Q256×K64 路径复验 8K、16K、24K、32K 四个分块。每个 rank 在首个进入验证的层抽样三个查询位置和每组 KV 的一个 Q 头，八组对拍的相对 L2 均为 0。补充对拍在另一张空闲单板上，使用双 die TP=2。对应记录位于天垓 `reports/fp16-parity-runtime-anchor-scale-r/` 和 `reports/fp16-parity-online-verify-s/`。

### QK、在线 Softmax 和 PV 的图内对照

两端固定 8,192 新 query、32,768 总 KV、16 个 Q 头、2 个 KV 头和乱序页表。阶段子图保留指定计算并写出校验值。每个数字是该子图的完整时延，包含它自己的编译布局和流水开销。

| 图内工作量 | 昇腾 Q64×K128（ms） | 天垓 Q256×K128（ms） |
| --- | ---: | ---: |
| QK 整数矩阵乘 | 9.56 | 15.33 |
| QK 加在线 Softmax | 31.65 | 32.62 |
| QK、在线 Softmax 加 P 准备 | 53.97 | 36.04 |
| 完整通用实现 | 111.56 | 45.42 |
| 厂商分页 FP16 | 12.31 | 25.58 |

昇腾的 Cube、Vector 自动分块、平衡和布局转换选项所得时延均约为 111 ms。将 P 的逐元素除法改为逐行求倒数，并使用非负值转换替代显式向下取整，得到 110.21 ms，同轮控制组为 111.52 ms。当前精力应集中在 P 到 PV 的布局、搬运及流水；QK 子图已接近厂商完整路径的时延。天垓将 V 的反量化提前到转置阶段后为 46.47 ms，同轮已有路径为 42.96 ms。原始记录位于两端 `reports/attn-graph-layout-a2/`，以及天垓 `reports/attn-graph-value-tile-b/` 和昇腾 `reports/attn-graph-probability-d2/`。

### 天垓将共用一个 KV 头的 Q 头放入同一 tile

Q256×K128 的单头布局为 45.42 ms。每个 tile 取同一 KV 头的 8 个 Q 头，即 32 个 token 对应的 256 行，时延降到 42.95 ms。再以 8K KV 为一段计算并归并，公开入口重复测得 41.97 ms，厂商 FP16 为 25.59 ms。32K 全量同精度对拍的相对 L2 为 0.0019%，图重放输出与已对拍的输出逐元素一致。相同分组配置把定标和 KV 更新计入后为 42.63 ms，当轮厂商为 25.71 ms。

```bash
python -m quant_attention.benchmark --device cuda --operator attention --queries 8192 --keys 32768 \
  --paged --native-paged-flash --fp16-pv --block-queries 256 --block-keys 128 --keys-per-split 8192 \
  --num-stages 1 --num-warps 8 --query-head-group 8 --transpose-value-pages --graph --full-reference

python -m quant_attention.benchmark --device npu --operator attention --queries 8192 --keys 32768 \
  --paged --block-queries 64 --block-keys 128 --num-stages 1 --reuse-value-sums --graph
```

图基准在 `checked_outputs.graph_replay_matches_verified_output` 中记录两条路径的重放校验。两端实际运行数据位于天垓 `reports/attn-graph-grouped-c/` 和昇腾 `reports/attn-graph-probability-d/`。

前缀页使用标量掩码的试验在天垓为 43.15 ms，同轮控制为 41.97 ms，昇腾在 BiShengHIR 编译阶段报错。将 Q 尺度与 Softmax 系数相乘移出循环后，天垓的合成输入试验为 41.22 ms，昇腾为 111.74 ms。原始数据位于两端 `reports/attn-graph-prefix-e/`。整模验证采用上面的分组和分段配置。[天垓整模结果](tiangai150-qwen3-validation.md#q-头分组的-32k-图配置复测)

## 910C 分页 Attention 流水复测

以 `6c20ab6` 为起点，固定单 die、8,192 新 query、32,768 总 KV、16 个 Q 头、2 个 KV 头、128 维和乱序页表。两侧交替采集 9 次 NPU 图重放。先用首、中、尾 query 和每个 KV 组的一个 Q 头检查 PyTorch 同精度参考，再逐元素检查图重放与已校验输出的一致性。

| 输入就绪 | 图重放中位数（ms） | 相对 L2 |
| --- | ---: | ---: |
| CANN 分页 FP16 | 12.29 | 对 FP16 参考为 0.03236% |
| 通用 INT8 QK/PV，Q64×K128 | 111.22 | 0.0000914% |
| 通用版开启编译器动态 Cube/Vector 流水 | 111.49 | 0.0000914% |
| 动态流水并请求两份交接缓冲 | 111.45 | 0.0000914% |
| 已有 910C 显式 Cube/Vector 流水 | 67.71 | 0.0000496% |

显式流水用每块 128 个 Q 行覆盖两个 Q 头，并让相邻页的 QK、P 准备和 PV 交错执行。67.71 ms 属于 910C 后端路径。它同时改变了行布局及调度。编译器动态流水开关和交接缓冲数量在本次通用实现上都未改变生成的 74,240 字节 workspace 需求。

通用版把同一 KV 头的 8 个 Q 头提前排成连续输入后通过编译和对拍。Q64×K128 从同轮 111.48 ms 变为 110.61 ms。把 K/V 一同整理为可直接加载的连续 tile 为 132.66 ms，包含布局整理。FP16 PV 对照中，把 V 提前转成 FP16 从 1,092.71 ms 降至 1,000.80 ms。分离 PV 与在线分子的累加没有缩短这个路径。

将 V 的掩码移出读入路径后，整页载入可用全页 V 码和做零点修正。掩码列的 P 码为 −128，PV 中的该项与零点修正中的同一项抵消。Q64×K128 图重放从 111.17 ms 降至 108.04 ms，包含缓存页的布局整理，抽样相对 L2 为 0.0000914%。按设备核的 `PipeUtilization`，通用版和此候选的 `aic_mte2_ratio` 分别是 12.6% 和 7.3%，Cube MAC 占比分别是 3.7% 和 3.8%。同场 CANN FP16 的 Cube MAC 占比为 49.7%，显式核为 5.2%。加载路径之外的流水差距仍然很大。

计入本轮 Q 定标和 KV 写页后，整页候选由同轮通用版的 111.67 ms 降至 108.42 ms，配对 CANN FP16 为 12.26 ms。全部低比特输出相对 PyTorch 同精度同实现的 L2 为 0.00654%，图重放逐元素复验通过。已有显式后端路径含定标和写页为 68.07 ms，配对 CANN FP16 为 12.36 ms。该路径每次执行四个 `token_prefill`，核累计约 67 ms，其余布局整理和收尾合计不足 1 ms。时延取独立图重放的设备事件，`PipeUtilization` 用于核内对照。

把 PV 延迟一页的共用实现先在 BiShengHIR 遇到循环携带的 V tile 缓冲类型不匹配。改为从缓存读取上一页 V 后，Q64×K128 和 Q32×K128 的落地代码分别需要约 452 KiB 和 229 KiB UB，超过该次编译报告的 192 KiB 可用空间。关闭自动多缓冲、启用 UB 节省和整页读取时，Q32 的报告需求都为 229 KiB。改为在加载当前 K 前消费上一页 PV，报告需求降至约 220 KiB，仍在编译阶段超过容量。Q16 候选获得编译产物，运行未返回可校验输出。该试验容器已停止，所在 die 恢复空闲。

同场复跑公开路径和已有后端路径时，第二条命令省略 `--num-stages` 及 `--reuse-value-sums`，使用现有 910C 派发条件。加 `--include-kv-update` 可把 Q 定标和 K/V 写页纳入计时。

```bash
python -m quant_attention.benchmark --device npu:0 --operator attention --paged \
  --queries 8192 --keys 32768 --block-queries 64 --block-keys 128 \
  --num-stages 1 --reuse-value-sums --graph --warmup 2 --repeats 9

python -m quant_attention.benchmark --device npu:0 --operator attention --paged \
  --queries 8192 --keys 32768 --block-queries 64 --block-keys 128 \
  --graph --warmup 2 --repeats 9
```

原始结果和试验源码位于 910C 部署的 `reports/attn-graph-cv-y5JzD4/`、`reports/attn-graph-affine-ZrbBG6/`、`reports/attn-graph-pv-dependency-xf7AQP/`、`reports/attn-graph-pv-delay-UKiiOs/`、`reports/attn-graph-pv-reload-DNVbKs/`、`reports/attn-graph-pv-ub-RF0NnJ/`、`reports/attn-graph-recheck-9LAXSV/`、`reports/attn-graph-fullpage-confirm-LoSn0C/` 和 `reports/attn-graph-pv-lifetime-JFZBUb/`。

## 按芯片和上下文自动调优

两端使用同一份共用源码，每档都以 8K 新 query、BF16 输出和包含 Q 定标、KV 写页的图重放计时。表中是各自搜索范围内通过全量对拍的最快配置，时延取五次重放中位数。

| 总 KV | 910C INT8 PV | 910C（ms） | 天垓 FP16 PV | 天垓（ms） |
| --- | --- | ---: | --- | ---: |
| 8K | Q64×K128，1 级流水，整段 | 16.89 | Q256×K128，整段 | 7.39 |
| 16K | Q64×K128，2 级流水，整段 | 49.13 | Q256×K128，8K KV 分段 | 19.18 |
| 24K | Q64×K128，1 级流水，整段 | 80.00 | Q256×K128，8K KV 分段 | 31.27 |
| 32K | Q64×K128，2 级流水，整段 | 111.54 | Q256×K128，8K KV 分段 | 42.53 |

天垓四档均采用 8 个 Q 头共用 tile、8 warps、1 级流水以及 V 页转置。910C 使用 4 warps，自动剔除了 Q128×K128 的 UB 溢出配置。四档全量相对 L2 最大值在 910C 为 0.01820%，在天垓为 0.00561%。

两端的 `tiles-32k-qwen3.json` 分别位于 910C 的 `reports/attn-graph-autotune-osrQub/` 和天垓的 `reports/attn-graph-autotune-5XP9YK/`。同目录保留搜索结果和派发验证程序。[调优与加载命令](../quant_attention/README.md#分页-prefill-自动调优)
