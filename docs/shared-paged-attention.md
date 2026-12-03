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
