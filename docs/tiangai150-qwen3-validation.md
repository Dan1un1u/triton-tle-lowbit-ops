# 天垓 150 Qwen3-30B 迁移验证（历史）

这里记录早期浮点 PV 阶段。最新整模和开发入口见[负责人手册](tiangai150-owner-quickstart.md)。

2026-12-02 至 12-03。验证对象为 Qwen3-30B-A3B-Instruct-2507。整模请求固定 32,768 输入、128 输出，并发 1。整模使用同一张板的两个逻辑设备，单算子使用该板的逻辑设备 0。

当前默认配置在 24K、32K 两段使用 INT8 QK、BF16 PV 和逐 tile 在线 Softmax 回退。vLLM `FULL_DECODE_ONLY` 的整模结果为 Prefill 4.317 s、Decode 1.846 s、全请求 6.172 s，相对同口径厂商 BF16 存档分别为 1.360×、1.555×、1.418×。分页 Prefill Attention、32K 附近的 Decode Attention、独立 Softmax、8,192 行融合 RMSNorm、192 组实际 Prefill Gate/Up 路由及 Decode 的 O、QKV、Gate/Up 和 Down 均达到各自的同卡厂商时延。Prefill 的 O 投影接近原生。Prefill QKV 投影、均匀路由的 Prefill Gate/Up 和 SwiGLU 仍有差距。

## 跨芯片端到端口径

正式对照沿用 910C 的 vLLM `FULL_DECODE_ONLY` 和固定输入及 128 个输出 token 轨迹。天垓的 vLLM 按 8,192 token 调度 Prefill，Decode 捕获 batch size 1，KV 页长 128，单板双 die TP=2，关闭前缀缓存和 profiler。910C 交接版由 vLLM 一次调度 32,768 token，在 Attention 内按 8,192 token 处理。厂商基线各做两轮预热和十二轮计时。Prefill 从请求被调度计到首 token，Decode 从首 token 计到末 token，全请求采用 `LLM.generate` 的墙钟时间。

SGLang eager 数据用于迁移诊断。天垓的 FlagTree vLLM 基础镜像通过了单 die 图测试。同板双 die 的 PyNccl AllReduce 及图重放在 CoreX `4.5.0.20260629` 环境通过。整模使用这个 CoreX 环境和独立挂载的 vLLM `0.24.0`、vLLM-Plugin-FL `0.3.0rc0`。910C 对照记录使用 vLLM `0.20.2`。

BF16 权重分片后平均约 28.4 GiB/die，32K BF16 KV 缓存另占约 1.5 GiB/die。默认编译配置下每 die 的运行时内存加 32K KV 超出 32 GiB。关闭 Inductor 编译、设置可扩展显存段并分配 258 个 KV 页后，完成两轮预热和十二轮计时。每轮维持 8K Prefill 分块和 `FULL_DECODE_ONLY`，两个 die 各实际重放 127 次，输出 token 哈希与 910C 一致。无 CPU offload。

| vLLM 0.24.0 + FL 的 BF16 | 十二轮中位数 |
| --- | ---: |
| Prefill | 61.465 s |
| Decode | 6.428 s |
| 全请求 | 67.899 s |

原始记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/vllm-graph-32k-bf16-june-sampler/requests.json`。测量脚本为 `qwen3_int8/bench_vllm_graph_32k.py`。

### vLLM BF16 Prefill Profiling

用同一固定请求在 rank 0 采集一次 Prefill trace，采集在首次 Decode 图重放前结束。共捕获 192 次 `kernel_unified_attention` 调用，四个 8K 分块、每块 48 层。各块实际需要读取到 8K、16K、24K 和 32K 总 KV，其 Attention 核时间累计为 3.59、10.62、17.67 和 24.75 s。

| rank 0 核函数 | 累计设备时间 |
| --- | ---: |
| Triton `kernel_unified_attention` | 56.624 s |
| `fused_moe_kernel` | 2.570 s |
| ixCCL BF16 AllReduce | 0.650 s |

Attention 占该 rank 的 GPU 核函数累计时间 92.1%。最后一个分块的 Attention 逐层中位数为 515.3 ms。已有 ixFormer 同形状 FP16 Attention 单测从 Q 和分页 KV 就绪计时，为 23.988 ms。该单测与 BF16 整模的精度和派发不同，可用于选择优先验证的后端。

原始 trace 位于 `u79:/data1/flagos-qwen3-tiangai150/reports/vllm-graph-32k-bf16-june-prefill-profile/prefill-rank0.json`。性能比较使用关闭 profiler 的十二轮中位数。

### 单板双 die 的 vLLM 整模对照

在同一张天垓 150 板上，三组都在 Prefill 和 Decode 调用 CoreX 4.5.0.20260629 的 ixFormer 分页 Attention。KV 缓存为 BF16，每层的 K、V 分别按 `[页, KV头, 页内token, head_dim]` 连续分配，直接读取 vLLM 写入的页。浮点组使用原始 Qwen3-30B-A3B-Instruct-2507 权重和 ixFormer 的 BF16 分组 GEMM、GEMV。W8A8 使用已归档的 `compressed-tensors` 检查点和 ixFormer 的逐 token 动态定标、稠密 INT8 投影、Prefill 分组 GEMM 和 Decode 分组 GEMV。

| 路径 | Prefill 中位数（s） | Decode 中位数（s） | 全请求中位数（s） | 全请求样本范围（s） |
| --- | ---: | ---: | ---: | ---: |
| 原版 BF16、ixFormer Attention 和 MoE | 5.867 | 2.871 | 8.747 | 8.737–8.750 |
| 厂商 W8A8 | 5.259 | 2.624 | 7.892 | 7.890–7.896 |
| 厂商 W8A8 加首层 `o_proj` Triton-TLE GEMM | 5.271 | 2.644 | 7.925 | 7.918–7.936 |

相对同卡 BF16，厂商 W8A8 的 Prefill、Decode 和全请求加速比分别为 1.116×、1.094× 和 1.108×。只接入厂商 Attention 时，BF16 的三项中位数为 7.496、3.386、10.890 s。再接入厂商 BF16 MoE 后，Prefill 降至 5.867 s。这次 W8A8 对照采用后者作为浮点基线。

910C 现有 BF16 同负载结果为 2.096、1.579、3.685 s，对应天垓 BF16 的时延倍数为 2.80、1.82、2.37。两台机器的 vLLM 版本、后端和缓存池容量不同。910C 归档的优化 W8A8 路径为 1.740、1.055、2.799 s，包含 INT8 KV 和 910C 特化 Attention。跨芯片结果反映各自现有系统栈。

TLE 组只换首层 `model.layers.0.self_attn.o_proj` 的矩阵乘和缩放写回，沿用 ixFormer 的激活定标及该层的 INT8 权重。每个 die 在真实请求的 Prefill `M=8192` 取前 8 行，在 Decode 图重放取 `M=1`，两种形状均为 `N=K=2048`。以相同 INT8 码和尺度计算 PyTorch INT32 累加及 BF16 输出，四组相对 L2 均为 0。验证单独运行，正式计时关闭张量取样。该替换使同卡 W8A8 全请求中位数增加 33.3 ms，约 0.42%。

三组使用同一容器基础镜像 `f7ca2198aa97`、vLLM `0.24.0`、Plugin-FL `0.3.0rc0`、PyTorch `2.10.0+corex.4.5.0.20260629`、ixFormer `0.7.0+corex.4.5.0.20260629` 和 FlagTree `0.6.0+iluvatar.git7d5dbab6`。`vllm_t150_attention.py` 与 `vllm_t150_ixformer.py` 用于当前驱动环境的算子派发和布局对接。直接运行厂商 CoreX 5.1 整镜像在 `cudaGetDeviceCount` 报错 803。

复跑时用 `bench_vllm_graph_32k.py --compile-mode 0 --kv-blocks 258`，并传入对应模型、原始 BF16 tokenizer、固定轨迹和新的输出路径。三组均设 `FLAGOS_T150_ATTENTION=prefill-decode`。浮点组设 `FLAGOS_T150_FLOAT_MOE=1`，两组 W8A8 设 `FLAGOS_T150_IXFORMER=1`，TLE 组另设 `FLAGOS_T150_SHARED_GEMM=1`。TLE 对拍另设 `FLAGOS_T150_VERIFY=1` 并传入 `--warmup 0 --repeats 1`。

原始样本在 `u79:/data1/flagos-qwen3-tiangai150/reports/` 下的 `vllm-graph-32k-bf16-ixformer-attn-float-moe/`、`vllm-graph-32k-w8a8-ixformer-attn/`、`vllm-graph-32k-w8a8-ixformer-attn-tle-verify/` 和 `vllm-graph-32k-w8a8-ixformer-attn-tle-measure/`。只替换 Attention 的 BF16 结果位于 `vllm-graph-32k-bf16-ixformer-attn/`。每组日志和 `requests.json` 记录实际派发、两 die 图重放次数和逐轮时延。

## 48 层的通用算子接入

完整路径采用同一 W8A8 检查点和 32K 固定请求。48 层的 QKV 和 Attention 输出投影走通用 INT8 GEMM。专家 gate/up 和 down 走同一乘加实现的分组扩展，设备端根据每个专家的 token 数生成分块。RMSNorm 同时输出 BF16 和 INT8 码及尺度，供路由和后续投影分别消费。SwiGLU 直接给 down 输出 INT8 码及尺度。

分页 Attention 采用 INT8 QK、FP32 在线 Softmax 与 FP16 PV，输出 BF16。K、V 的 INT8 码和逐 token、逐头 FP32 尺度写入原有预留页，页池容量仍是 258。独立低比特 Softmax 有单测，整模 Softmax 在分页 Attention 内执行。W8A8 检查点使用浮点 MoE 路由投影和 LM head。vLLM 管理调度、页表和图重放，ixFormer 提供专家路由索引、路由输出规约及输出投影输入定标。

每个 die 在四个 Prefill 分块中分别记录到 192 次 QKV 投影、输出投影、专家 gate/up、SwiGLU、专家 down、写页和 Attention，另有 384 次 RMSNorm 定标和 388 次浮点 RMSNorm，后者包括 Q/K Norm 和最后一层后的 Norm。Decode 图捕获也核对了 48 层派发，每条请求实际重放 127 次。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） | 正式轮数 |
| --- | ---: | ---: | ---: | ---: |
| 厂商 W8A8 | 5.259 | 2.624 | 7.892 | 12 |
| 48 层通用接入，Q32×K64 | 94.381 | 7.569 | 101.965 | 3 |
| 48 层通用接入，天垓 Prefill Q64×K64 | 63.089 | 7.573 | 70.669 | 3 |

通用路径预热一轮，正式计时关闭 profiler。全请求样本为 101.965、101.956 和 102.032 s。原始请求记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/portable-full-shared-r0/requests.json`。

### 同精度验证

独立 PyTorch 参考和候选 kernel 在同一台天垓服务器上运行。分组 GEMM 还核对了图重放时设备端专家计数变化的情况。分页 Attention 用 8K 新查询、32K 总 KV、乱序物理页，在三个查询位置各抽两个头比对。表中的相对 L2 是算子输出误差，整模计时使用固定生成轨迹。

| 算子 | 相对 L2 |
| --- | ---: |
| 投影和专家 GEMM | 0 |
| RMSNorm 浮点输出 | 0 |
| RMSNorm INT8 输出 | 0.04553% |
| SwiGLU INT8 输出 | 0.03033% |
| 独立 INT4、INT8 Softmax | 0.00914%、0 |
| 分页 Attention，Q32×K64 | 0.10847% |

原始验证报告位于 `u79:/data1/flagos-qwen3-tiangai150/reports/portable-verify-r0/validation.json`。

### 第一轮天垓特化

完整接入后另起一条请求采集 Prefill trace。rank 0 的 GPU kernel 累计 94.414 s，其中融合分页 Attention 占 63.188 s，约 67%。四个 8K 分块的 Attention 累计耗时分别为 3.963、11.819、19.715 和 27.691 s。分组专家 GEMM 累计 12.907 s。通过 trace 的关联 ID 找到 `vllm::moe_forward` 内的 `index_select`，其二维复制核累计 11.799 s，索引核累计 2.971 s。各分项采用单 die 的 GPU 事件累计时间。

针对耗时最长的 8K 新查询、32K 总 KV 分块，保持分页输入和精度合同一致，每组用两次预热和五次设备事件计时。逐次调整一个分块维度。

| Prefill 分块 | Attention 中位数（ms） | 对 PyTorch 相对 L2 |
| --- | ---: | ---: |
| Q32×K64 | 584.045 | 0.11653% |
| Q32×K128 | 1,547.883 | 0.11689% |
| Q64×K64 | 293.972 | 0.11653% |

Q64×K64 的单核用时降至 50.3%。扩大 Q tile 会减少相同 KV 页对应的 Q tile 数。把该配置用于 48 层 Prefill，Decode 使用 Q32×K64。原始分块实验位于 `u79:/data1/flagos-qwen3-tiangai150/reports/portable-attn-sweep-r0/sweep.json`。

整模三轮墙钟样本为 70.673、70.643、70.669 s。相对通用接入首版，Prefill 加速 1.496×，全请求加速 1.443×，Decode 中位数相差 3.8 ms。与厂商 W8A8 相比，当前全请求时延仍为 8.95 倍。三组的权重路径、请求和图配置一致，正式计时均关闭 profiler。两组通用模型各预热一轮，厂商 W8A8 预热两轮。

| rank 0 Prefill GPU 事件累计 | Q32×K64（s） | Q64×K64（s） |
| --- | ---: | ---: |
| 融合分页 Attention，192 次 | 63.188 | 31.929 |
| 分组专家 GEMM，384 次 | 12.907 | 12.906 |
| MoE 索引和二维复制 | 14.770 | 14.768 |
| GPU kernel 总计 | 94.414 | 63.010 |

复采中 Attention 累计减少 31.26 s，接近整条请求减少的 31.30 s。最后一个分块的 Attention 累计时间由 27.691 s 降到 13.991 s。优化后，Attention 仍是最大的单项，MoE 的索引和二维复制累计超过专家分组 GEMM。用于复采的请求在三轮正式计时之后单独运行。

通用版 TTGIR 中，QK 是 INT8×INT8 到 INT32 的 `tt.dot`，PV 是 FP16×FP16 到 FP32 的 `tt.dot`，二者都使用 `iluvatar_mma` 布局。分块对照保持 FlagTree 版本和 vLLM 图配置一致，单独调整 Prefill Q tile。

两份 Prefill trace 分别为 `u79:/data1/flagos-qwen3-tiangai150/reports/portable-full-shared-r0/prefill.json` 和 `u79:/data1/flagos-qwen3-tiangai150/reports/portable-full-q64k64-r1/prefill.json`。特化组的逐轮计时和两 die 执行记录在同目录的 `requests.json`。

### 复跑完整接入

在天垓宿主机上将 `src` 设为本次代码的检出目录。启动脚本默认从 `/data1/flagos-qwen3-tiangai150` 读取 vLLM、权重及固定轨迹。下面的命令分别运行独立正确性验证、分块对照和两组整模计时。整模各计时三轮，并在之后单独采集一轮 Prefill trace。每个容器退出后再启动下一条命令，使用新的容器名和报告目录。

```bash
bash "$src/qwen3_int8/run_t150_portable.sh" "$src" portable-recheck-verify verify --output /reports/validation.json
bash "$src/qwen3_int8/run_t150_portable.sh" "$src" portable-recheck-sweep verify \
  --attention-only --tiles 32x64,32x128,64x64 --repeats 5 --output /reports/sweep.json
FLAGOS_T150_PREFILL_TILE=32x64 bash "$src/qwen3_int8/run_t150_portable.sh" "$src" portable-recheck-r0 bench \
  --warmup 1 --repeats 3 --prefill-trace-after /reports/prefill.json
FLAGOS_T150_PREFILL_TILE=64x64 bash "$src/qwen3_int8/run_t150_portable.sh" "$src" portable-recheck-r1 bench \
  --warmup 1 --repeats 3 --prefill-trace-after /reports/prefill.json
```

## 32K W8A8 通用路径的耗时归因

在同一张天垓 150 板上顺序运行原生 ixFormer W8A8 和 48 层通用接入。两组使用相同检查点、32K 输入和 128 token 固定输出轨迹、8K Prefill 分块、258 个 KV 页及 `FULL_DECODE_ONLY`。每组一轮预热、一轮关闭 profiler 的正式计时和一轮单独 trace。两 die 各重放 127 次 Decode 图。

| 同场正式计时 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 原生 W8A8 | 5.258 | 2.629 | 7.897 |
| 通用版 Q128×K64 | 47.528 | 7.556 | 55.094 |

全请求多 47.197 s，Prefill 多 42.270 s，Decode 多 4.927 s。此前各组重复计时的全请求中位数为 7.892 s 和 55.156 s。

| rank 0 Prefill GPU 事件累计 | 原生 W8A8（s） | 通用版（s） | 增量（s） |
| --- | ---: | ---: | ---: |
| MoE 范围 | 1.112 | 28.575 | 27.463 |
| 其中分组 GEMM 相关核 | 0.515 | 12.908 | 12.393 |
| 其中 `index_select` 的索引核和二维复制核 | 0 | 14.771 | 14.771 |
| 分页 Attention 主核 | 2.762 | 16.483 | 13.721 |
| 稠密投影 GEMM | 0.123 | 1.044 | 0.922 |

MoE 范围通过 `vllm::moe_forward` 与 GPU 事件关联 ID 定位。通用路径每次有三处 `aten::index_select`。FP32 scale 扩展的索引核累计约 1.4 ms，主要搬运是 INT8 激活展开与专家 Down 输出回填。Down 的 BF16 输出为 `[65,536, 2,048]`，每 die、每层、每分块 256 MiB。Down 回填对应 2.425 s 索引核和 9.865 s 额外二维复制，其中 PyTorch 调用链经过 `contiguous`、`clone` 和 `copy_`。ixFormer 把展开和定标合在同一入口，并把输出回填索引交给 Down 分组矩阵乘。

`flag_gems/ops/index_select.py` 的 `dim_compress` 先把被索引轴移到末尾并连续化，索引后再把输出轴移回并连续化。用同一组矩阵和索引切换 `flag_gems.use_gems()`，INT8 激活展开从 0.643 ms 增到 14.119 ms，BF16 Down 回填从 1.426 ms 增到 79.292 ms，输出逐元素相同。CoreX 默认路径只调用一个向量 gather。FlagGems 路径出现两个二维复制核，BF16 的两次 `clone` 分别为 `[2,048, 65,536]` 和 `[65,536, 2,048]`，与整模 trace 对应。结果和含形状的 trace 在 `u79:/data1/flagos-qwen3-tiangai150/reports/gap-native-moe-probe-v1/flag-gems-index-select/`。

两组 Prefill 都执行 192 次 Attention。通用版的 Q/K/V 逐 token 定标核累计 0.120 s，主要差值来自分页 Attention 主核。MoE 与 Attention 的累计增量合计约 41.18 s。表中各项为同一 die 的 GPU 时间，分组 GEMM 和索引复制计入 MoE 行。

完整请求 trace 用 `--request-trace-after` 采集。首个 Decode 图启动前标记 `FLAGOS_T150_DECODE_BEGIN`。本镜像的采集记录展示 127 次图启动及图外核，Decode 图内瓶颈用整条 MoE 的定向替换和固定形状单步测试核对。原始记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/gap-w8a8-v2/`。通用分块基线见 [双端通用 Attention 记录](shared-paged-attention.md#天垓-32k-整模复验)。

### 固定形状微测

用相同 INT8 激活、权重、scale 和专家计数对比分组计算。Prefill 模拟 8,192 token 的八路由，128 个专家均有数据。Decode 模拟单 token 的八个活跃专家，每个专家一行。各组七轮设备事件计时，抽样输出的相对 L2 均为 0。

| 路径 | 厂商 | 通用版 |
| --- | ---: | ---: |
| Prefill Gate/Up 分组 GEMM | 1.103 ms | 44.465 ms |
| Prefill Down 分组 GEMM | 1.383 ms | 22.928 ms |
| 单 token Gate/Up | 42.919 µs | 176.189 µs |
| 单 token Down | 30.281 µs | 92.054 µs |
| 32K KV 就绪的单步 Attention 图重放 | 77.381 µs | 521.892 µs |

Decode 的厂商路径使用分组 GEMV，通用版沿用 M tile 为 32 的分组 GEMM。在单 token 场景，每个命中的专家只有一行有效输入。Attention 单测以 Q 和各自的分页 KV 就绪为起点，通用路径计入 Q 定标。微测记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/gap-native-moe-probe-v1/micro.json`。

### 只恢复厂商 MoE 的整模对照

在通用路径上替换全部 48 层的 MoE 展开、两次专家投影、SwiGLU、写回和规约。Q128×K64 分页 Attention、稠密投影、RMSNorm 及图和请求配置沿用通用版。两 die 分别核对 Prefill 192 次厂商 MoE 和 192 次通用 Attention，Decode 图捕获 48 次厂商 MoE，实际每条请求各重放 127 次。

一轮预热后三轮正式计时的中位数为 Prefill 20.154 s、Decode 6.268 s、全请求 26.432 s。相对同场全通用路径，分别收回 27.374、1.288 和 28.663 s。Prefill 的实测节省与两份 trace 的 MoE 累计增量 27.463 s 接近。恢复厂商 MoE 后，距原生 W8A8 的 Prefill 差值为 14.896 s，同场 Attention GPU 核累计差值为 13.721 s。Decode 的残差为 3.639 s，单步图微测也定位到通用分页 Attention 仍有较大差距。

定向替换的私有源码位于 `u79:/data1/flagos-qwen3-tiangai150/source/gap-native-moe-probe-v1/`，计时位于同名 `reports` 目录的 `requests.json`。

## FlagGems 排除对照

910C 归档的 32K 整模启动配置使用 `VLLM_PLUGINS=ascend` 与 `USE_FLAGGEMS=0`。[910C 归档启动脚本](../backends/ascend_910c/replay/c8-decode-host-compat-v2/w8a8-input/run.sh)

天垓镜像中 vLLM-Plugin-FL 的默认 `iluvatar.yaml` 将 `flagos_blacklist` 设为空列表。`VLLM_FL_FLAGOS_BLACKLIST=index_select` 令 worker 在注册 FlagGems 算子时排除 `index_select`。`USE_FLAGGEMS=0` 关闭 worker 的 FlagGems ATen 注册。当前镜像的黑名单环境变量会覆盖平台清单，使用已有自定义清单时可将 `index_select` 加入原有逗号分隔列表。

两种设置均由启动脚本传入测试容器，各自启动 vLLM。共用 Q128×K64 通用路径、固定 32K 输入和 128 输出轨迹、单板双 die TP=2、258 个 KV 页及 `FULL_DECODE_ONLY`。选择性排除组预热一轮、正式计时两轮，再单独采集一条请求的 Prefill trace。原配置沿用前一节的一轮正式计时。

| 天垓通用版 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 原 FlagGems 配置 | 47.528 | 7.556 | 55.094 |
| 只排除 `index_select` | 32.753 | 7.398 | 40.161 |
| 关闭 FlagGems，补齐 MoE 之前 | — | — | 引擎初始化失败 |
| 关闭 FlagGems，补齐 MoE 之后 | 32.339 | 7.051 | 39.399 |

选择性排除的两次全请求分别为 40.145 和 40.177 s。两 die 均保持已验证的 48 层派发计数及 127 次图重放。Prefill trace 中，MoE 的 576 次 `index_select` 走 CoreX 原生 gather，GPU 累计 0.403 s。原配置下对应的 FlagGems 索引核和二维复制累计为 14.771 s。选择性排除后，Attention 主核和分组 GEMM 分别累计 16.506 s 与 12.907 s。

补齐回退前，`USE_FLAGGEMS=0` 组在启动期间执行 MoE 路由，报 `No available implementation for op='topk_softmax'. Registered: []`。同一版本的 PyTorch 回退注册因 `ReferenceBackend` 缺少 `moe_align_block_size` 而提前中断。该组没有正式样本。

原始报告位于 `u79:/data1/flagos-qwen3-tiangai150/reports/flaggems-exclusion-v1/`。

```bash
USE_FLAGGEMS=1 VLLM_FL_FLAGOS_BLACKLIST=index_select FLAGOS_T150_PREFILL_TILE=128x64 \
  bash "$src/qwen3_int8/run_t150_portable.sh" "$src" flaggems-exclude-index-select bench \
  --warmup 1 --repeats 2 --prefill-trace-after /reports/prefill.json
```

### 关闭 FlagGems 时的 MoE 回退

天垓当前镜像的 vLLM 没有 `_moe_C` 的这两个算子。运行脚本收到 `USE_FLAGGEMS=0` 时，在容器中只读挂载修复后的注册模块。模块逐项注册当前 FL 版本提供的 PyTorch 回退，MoE 的 `topk_softmax` 和 `moe_align_block_size` 则注册为天垓 ixFormer 实现。[注册模块](../qwen3_int8/vllm_t150_reference_ops.py)

`topk_softmax` 接受 BF16 或 FP32 路由分数，向 ixFormer 传 FP32，并按 vLLM 请求对入选权重归一化。`moe_align_block_size` 保留 vLLM 的 padding 标记、专家映射和固定输出容量。对 1、3、8192 行以及空输入的单算子验证覆盖了路由权重、专家索引、分块填充和图重放。路由权重对同语义 PyTorch 参考的最大相对 L2 为 `7.56e-8`，专家索引和填充逐项一致。单测脚本和日志位于 `u79:/data1/flagos-qwen3-tiangai150/reports/flaggems-off-ixformer-v1/`。

全关组的两轮正式计时分别为 39.393 和 39.406 s。两个 die 的 48 层派发覆盖与选择性排除组一致，每轮各重放 127 次 Decode 图。相较选择性排除组，全请求中位数节省 0.762 s。整模的 MoE 路由命中 ixFormer `topk_softmax`，专家分块对齐由单算子验证覆盖。Prefill trace 中，576 次 MoE 索引仍由 CoreX gather 执行，rank 0 的 GPU 累计为 0.404 s。

用下面的命令复跑关闭 FlagGems 的 32K 对照。

```bash
USE_FLAGGEMS=0 FLAGOS_T150_PREFILL_TILE=128x64 \
  bash "$src/qwen3_int8/run_t150_portable.sh" "$src" flaggems-off-ixformer-v1 bench \
  --warmup 1 --repeats 2 --prefill-trace-after /reports/prefill.json
```

## 关闭 FlagGems 后的内核优化

32K 基线的 rank 0 Prefill trace 中，分页 Attention 主核累计 16.477 s，专家分组 GEMM 累计 12.908 s，合计占 Prefill 墙钟时间约 91%。同请求原生 W8A8 的两项对应时间为 2.762 s 和 0.515 s。

### MoE 权重布局和分块

从实际模型每个 die 的专家投影形状出发，测试 128 个专家、共 65,536 个路由行。原路径将 `[专家, N, K]` 权重转为 K 跨步的存储顺序，再运行 32×32×64 的分组 GEMM。天垓的通用路径现在在加载时保留 K 连续布局，大 Prefill 分块用 128×128×128、四个 warp 和一级流水。每个专家的行和 tile 偏移均在设备端生成。编译 IR 确认两组均使用 `llvm.bi.matrix.mad.i32x4.i8x8`。扩大 tile 并继续加深流水的候选发生了寄存器溢出，设备时间增加。

| 固定形状 | 原配置 | 优化配置 | 对同精度参考 |
| --- | ---: | ---: | ---: |
| Prefill Gate/Up | 44.186 ms | 9.594 ms | 抽样 PyTorch 输出逐元素一致 |
| Prefill Down | 22.695 ms | 6.955 ms | 抽样 PyTorch 输出逐元素一致 |
| 单 token Gate/Up，已用 K 连续布局 | 101.185 µs | 52.908 µs | 相对 L2 为 0 |
| 单 token Down，已用 K 连续布局 | 56.185 µs | 36.862 µs | 相对 L2 为 0 |

Prefill 的每个候选全量输出也与同一份已对拍输出一致。单 token 测试使用 16×128×128 和一级流水，八个活跃专家各一行。只改权重布局和 Prefill 分块的完整接入对照把全请求从 39.399 s 降至 28.906 s，Prefill 从 32.339 s 降至 22.601 s。rank 0 的分组 GEMM 从 12.908 s 降至 3.171 s，Attention 为 16.476 s。

### 分页 Attention

Prefill 以 8,192 新查询、32,768 总 KV、乱序物理页测试。Q256×K64 配八个 warp 和一级流水。V 页在调用中转置为 `[页, KV 头, head_dim, 页内 token]`，使 FP16 PV 的归约维度连续。转置计入设备事件计时，尺度和页表沿用运行时输入。新配置的中位数为 118.100 ms，同场 Q128×K64 基线为 148.760 ms。新配置的抽样相对 L2 为 0.11653%。固定形状试验还将同一组 INT8 码转成 FP16 重新计算 QK。Q256×K64 的该候选用时 142.514 ms，同场 INT8 QK 用时 126.094 ms。

Decode 用固定页池、32,895 有效 KV、单 token 图重放测试。Q tile 从 32 降到 16，KV 分段从 1,024 降到 256，使用两个 warp 和一级流水。图单步从 526.135 µs 降至 269.869 µs，抽样相对 L2 为 0.07864%。这项计时从 Q 的 INT8 码和分页 KV 就绪开始，包含分段 Attention 及归并。

### 32K 完整接入复测

两组优化用相同的 W8A8 检查点、32K 输入、128 token 固定输出轨迹、单板双 die TP=2、258 个 KV 页和 `FULL_DECODE_ONLY`。两轮正式计时前各预热一次，Prefill trace 独立采集。两 die 的 48 层通用算子派发覆盖一致，正式样本均各自重放 127 次 Decode 图。

| 路径 | Prefill 中位数（s） | Decode 中位数（s） | 全请求中位数（s） |
| --- | ---: | ---: | ---: |
| 原生 W8A8 归档对照 | 5.258 | 2.629 | 7.897 |
| FlagGems 全关的通用基线 | 32.339 | 7.051 | 39.399 |
| MoE 布局和 Prefill 分块 | 22.601 | 6.294 | 28.906 |
| MoE 与分页 Attention 联合优化 | 19.425 | 4.131 | 23.565 |

联合优化组的正式全请求样本为 23.584 和 23.545 s。相对全关基线，全请求加速 1.672×，仍为同卡原生 W8A8 时延的 2.984 倍。rank 0 Prefill trace 中，分页 Attention 主核由 16.477 s 降至 13.111 s，四个分块分别为 0.900、2.482、4.048 和 5.681 s。专家分组 GEMM 累计 3.173 s。相对原生路径，Attention 主核的 Prefill 时间差仍约为 10.35 s。

原始记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/` 下的 `portable-profile-tile-r1/`、`gemm-layout-tile-r2/`、`portable-kernel-diagnostic-r3/`、`attention-value-layout-r3b/` 和 `portable-attention-moe-r4/`。最后一组附已验证的源码归档与单算子脚本。

```bash
USE_FLAGGEMS=0 FLAGOS_T150_PREFILL_TILE=256x64 \
  bash "$src/qwen3_int8/run_t150_portable.sh" "$src" portable-attention-moe-r4 bench \
  --warmup 1 --repeats 2 --prefill-trace-after /reports/prefill.json
```

### 页内块指针的 32K 图配置复测

保持同一检查点、单板双 die TP=2、258 页和 `FULL_DECODE_ONLY`。Prefill 仍按 Q256×K64 派发，K/V 采用页内块指针读取，V 转置期间转换为 FP16 临时页。两轮正式计时前预热一次，另外采集一轮 Prefill trace。

| 路径 | Prefill 中位数（s） | Decode 中位数（s） | 全请求中位数（s） |
| --- | ---: | ---: | ---: |
| 厂商 BF16 归档对照 | 5.867 | 2.871 | 8.747 |
| 厂商 W8A8 归档对照 | 5.258 | 2.629 | 7.897 |
| 改动前通用版 | 19.425 | 4.131 | 23.565 |
| 页内块指针通用版 | 11.022 | 4.131 | 15.163 |

相对改动前通用版，Prefill 和全请求分别快 1.76× 和 1.55×。rank 0 的 192 次 Prefill Attention 主核累计从 13.111 s 降到 5.702 s。原始请求数据和 trace 位于天垓 `reports/fp16-parity-runtime-n/`。单算子图重放记录见 [双端算子对照](shared-paged-attention.md#图模式性能对照)。

### Q 头分组的 32K 图配置复测

同一张板启用 `FLAGOS_T150_PREFILL_TILE=256x128`。符合 8K 新 query、128 页长和每 KV 头对应 8 个 Q 头的 Prefill，由 8 个 Q 头共用 tile，按 8K KV 分段归并。两轮正式计时前预热一次，另用一轮采集 rank 0 的 Prefill trace。每轮两个 die 分别重放 127 次 Decode 图。

| 通用实现 | Prefill 中位数（s） | Decode 中位数（s） | 全请求中位数（s） | Attention 和归并累计（s） |
| --- | ---: | ---: | ---: | ---: |
| 页内块指针，Q256×K64 | 11.022 | 4.131 | 15.163 | 5.702 |
| 8 个 Q 头共用 tile，Q256×K128 | 9.949 | 4.129 | 14.088 | 4.634 |

8K、16K、24K、32K 四个分块的 Attention 加归并累计由 0.403、1.079、1.762、2.458 s 变为 0.315、0.881、1.448、1.989 s。三个长分块合计新增 0.084 s 归并耗时。两个 die 分别在四个分块抽样对照 PyTorch 同精度参考，最大相对 L2 为 0.0111%。请求、对拍和 trace 位于天垓 `reports/attn-graph-grouped-c-runtime/`。

### 天垓 Prefill 分页 Attention 特化

单 die 固定 8,192 新 query、16 个 Q 头、2 个 KV 头、128 维和 128 token 页长。通用对照为自动调优选出的 Q256×K128、8 个 Q 头共用 tile 和长 KV 每 8K 归并。两侧均为 INT8 QK、FP32 在线 Softmax、FP16 PV、BF16 输出，图重放时延包含 Q 定标和 KV 写页。

当前通用主核在 32K 图形状使用每线程 256 个寄存器，编译产物报告 10 个 spill。以同图去掉 PV 的诊断子图为 30.78 ms，完整图为 42.62 ms。前移 V 或加深流水，编译产物的共享内存需求由 64 KiB 增至 80 或约 97 KiB，完整图时延升至 84–100 ms。缩小 Q tile 或加到 16 个 warp 消除了部分候选的 spill，最佳时延仍为 47.23 ms。

特化把整段可见的前缀分段和含因果尾页的分段各自编译。前缀循环只检查物理页是否有效。最后一段在循环中处理完整页，再对最后一页应用逐 query 的因果掩码。Q 尺度乘 Softmax 系数移到循环外。对同一 INT8 QK tile 做独立诊断时，普通 `tl.load` 的点积与 PyTorch 不一致，沿用项目 TLE 读入后所有 INT32 点积逐元素一致。

| 总 KV | 通用图重放（ms） | 特化图重放（ms） | 时延下降 | 对同实现 PyTorch 全量相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| 8K | 7.34 | 6.44 | 12.3% | 0.00685% |
| 16K | 19.17 | 16.65 | 13.2% | 0.01436% |
| 24K | 31.28 | 26.83 | 14.2% | 0.01524% |
| 32K | 42.60 | 36.05 | 15.4% | 0.01561% |

四档的图重放均与已对拍的输出逐元素一致。另在 32K 页表挖掉一个前缀页和最后一个尾页，特化对通用版的相对 L2 为 0.01589%，图重放输出逐元素复验通过。

代码由 `qwen3_int8/t150_prefill_attention.py` 实现，设置 `FLAGOS_T150_SPECIALIZED_PREFILL=1` 可在天垓的通用 vLLM 接入中启用。匹配固定单序列 Prefill 的已验证形状时走特化，其他调用走原调度。单测原始报告位于 `reports/t150-spec-prefill-validate-QCUgcA/`。流水和寄存器诊断分别见 `reports/t150-spec-prefill-pipeline-h0bs8J/`、`reports/t150-spec-prefill-liveness-MDBQxy/` 和 `reports/t150-spec-prefill-score-ucUTIF/`。

整模复测沿用 32K 输入、128 输出的固定轨迹和单板双 die TP=2。首个计时请求记录各 rank、各上下文长度实际命中的特化次数，Prefill trace 另行采集。

| 路径 | Prefill 中位数（s） | Decode 中位数（s） | 全请求中位数（s） |
| --- | ---: | ---: | ---: |
| 原生 W8A8 归档对照 | 5.258 | 2.629 | 7.897 |
| 同场通用版 | 9.955 | 4.124 | 14.088 |
| 仅启用天垓 Prefill Attention 特化 | 9.267 | 4.130 | 13.404 |
| 同时启用 Prefill 和 Decode Attention 特化 | 9.275 | 3.517 | 12.800 |

两组各预热一次，正式样本均在关闭 profiler 时测得。Prefill 特化组两个 die 在四档上下文各命中 48 层，每条请求各重放 127 次 Decode 图。相对同场通用版，Prefill 缩短 6.9%，全请求缩短 4.9%。rank 0 的 Attention 主核加归并累计从 4.629 s 降到 3.947 s，专家分组 GEMM 仍累计 3.171 s。原始请求和 trace 位于天垓 `reports/t150-spec-prefill-validate-qcugca-common/` 及 `reports/t150-spec-prefill-validate-qcugca-specialized/`。

```bash
USE_FLAGGEMS=0 FLAGOS_T150_PREFILL_TILE=256x128 FLAGOS_T150_SPECIALIZED_PREFILL=1 \
  bash "$src/qwen3_int8/run_t150_portable.sh" "$src" t150-specialized-prefill-32k bench \
  --warmup 1 --repeats 3 --prefill-trace-after /reports/prefill.json
```

### 天垓 Decode 分页 Attention 特化

单 die 上固定 1 个 query、32,895 个有效 KV、258 个乱序物理页、16 个 Q 头和 2 个 KV 头。每个程序读取一页，计算 INT8 QK、FP32 Softmax 和 FP16 PV 的局部分子及分母。归并时每个程序负责 16 个输出通道，原通用版每个程序负责整头的 128 个通道。

| 路径 | 19 次图重放中位数（µs） | 对各自 PyTorch 参考的全量相对 L2 |
| --- | ---: | ---: |
| 原生 ixFormer FP16，含 PyTorch 写页 | 91.48 | 0.03039% |
| 通用 INT8 KV，含 Q 定标和写页 | 291.21 | 0 |
| 天垓分页特化，含 Q 定标和写页 | 190.50 | 0.03012% |

两条低比特路径采用相同的整数码、尺度粒度和 PV 精度。图重放分别与各自通过对拍的输出逐元素一致。特化比通用版快 1.53×，仍是厂商路径的 2.08 倍时延。原始记录分别位于天垓 `reports/t150-page-decode-68pvqx-common/decode.json` 和 `reports/t150-page-decode-68pvqx-specialized/decode.json`。

整模同时开启两项 Attention 特化后，三个正式全请求样本为 12.808、12.799 和 12.800 s。各 die 图捕获均命中 48 次 Decode 特化，随后每条请求各重放 127 次。相对仅启用 Prefill 特化的对照，Decode 缩短 0.613 s，Prefill 中位数相差 8 ms。全请求仍是原生 W8A8 归档对照的 1.62 倍。请求和 trace 位于天垓 `reports/t150-page-decode-68pvqx-e2e/`。

```bash
bash "$src/qwen3_int8/run_t150_portable.sh" "$src" t150-decode-check attention \
  --device cuda:0 --operator attention --queries 1 --keys 32895 --paged --fp16-pv \
  --graph --full-reference --include-kv-update --native-paged-flash --t150-decode \
  --warmup 4 --repeats 19 --output /reports/decode.json

USE_FLAGGEMS=0 FLAGOS_T150_PREFILL_TILE=256x128 \
  FLAGOS_T150_SPECIALIZED_PREFILL=1 FLAGOS_T150_SPECIALIZED_DECODE=1 \
  bash "$src/qwen3_int8/run_t150_portable.sh" "$src" t150-attention-check bench \
  --warmup 1 --repeats 3 --request-trace-after /reports/request-trace.json
```

### 天垓 MoE 的路由融合实验

单 die 用 128 个专家、每 token 八条路由和实际 Qwen3 TP=2 投影尺寸。Gate/Up 直接索引 token，Down 直接写输出路由顺序。单 token 另测按路由读专家权重的 GEMV。计时均为设备事件包围图重放。

| 路径 | 原生 W8A8 | 通用 W8A8 | 路由特化 |
| --- | ---: | ---: | ---: |
| Prefill Gate/Up，8,192 token | 1.08 ms | 10.31 ms | 12.73 ms |
| Prefill Down，8,192 token | 1.34 ms | 8.31 ms | 8.51 ms |
| Decode Gate/Up，单 token | 49.82 µs | 61.69 µs | 80.00 µs |
| Decode Down，单 token | 37.35 µs | 43.05 µs | 34.31 µs |

Gate/Up 的原生计时从专家顺序的 INT8 激活就绪开始，另外两组含展开或融合读入。三组 Down 均写回原始路由顺序。同精度 PyTorch 的抽样相对 L2 均为 0。单 token 替换图输入中的专家 ID 后再次重放，GEMV、SwiGLU 和 Down 组合输出也通过对拍。Prefill 的融合索引增加了 Gate/Up 时延，本轮整模沿用原有 Prefill 专家 GEMM。原始记录位于 `reports/t150-routed-moe-vwtkx2/moe.json`。

### 天垓 MoE 的块指针和图内路由

Prefill 保留专家顺序的连续激活，用块指针读取激活与权重。Down 将结果直接写回原始路由顺序。固定相同的权重、路由和尺度，所有块指针候选对 PyTorch 同精度抽样的相对 L2 都为 0。Gate/Up 表中从展开后的输入就绪开始，Down 计入写回路由顺序。

| Prefill 路径 | Gate/Up（ms） | Down（ms） | 每个程序的共享内存 |
| --- | ---: | ---: | ---: |
| 原生 ixFormer W8A8 | 1.08 | 1.33 | |
| 块指针 128×128×128，一级流水 | 8.63 | 4.91 | 32 KiB |
| 块指针 64×128×128，一级流水 | 12.03 | 6.75 | 24 KiB |
| 块指针 128×128×128，两级流水 | 13.44 | 8.00 | 48 KiB |

三组候选均生成 INT8 矩阵指令，编译报告无寄存器 spill。一级流水的 128×128×128 在两种投影上各用 167 个寄存器。额外一级流水增加共享内存需求，实测两种投影都变慢。Decode 合并计时从输入 INT8 码和尺度就绪开始，包含两次投影、SwiGLU 和排列，结果写回原始路由顺序。两条图交替重放时，通用版为 132.88 µs，直接读取专家权重的候选为 72.68 µs。原始记录在 `reports/t150-blocked-moe-nozail/moe.json`。

候选整模用 `FLAGOS_T150_SPECIALIZED_MOE=1` 在 Prefill 启用一级流水块指针，在 Decode 启用直接路由 GEMV。`moe` 模式用同一批张量验证组合输出，再改变图输入的专家 ID 并重放。两个形状的全量输出对通用实现的相对 L2 为 0，改路由后重放的抽样相对 L2 也为 0。交替重放时，8K Prefill 的 MoE 子图从 19.065 ms 降至 14.698 ms，短 Decode 子图从 132.49 µs 降至 72.70 µs。设备记录位于 `reports/t150-model-moe-kewzsi-moe/moe.json`。

同一 32K 输入和 128 输出、单板双 die TP=2、vLLM `FULL_DECODE_ONLY` 下，叠加 MoE 前后结果如下。每组预热一次，正式样本关闭 profiler。

| 路径 | Prefill 中位数（s） | Decode 中位数（s） | 全请求中位数（s） |
| --- | ---: | ---: | ---: |
| 原生 W8A8 归档对照 | 5.258 | 2.629 | 7.897 |
| 两项 Attention 特化 | 9.275 | 3.517 | 12.800 |
| Attention 加 MoE 特化，MoE K128 | 8.477 | 3.124 | 11.611 |
| Attention 加 MoE 特化，MoE K64 | 7.671 | 3.119 | 10.801 |
| 24K KV 分段与 Gate/Up 宽分块 | 7.544 | 3.116 | 10.670 |
| MoE 整块载入 | 6.436 | 3.120 | 9.566 |
| Attention 按 KV 头排列 Q，融合 MoE 输入展开 | 5.814 | 3.104 | 8.928 |
| Decode 单 token 投影改用 GEMV | 5.813 | 2.653 | 8.472 |
| Prefill 稠密投影整块载入，32K KV 单段 Attention | 5.660 | 2.663 | 8.330 |
| Prefill Q 定标时直接按 KV 头写出 | 5.550 | 2.671 | 8.230 |
| 24K 和 32K 的 V 在准备页时反量化 | 5.414 | 2.667 | 8.091 |
| 长块连续 K128、Q/K RMSNorm 和稠密投影联合优化 | 5.048 | 2.658 | 7.715 |

每个 die 在四个 Prefill 分块命中候选 192 次，在 Decode 图捕获命中 48 次，正式请求各重放 127 次。rank 0 Prefill trace 的分组 GEMM 累计由 3.171 s 降至 2.645 s，向量 gather 由 0.414 s 降至 0.141 s。新全请求时延为原生 W8A8 的 1.47 倍。请求和 trace 位于 `reports/t150-model-moe-kewzsi-bench/`。

`--probe-tiles` 增加两项一级流水对照。128×128×64 检验减小 K tile 后的资源占用和时延。128×128×128 保持分块尺寸，在同一专家内先发射共享权重块的行 tile，检验缓存复用是否改善。各候选先记录全量输出误差和资源，正确性达标后与原 128×128×128 对照交替重放。[Triton 分块顺序说明](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html#l2-cache-optimizations)

首轮试验的对照图引用了生命周期结束的设备分块偏移，重放后对照输出发生变化。将每种偏移保留到所有重放完成，并用独立快照核对控制输出后，所有候选的全量相对 L2 均为 0。K64 的成对中位时延是 Gate/Up 6.20 ms、Down 3.35 ms，当轮 K128 分别是 8.62 ms、4.89 ms。K64 的共享内存和寄存器降到 16 KiB 和 128，发射顺序对照与 K128 的时延基本相同。原始数据位于 `reports/t150-moe-tiling-z9gsfd/moe.json`。

K64 整模复验保持相同形状和派发，两个 die 的 Prefill 及 Decode 捕获都命中全部 MoE。Prefill 专家分组矩阵乘累计下降至 1.841 s，Attention 主核保持约 3.865 s。相对 K128 整请求缩短 0.810 s，仍为原生 W8A8 的 1.37 倍。两种 MoE 形状的完整输出和更换路由后图重放的抽样误差均为 0。原始记录位于 `reports/t150-model-k64-pkzw6o-moe/` 和 `reports/t150-model-k64-pkzw6o-bench/`。

以 K64、一级流水和四个 warp 为对照，在相同 8K 输入和相同路由上做单变量图重放。成对对照的 Gate/Up 和 Down 分别约为 6.18 ms 和 3.35 ms。增加到八个 warp 时为 9.02 和 4.97 ms，一级流水改为两级时为 6.49 和 3.86 ms，将权重的连续轴从 K 改到 N 时为 6.49 和 3.85 ms。同一专家内优先发射复用权重的行 tile 为 6.49 和 3.83 ms。上述候选的全量输出与控制逐元素相等。K32 的 Gate/Up 和 Down 相对 L2 分别为 122.46% 和 116.90%，未通过数值门槛。结果位于 `reports/t150-moe-memory-t5zk3b/moe.json`。

将 Gate/Up 的 N tile 加宽到 256，并将 M tile 降到 64，保持同一 K64 和四个 warp。成对图重放由 6.19 ms 降到 5.84 ms，全量输出相同。Down 使用相同分块时，时延由 3.35 ms 增至 3.45 ms。将 N 加宽并保留 M128、使用八个 warp 的方案为 6.03 和 3.63 ms。整模候选为 Gate/Up 采用 64×256×64，Down 采用 128×128×64。原始结果位于 `reports/t150-moe-wide-0pixsp/moe.json`。

将 Gate/Up 宽分块与 24K KV 的分段配置一起接入整模，两 die 每个都命中 192 次 Prefill MoE、48 次 Decode MoE 捕获，正式三轮各重放 127 次 Decode 图。全请求从 10.801 s 降至 10.670 s，减去约 131 ms。Prefill trace 中专家 GEMM 累计降至 1.750 s，Attention 主核累计降至 3.841 s。Prefill 和 Decode 的 MoE 组合全量对拍均逐元素相同，换路由重放的抽样相对 L2 为 0。记录位于 `reports/t150-model-split-wide-fgkhql-moe/` 和 `reports/t150-model-split-wide-fgkhql-bench/`。

另用 `--probe-tiles epilogue` 保留各 tile 的 INT8 读入和 INT32 矩阵乘，以整块累加结果的 checksum 替代定标和矩阵写回。抽样 checksum 与 PyTorch INT32 参考一致。Gate/Up 的成对时延为 5.85 ms 和 5.74 ms，Down 为 3.34 ms 和 3.39 ms。此对照包含 checksum 归并本身。省去完整尾部后时延变化很小，后续应优先拆输入载入和矩阵乘。原始记录位于 `reports/t150-moe-epilogue-n4fc7m/moe.json`。

用 `--probe-tiles loads` 维持矩阵乘与输出边界，比较逐元素掩码和直接载入整块。尾块将物理起始行限制在分配范围内，写回仍按当前专家的有效行。Gate/Up 由 5.816 降为 2.081 ms，Down 由 3.345 降为 1.340 ms，输出分别逐元素一致。TTGIR 中 INT8 激活的矩阵操作数启用 `useSme`，寄存器数分别从 154、128 减至 110、101。记录位于 `reports/t150-moe-reads-pnx44s/moe.json`。

整块载入接上整模后，两 die 每个覆盖 192 次 Prefill MoE 和 48 次 Decode MoE 图捕获，每条正式请求重放 127 次。两种形状的完整 MoE 输出与通用实现逐元素相等，换路由后的图重放抽查相对 L2 为 0。全请求由 10.670 降至 9.566 s。rank 0 的 Prefill 专家矩阵乘累计由 1.750 降至 0.654 s，Attention 主核累计为 3.840 s。原始记录位于 `reports/t150-model-full-loads-mdoiz8-moe/` 和 `reports/t150-model-full-loads-mdoiz8-bench/`。

保持整块载入，K128 的 Gate/Up 和 Down 为 2.720 与 1.677 ms。K64 的一级流水对照为 2.079 与 1.343 ms，增加到两级后为 2.030 与 1.536 ms。K32 的两种编译均由后端 `PassManager` 拒绝。通过编译和计时的候选与控制输出逐元素一致。整模的 MoE 统一采用 K64 和一级流水，记录位于 `reports/t150-packed-prefill-tiles-yk9fzq-moe/moe.json`。

```bash
USE_FLAGGEMS=0 bash "$src/qwen3_int8/run_t150_portable.sh" "$src" t150-moe-check moe \
  --repeats 13 --probe-tiles
```

### Attention 的 Q 布局与 MoE 输入展开

每个 KV 头对应八个 Q 头。按 KV 头排列 Q，使一个矩阵块的行地址连续，FlagTree 为该操作数生成 `useSme`。32K 因果尾块的寄存器数由 256 降到 240，spill 由 73 降到 0。只移除跨头载入掩码的 32K 候选未通过正确性验证。下表计入 Q 定标、KV 写页及 Q 布局转换，保持 FP16 PV。

| 阶段及总 KV | 原生 FP16（ms） | 原 Q 布局（ms） | 按 KV 头排列（ms） |
| --- | ---: | ---: | ---: |
| Prefill 8K | 4.16 | 6.45 | 5.29 |
| Prefill 16K | 11.36 | 16.58 | 14.12 |
| Prefill 24K | 18.54 | 26.17 | 22.52 |
| Prefill 32K | 25.71 | 36.08 | 31.46 |
| Decode 32,895 token | 0.0912 | 0.1911 | 0.1869 |

上述五个形状均通过同精度 PyTorch 全量对拍，每次图重放与已核对的输出逐元素相等。Decode 保持原 Q 存储，直接载入连续的 16 个头，按所在 KV 组回写有效头。原始记录位于 `reports/t150-packed-context-htxfwf-k*/attention.json` 和 `reports/t150-query-loads-piclcl-*/attention.json`。

进一步将 Prefill 的 Q 定标和排列合成一次写出，按 KV 头直接写连续 INT8 码和 FP32 尺度。独立图重放中，每程序 32 行时，连续输入从 695.98 降至 138.39 µs，带 head stride 的输入从 695.32 降至 148.15 µs。两种输入均含全零行，所有码值和尺度与原实现逐元素相等。此前 trace 中 `_quantize_token_heads` 的 0.116 s 是 Q 定标和 KV 写页共用核的累计值。独立 Q 准备计时见 `reports/t150-grouped-query-quant-mcqopw/query_quant.json`。

直接写出接入 Attention 后，从浮点 QKV 开始的图重放在 8K、16K、24K、32K 总 KV 分别为 4.65、13.51、21.85、28.92 ms，同轮厂商 FP16 分别为 4.16、11.36、18.54、25.71 ms。全量相对 L2 最大为 0.005705%，两路图输出均与各自通过对拍的结果逐元素相同。整模三次请求耗时为 8.231131、8.212371、8.230251 s。每个 die 在四个 Prefill 分块中各命中 48 次 Attention，每请求重放 127 次 Decode 图。Prefill 从 5.660 降至 5.550 s。相比原生归档对照，全请求仍多约 333 ms，其中 Prefill 多约 292 ms。候选 24K、32K 两档的 rank 0 Attention 主核累计分别为 0.998、1.354 s，比原生合计多约 301 ms。记录见 `reports/t150-model-grouped-query-efz5dr-k*/attention.json` 及 `reports/t150-model-grouped-query-efz5dr-bench/`。

MoE 将路由后的 INT8 激活和逐 token scale 在一个核中展开。每程序 16 行的图重放从 733.63 降至 469.71 µs，码值和尺度逐元素一致。整模新组的三次全请求为 8.927786、8.915932、8.927854 s，两 die 每条请求各重放 127 次 Decode 图。rank 0 Prefill 的 Attention 主核累计由 3.840 降至 3.217 s，专家矩阵乘为 0.654 s。组合 MoE 的全量相对 L2 和换路由后的抽样相对 L2 均为 0。原始记录在 `reports/t150-moe-routing-huallj/`、`reports/t150-model-packed-route-sskxc6-moe/` 和 `reports/t150-model-packed-route-sskxc6-bench/`。

### Decode 的单 token 投影

O 投影和 QKV 投影的单 token 形状分别为 `(M,N,K)=(1,2048,2048)` 和 `(1,2560,2048)`。原通用路径使用同一 GEMM 的 32 行 tile。候选复用 INT32 向量归约，每程序处理四个输出通道。测试从 INT8 激活、权重及尺度就绪计起，输出 BF16，图重放轮流使用八份独立权重。O 投影由 45.80 降至 13.95 µs，QKV 由 59.05 降至 16.36 µs，厂商原生 W8A8 分别为 10.77 和 12.37 µs。所有候选全量输出相对同精度 PyTorch 的 L2 均为 0。原始记录位于 `reports/t150-dense-decode-3s2ssp/dense.json`。

接入 `scaled_int8_gemm` 后以实际调用入口复测，两个形状的八份权重全量对拍均为 0，时延中位数为 13.90 和 16.29 µs。整模三轮全请求为 8.476622、8.461195、8.472307 s。两个 die 每层分别命中 Prefill 与 Decode 特化 Attention，三条请求均在每个 die 重放 127 次 Decode 图。Prefill 中位数为 5.813 s，Decode 从 3.104 降到 2.653 s，距归档原生 W8A8 的 2.629 s 约差 24 ms。全请求距原生的 7.897 s 约差 575 ms，其中约 555 ms 来自 Prefill。原始记录在 `reports/t150-model-dense-gemv-2fs4r0-dense/` 和 `reports/t150-model-dense-gemv-2fs4r0-bench/`。

### Prefill 的稠密投影载入

8K 的 O 和 QKV 投影从 INT8 激活、权重及尺度就绪计时，写 BF16 输出。两个实际形状都可以用完整的矩阵块覆盖，在此条件下移除操作数载入掩码，并用较短的 K64 分块。相同 K128 下，移除掩码后寄存器由 131 降到 107，两个形状分别少用约 67 和 84 µs。改用 K64 后两项均继续缩短。全量输出和原实现逐元素一致，40 行独立 PyTorch 对拍相对 L2 为 0。原始记录位于 `reports/t150-dense-prefill-loads-c7tuaj/dense_prefill.json`。

| 路径 | O 投影（µs） | QKV 投影（µs） |
| --- | ---: | ---: |
| 厂商原生 W8A8 | 276.94 | 334.07 |
| K128，有载入掩码 | 608.89 | 764.12 |
| K128，整块载入 | 542.06 | 679.76 |
| K64，整块载入 | 469.13 | 588.58 |

实际入口复测的 O 和 QKV 投影中位数为 467.70 和 588.88 µs，同精度抽样相对 L2 为 0。与最后一个 Attention 分块的 Q512、32K KV 单段一起接入后，Prefill 从 5.813 降到 5.660 s。三轮全请求为 8.335908、8.320100、8.329654 s，两 die 每条各重放 127 次 Decode 图，四个 Prefill 上下文在每 die 各 48 次实际派发。rank 0 的 Prefill 稠密投影设备时间从 0.259 降到 0.202 s，Attention 主核从 3.217 降到 3.164 s，归并从 0.076 降到 0.046 s。原始记录位于 `reports/t150-model-prefill-loads-uxnbgl-dense/` 和 `reports/t150-model-prefill-loads-uxnbgl-bench/`。

按 8K、16K、24K、32K 总 KV 分组，rank 0 的 Attention 主核累计分别为 0.206、0.600、0.999、1.359 s。归档厂商模型的对应值为 0.188、0.524、0.858、1.193 s。24K 和 32K 两块合计贡献约 307 ms 的主核差距。厂商 trace 位于 `reports/gap-w8a8-v2/native/request-trace.json`。

### Attention 的 PV 精度和 Decode 分组对照

Prefill 固定 8K 新 query、乱序页表和 INT8 QK。计时包括 Q 定标、KV 写页、V 布局准备及 Attention 图重放。INT8 PV 在每页用 255 级概率编码，Cache 中的 V 保持 INT8，并用页内 V 码求和消去概率零点。两种 PV 分别对拍各自的 PyTorch 参考，图重放与已对拍的输出逐元素一致。

| 总 KV | 原生 FP16（ms） | FP16 PV（ms） | INT8 PV（ms） | INT8 PV 全量相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| 8K | 4.17 | 6.43 | 13.83 | 0.00316% |
| 32K | 25.71 | 36.20 | 89.53 | 0.00776% |

当前整模使用 FP16 PV。四组原始记录位于 `reports/t150-prefill-pv-ngkg93-k32768-fp16/`、`reports/t150-prefill-pv-ngkg93-k32768-int8/` 及同名前缀的两组 `k8192` 目录。

Decode 固定 32,895 个有效 KV，单页、双页和四页的局部结果分别约为 2、1 和 0.5 MiB。计入定标和写页的图重放中位数为 189.68、187.33 和 196.10 µs，对应全量相对 L2 为 0.03012%、0.02378% 和 0.02890%。原生 Flash 路径约为 90–91 µs。缩小归并数据量只在双页配置中带来约 2.4 µs 的单步收益。原始记录在 `reports/t150-decode-split-mqqosu-p1/`、`reports/t150-decode-split-mqqosu-p2/` 和 `reports/t150-decode-split-mqqosu-p4/`。

保持单页配置及连续 Q 载入，另用 255 级概率量化和页内 V 码求和补偿验证 Decode 的 INT8 PV。输入就绪边界，FP16 和 INT8 PV 分别为 181.20 和 301.03 µs。计入定标和写页分别为 186.73 和 306.60 µs，同场原生 Flash 约为 91 µs。两种实现分别通过各自的同精度 PyTorch 全量对照，最大相对 L2 为 0.12373%。INT8 PV 的 TTGIR 显示 Q 操作数使用 `useSme`，新增的 PV 操作数未启用该模式。整模继续采用 FP16 PV。诊断源码和原始报告分别位于 `reports/t150-decode-pv-Ij4kV1/source/` 和 `reports/t150-decode-pv-ij4kv1-*/attention.json`。

### Prefill 的 V 反量化

两个长块在准备 PV 时读取 INT8 V 页，把逐 token 尺度乘入 V，并写出 FP16 矩阵操作数。持久 KV 页仍存 INT8 码和 FP32 尺度。从浮点 QKV 开始计时，24K 总 KV 的 Attention 由 21.781 降至 20.976 ms，32K 由 28.814 降至 27.147 ms。同轮厂商为 18.536 和 25.714 ms。各自同精度全量 PyTorch 相对 L2 最大为 0.005669%。原始报告位于 `reports/t150-vprep-prefill-3cyeii-*/attention.json`。

首轮在真实输入上将两种舍入顺序的输出差异纳入 1% 门槛，在暖身阶段中止。复验用同一份真实 INT8 Q/K/V、尺度和页表，分别按各自的 FP16 操作数舍入方式计算独立 PyTorch 参考。两 die、两个上下文各取第 0、23、47 层，每处抽固定查询和两路差异最大的查询。新旧实现对各自参考的最大相对 L2 分别为 0.00406% 和 0.01760%。诊断中保持同一组量化码，仅将 PV 改为 FP32。两种实现相对此参考的最大误差分别为 0.08825% 和 3.80877%。对抽样查询按整行最大分数归一化时，原路径先给 P 乘 V 尺度再转 FP16，有 34.45%–73.18% 的位置从正值舍入为零。P 直接转 FP16 时该比例为 0.22%–10.50%。

真实核对在预热请求完成，三次正式整请求为 8.092288、8.081120、8.090563 s，较前版中位数缩短约 140 ms。请求和 Prefill trace 位于 `reports/t150-real-pv-reference-juree7-bench/`，抽样对拍位于 `reports/t150-real-pv-reference-jUrEE7/real-v.log`。

### Prefill 的 KV 分段长度

固定 8K 新 query、FP16 PV 及同一组 Q/K/V。增大单次遍历的 KV 范围可减少输出 partial 的份数。下表为含定标和写页的图重放中位数，六组全量相对 L2 最大为 0.00571%。

| 总 KV | 8K KV 分段（ms） | 16K KV 分段（ms） | 32K KV 分段（ms） | 原生 FP16（ms） |
| --- | ---: | ---: | ---: | ---: |
| 24K | 26.97 | 26.19 | 26.47 | 18.54 |
| 32K | 36.18 | 36.39 | 36.43 | 25.71 |

按 KV 头排列 Q 后，在同一 8K 新 query、32K 总 KV 形状重测分段。六组图重放均通过全量同精度参考，最大相对 L2 为 0.005705%。单段使主核一次写归一化结果。时延包含 Q 定标和 KV 写页，原生 FP16 为 25.71 ms。原始记录位于 `reports/t150-packed-prefill-tiles-yk9fzq-*/attention.json`。

| Q tile | 8K KV 分段（ms） | 16K KV 分段（ms） | 32K 单段（ms） |
| --- | ---: | ---: | ---: |
| 256 | 31.47 | 30.69 | 30.33 |
| 512 | 31.55 | 30.25 | 29.70 |

早期整模在 24K 总 KV 时采用 16K KV 分段，在其余长度采用 8K 段。每个 vLLM Prefill 步调度 8K 个新 token。原始记录位于 `reports/t150-prefill-kvsplit-wbbpi6-k*`。

早期 Q 布局在 32K 总 KV 下将一个程序处理的 query 行从 256 增至 512、warp 数从 8 增至 16，图重放时延从 36.13 ms 降至 35.91 ms。两者全量相对 L2 同为 0.00557%。当时的整模采用 256 行配置。原始记录位于 `reports/t150-prefill-wideq-ill1wu-q256/` 和 `reports/t150-prefill-wideq-ill1wu-q512/`。

### 按页表顺序准备 KV 和直接读取 Q/K 投影视图

在一次准备中按页表写出连续 K、FP16 V 和 K 的逐行尺度，Attention 主核读取连续的 128-key 块。16K、24K、32K 总 KV 均采用一次遍历和归一化，Q tile 分别为 256、512、512。将两个页合成 K256 后，24K 和 32K 即使使用较快的 Q256 候选仍需 23.92 和 32.96 ms。按位置均匀加权的独立用例在图捕获后修改页表，覆盖有效页、缺页、全缺页和恢复，六种配置的全量相对 L2 为 0。记录位于 `reports/t150-real-pv-reference-juree7-k*/attention.json` 和 `reports/t150-next-prefill-mtgywz-edge-attn/edge_attn.json`。

| 总 KV | 之前的图重放（ms） | 连续 K128，单次遍历（ms） | 同轮厂商 FP16（ms） |
| --- | ---: | ---: | ---: |
| 16K | 13.511 | 11.624 | 11.357 |
| 24K | 20.976 | 18.740 | 18.536 |
| 32K | 27.147 | 25.902 | 25.715 |

计时从浮点 QKV 开始，包含写页和 KV 布局准备。全量同精度相对 L2 最大为 0.005669%。16K 和 24K 的单次遍历记录位于 `reports/t150-next-prefill-mtgywz-k*/attention.json`。32K 采用 `reports/t150-real-pv-reference-juree7-k32768-staged-128/attention.json` 的 Q512 形状。

宽度为 128 的 Q/K RMSNorm 直接读取带 stride 的投影视图，每个程序处理八行，计算保留两次 BF16 舍入。8K 的 16 个 Q 头由 561.34 降至 120.62 µs，两个 K 头由 73.00 降至 15.90 µs，均计入布局处理。对独立 PyTorch 全量相对 L2 最大为 0.00153%。稠密投影将 N tile 从 128 增至 256、使用八个 warp 并按八个 M tile 成组发射，O 投影和 QKV 分别由 465.75、590.59 降至 438.21、544.88 µs，完整输出逐元素一致。两项记录位于 `reports/t150-next-prefill-mtgywz-head-norm/` 和 `reports/t150-next-prefill-mtgywz-dense/`。

联合版以两轮预热、六轮正式计时完成图模式复验。整请求样本为 7.714621、7.718803、7.714920、7.717510、7.709446、7.713888 s。两个 die 均在四个 Prefill 分块各派发 48 次 Attention，每条请求的每个 die 重放 127 次 Decode 图。预热中，16K、24K、32K 的连续页实现分别取第 0、47 层，与同一 FP16 PV 合同的直接读页实现核对，两个 die 的 12 个实测输出逐元素一致。rank 0 的 Prefill trace 捕获 384 次投影视图 RMSNorm，连同其他 RMSNorm 的累计时间由 0.205 降至 0.135 s。Attention 主核从 3.055 降至 2.855 s，原有的 0.046 s 归并由单段归一化消除。候选记录位于 `reports/t150-parity-ab-zf6hth-custom/`。

### 同卡 W8A8 原生对照

固定 Qwen3-30B-A3B-Instruct-2507 W8A8 检查点、32,768 输入和 128 个输出 token、并发 1。同一单板双 die，TP=2，vLLM `FULL_DECODE_ONLY`。两组各预热两轮，计时六轮，Prefill trace 另起请求采集。

| 路径 | Prefill s | Decode s | 全请求 s | 全请求范围 s |
| --- | ---: | ---: | ---: | ---: |
| 原生 ixFormer W8A8 | 5.260252 | 2.630586 | 7.900932 | 7.899237–7.904855 |
| 当前组合版 W8A8 | 5.047726 | 2.657662 | 7.714770 | 7.709446–7.718803 |

组合版全请求提速 1.024×。Prefill 省 212.5 ms，Decode 多 27.1 ms。两组固定输入和输出轨迹一致。原生采用 ixFormer 分页 Attention、W8A8 投影和 MoE。组合版使用 INT8 KV、自研 Attention 与 GEMM。原始样本分别在 `reports/t150-parity-ab-zf6hth-native/requests.json` 与 `reports/t150-parity-ab-zf6hth-custom/requests.json`。

独立图重放将 K/V 逐行定标和写页合到一次发射。16K、24K、32K 总 KV 的完整 Attention 分别从 11.621、18.733、25.895 ms 降到 11.551、18.663、25.826 ms。各自同场的厂商 FP16 对照是 11.359、18.536、25.714 ms。移动 slot、改变输入并复用同一图时，合并写页的码值和尺度与各自分开的写页逐元素一致。8K 总 KV 的连续页 Q512 候选在合并前为 4.237 ms，厂商为 4.162 ms。独立结果位于 `reports/t150-grouped-kv-write-4ifcxv-*/` 和 `reports/t150-parity-ab-zf6hth-k8192-staged-q512/`。

合并写页单独计时从 127.46 降至 53.08 µs。接入整模时，四段均用一次 K/V 定标和写页，首段也使用连续页和 FP16 PV。两个 die 在每段的首层各核对 8,192 个真实 slot，码值和尺度均逐元素相同。每段首末层的 Attention 完整输出与同精度的直接读页实现相同。8K 总 KV 的完整 Attention 测得 4.168 ms，厂商为 4.165 ms，相对 L2 为 0.002569%。

接入后的六轮全请求样本为 7.666678、7.669945、7.666478、7.669169、7.665767、7.668827 s。Prefill、Decode、全请求的中位数为 5.000151、2.658684、7.667753 s，对同卡原生 W8A8 全请求为 1.030×。两 die 每请求各重放 127 次 Decode 图。rank 0 在 Prefill 记录到 192 次合并写页、192 次 KV 布局准备及 192 次 Attention。原始记录位于 `reports/t150-grouped-cache-e2e-xzz0zo-custom/` 与 `reports/t150-grouped-cache-e2e-xzz0zo-attention-8192/`，真实张量对拍位于 `reports/t150-grouped-cache-e2e-xzZ0ZO/real-layout.log`。

### 因果查询块的派发顺序

在同一请求中，位置靠后的 query 块需要遍历更多历史 KV。对连续 K128、单次归一化的路径，将这类块放到网格前部。四个形状中，新旧图的输出逐元素一致。下表包含从投影 QKV 到 Attention 输出的定标、写页和布局准备。时延取同卡图重放的配对中位数，单位为毫秒。

| 总 KV | 原派发顺序 | 长历史先派发 | 厂商 FP16 | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| 8K | 4.169 | 4.024 | 4.163 | 1.035× |
| 16K | 11.552 | 11.224 | 11.358 | 1.012× |
| 24K | 18.664 | 18.395 | 18.537 | 1.008× |
| 32K | 25.825 | 25.609 | 25.714 | 1.004× |

原始记录位于 `reports/t150-causal-order-vwglu0-*/attention.json`。新旧对照和厂商对照分别交替计时，所以表中各列取各自配对的中位数。

接回当前代码后，从投影 QKV 到完整 Attention 输出的 32K 图重放为 25.607 ms，同轮厂商为 25.714 ms。输出对同精度 PyTorch 全量相对 L2 为 0.005668%，图重放与通过对拍的输出逐元素一致。记录位于 `reports/t150-prefill-order-pipeline-zc5eis-attention/attention.json`。

### 稠密投影的两级预取

固定 W8A8 码、尺度和 128×256×64 分块，用块指针加载对齐的 A/B。在一步计算时预取下一步的两个输入块。两级流水的共享内存分配从 24,576 增到 49,152 字节，编译结果均为 99 个寄存器且无 spill。O 投影、QKV 分别由同测 434.63、540.19 µs 降至 366.05、475.83 µs，厂商同精度为 276.86、337.50 µs。两种投影的完整输出对独立 PyTorch 同精度参考的相对 L2 均为 0。将 K 分开并在全局内存汇合部分 INT32 输出的两个候选分别增加了时延。原始记录位于 `reports/t150-dense-block-load-klw9j0-affine/dense_block_load.json`。

接到实际 `scaled_int8_gemm` 调用入口后，O 投影为 362.92 µs 对同测原生 276.29 µs，QKV 为 473.50 µs 对 333.68 µs。两方均对同精度 PyTorch 全量对拍，相对 L2 为 0。初次启动诊断时命中了归档脚本的旧入口，使用单独的启动入口复验后取得上述两级流水数据。试验和实际入口记录分别保存。

分页 Attention 调序、合并写页和稠密投影两级流水一起接入图模式，Prefill、Decode、全请求中位数分别为 4.925557、2.658796、7.593358 s。六轮全请求为 7.592944、7.597595、7.587211、7.596114、7.591648、7.593771 s。每轮两 die 各重放 127 次 Decode 图，输入和输出轨迹与原生对照一致。相对同机原生 W8A8，Prefill 提速 1.068×，全请求提速 1.041×，Decode 多 28.2 ms。rank 0 的 384 次稠密投影累计由 187.76 ms 降至 162.41 ms。完整请求和实际投影单测位于 `reports/t150-prefill-order-pipeline-zc5eis-custom/` 和 `reports/t150-prefill-order-pipeline-zc5eis-dense/dense_runtime.json`。

### MoE Gate/Up 的专家索引

Gate/Up 从排序后的 INT8 激活、权重和尺度就绪开始计时。每次图重放按专家边界生成一次分块到专家编号的映射，矩阵乘程序直接读它负责的专家编号。含设备端索引准备的中位数从 2.088 降到 1.958 ms，同场 ixFormer 为 1.124 ms。输入路由变动后复用同一图，包含 91 个空专家的新分布与原实现逐元素一致，PyTorch 抽样对拍的相对 L2 为 0。仅调整权重访问顺序为 2.089 ms，配合两级预取为 2.023 ms。原始记录位于 `reports/t150-gate-weight-reuse-jhw3nb/gate_reuse.json`。

接回整模后，Prefill、Decode、全请求为 4.900772、2.653316、7.563794 s。六轮全请求为 7.560991、7.568215、7.563417、7.564172、7.561287、7.565382 s，每轮两 die 各重放 127 次 Decode 图。相对同机原生 W8A8，全请求提速 1.045×，Prefill 提速 1.073×，Decode 多 22.7 ms。Prefill trace 中 192 次映射合计 1.01 ms，384 次专家矩阵乘合计从 654.00 降至 629.18 ms。复测固定轨迹与原生相同。单步和 8,192 token 批次的 MoE 组合均通过同精度对拍。整模和 MoE 独立复测记录位于 `reports/t150-gate-index-e2e-gqmhvi-custom/` 和 `reports/t150-gate-index-e2e-gqmhvi-moe/moe.json`。

### 扩大 GEMM 内的 M 分块

原生 Prefill trace 中出现 256×256×64 的稠密投影模板。专家核的模板参数也显示较大的 M 分块。对两个稠密投影和 Gate/Up 分别使用 256×256×64、16 个 warp 和两级流水。共享内存为 65,536 字节，两个内核编译均为 99 个寄存器且无 spill。保持相同权重、尺度和索引，图重放中位数如下。

| 路径 | 前版 µs | 候选 µs | 同轮厂商 W8A8 µs |
| --- | ---: | ---: | ---: |
| O 投影 | 362.35 | 307.43 | 276.37 |
| QKV 投影 | 474.70 | 387.90 | 332.29 |
| Gate/Up，已按专家排好序的激活 | 1,951.20 | 1,367.80 | 1,124.59 |

稠密投影的整张输出对独立 PyTorch 的相对 L2 为 0。Gate/Up 的抽样相对 L2 同为 0，整张输出与已核对的前版逐元素一致，更换路由后重放同一图也一致。稠密投影的三级流水增长到 73,728 字节共享内存，两种形状均变慢。数据位于 `reports/t150-gemm-reuse-tile-9kc6el-dense/dense_reuse_tile.json` 和 `reports/t150-gemm-reuse-tile-9kc6el-gate/gate_reuse_tile.json`。

扩大 GEMM 分块后的图模式整模复验中，Prefill 为 4.768216 s，Decode 为 2.661784 s，全请求为 7.438928 s。六轮全请求样本为 7.438415、7.441082、7.437584、7.441852、7.437221、7.439441 s。两 die 每请求各重放 127 次 Decode 图，固定输入和输出轨迹与原生组相同。相对同机原生 W8A8，全请求提速 1.062×，Prefill 提速 1.103×，Decode 多 31.2 ms。

384 次稠密投影由 162.50 降到 134.33 ms，384 次专家投影由 629.18 降到 517.76 ms。实际稠密入口的独立图重放中，O 投影为 307.00 µs 对厂商 279.15 µs，QKV 为 387.55 µs 对 337.38 µs。两组完整输出的 PyTorch 同精度相对 L2 为 0。MoE 图重放保留了换路由后的正确性对拍。Gate/Up 若计入激活展开，实际入口为 1.812 ms。上表的两侧都从排序后的激活就绪开始。最新请求、trace 和两类独立单测位于 `reports/t150-gemm-wide-e2e-02sxoc-{custom,dense,moe}/`。

### 全层模型路由上的 Gate/Up

从固定 32K 请求的实际模型执行采集两个 die 的每层 Prefill 专家计数。两 die 的计数相同，共 192 种分布。每种分布有 65,536 个有效路由行，当前 256 行分块执行 78,336–86,784 行，中位数 83,200。复测把这些计数用于同形状合成 INT8 激活和权重。每种分布在同卡图上交替比较厂商和项目实现，含项目侧设备端索引准备，起点为专家顺序的激活就绪。

| 路径 | 192 种分布的中位时延（ms） | 追平同分布厂商时延的数目 |
| --- | ---: | ---: |
| 厂商 W8A8 | 1.437 | |
| 当前 M256 | 1.357 | 178 |
| M256 主块与 M128 短尾 | 1.329 | 169 |

混合分块在 163 种分布更快，平均省 19.73 µs，但若干前部 Transformer 层退化。保留当前 M256 作为整模路径。192 种分布中，混合分块的完整输出和当前实现逐元素一致，另覆盖全空专家、唯一活跃专家及尾块位置变化的图重放。数据位于 `reports/t150-real-expert-counts-vpwxdd-bench/rank*-route-counts.json` 和 `reports/t150-route-audit-swiglu-svim60-audit/full_route_audit.json`。均匀合成路由沿用上一节各自的独立结果。

### 同一次发射处理 Gate/Up 的专家短尾

把短尾交给独立 kernel 后，原先落后的 14 组实际路由中有 10 组变慢。改用同一发射，每个程序根据专家有效行数选择 M128 或 M256，沿用设备端专家索引，并使用 8 个 warp。Gate/Up 的整列块可直接写出，每个程序仍按专家有效行写回。探针中进一步拆出无行掩码的写出分支会触发 33 个寄存器 spill。采用整列块写出后为 167 个寄存器、64 KiB 共享内存、无 spill。

实际入口从已按专家排序的 INT8 激活、权重和尺度就绪开始，计入设备端索引。192 组实际计数分布全部追平同场 ixFormer。相对旧入口的配对时延中位数缩短 42.43 µs。最接近基线的是第 3 个 Prefill 分块、层下标 1，项目为 1.312 ms、厂商为 1.338 ms。128 个专家等量的合成分布为 1.158 对 0.986 ms，含 64 个空专家的偏斜分布为 1.161 对 1.168 ms。每组均用采集到的计数或指定计数配合合成激活和权重。

全部 194 组完整 BF16 输出与已验证旧入口逐元素一致，双方的 PyTorch 抽样相对 L2 为 0。另对最接近基线的实际路由和均匀分布做了全量 PyTorch 对拍，项目和厂商的相对 L2 均为 0。候选、写出诊断和实际入口数据见 `reports/t150-gate-tail-audit-t3wfae-{audit,store}/`、`reports/t150-gate-inline-prod-qfyeep-audit/all_gate_tail_prod.json`。

接回 48 层后，同口径图模式预热两轮、正式计时四轮。Prefill、Decode 和全请求中位数为 4.737836、2.031167 和 6.777070 s，全请求样本为 6.775495–6.779227 s。每轮两个 die 均重放 127 次 Decode 图，固定输出哈希与厂商基线一致。rank 0 Prefill trace 中 192 次 Gate/Up 核函数累计从 259.88 降至 253.60 ms，同次 trace 的 Down 累计为 258.17 ms。源码、请求记录和 trace 位于 `reports/t150-gate-inline-prod-qfyeEp/source/` 和 `reports/t150-gate-inline-prod-qfyeep-bench/`。

### 均匀路由的 Gate/Up 分段对照

固定 128 个专家各 512 行，激活形状为 65,536×2,048，专家权重为 768×2,048。设备事件从已排序的 INT8 激活、权重和尺度就绪计到 BF16 输出完成。项目包含设备端专家索引准备，厂商从 CPU 计数就绪开始。多轮图重放中，项目约 1.15 ms，厂商约 0.985 ms，完整输出的 PyTorch 同精度相对 L2 均为 0。

两侧主块均为 256×256×64。单独采样的 trace 中，厂商使用 16 个 warp、128 KiB 共享内存，项目使用 8 个 warp、64 KiB 共享内存。提前准备索引并减少空发射位置共省约 9 µs。将专家编号、起始行和有效行数合并到一次读取后，完整输出在均匀、偏斜和两组实际路由上逐元素一致，均匀路由增至 1.230 ms。将项目调整为 16 个 warp 和 128 KiB 共享内存的预取配置时增至 1.476 ms。改变权重的连续轴也未获得净收益。

保留 INT8 读入和矩阵乘，以每块 INT32 校验和缩小输出时约为 0.952 ms。保留完整 BF16 写回、移除尺度乘法时约为 1.099 ms。两种探针改变了输出合同及编译调度，只用于观察后处理和写回的影响。重排地址使编译器生成 `STP` 指令后，均匀路由时延为 1.168 ms。进一步改用常量偏移，寄存器从 197 降到 182，时延为 1.307 ms。四组完整输出均逐元素一致。整模继续使用已验证的 Gate/Up 入口。

原始记录位于 `reports/t150-gate-balanced-odshxv-bench/gate_balanced.json`、`reports/t150-gate-stages-kjads2-bench/gate_stages.json`、`reports/t150-gate-traffic-lzogbx-bench/gate_traffic.json`、`reports/t150-gate-packed-map-ew0b7d-bench/packed_gate.json` 和 `reports/t150-gate-stp-const-gc7pfl-bench/gate_stp_const.json`。

### Gate/Up 的 K 尾段与权重尺度读取

固定模型的 65,536 个路由行和 128 个专家。在均匀、含空专家的偏斜分布以及三组真实计数上交替图重放，计入设备端索引准备。把一段 K 乘加移出 256 行分支的预取循环后，寄存器从 167 增到 182，均匀路由从约 1.150 增至 1.286 ms。长短分支都移出一段时为 1.293 ms。所有候选的完整 BF16 输出逐元素一致。原始记录位于 `reports/t150-gate-peel-is0ofa-bench/gate_peel.json`。

用独立发射处理完整和尾部行块，完整块直接写回结果，尾块保留有效行掩码。均匀路由的 8 warp 版本为 1.563 ms，完整块出现 26 个寄存器 spill。16 warp 版本消除了 spill，均匀时延为 1.460 ms。同场原入口约 1.149 ms，厂商约 0.985 ms。五种分布的完整输出逐元素一致。原始记录位于 `reports/t150-gate-full-tiles-s5ulrm-bench/gate_full_tiles.json`。

保持原有整块与短尾的派发，把权重尺度的读取移到 K 循环之前。第一次对照的均匀路由为 1.140 ms，再测为 1.134 ms，配对省约 13 µs。同次实验中的三组实际计数配对省 14–27 µs，输出逐元素一致。寄存器增至 171，仍无 spill。行尺度单独提前读取时寄存器增至 199，重放收益较小。

正式入口用同一张图轮换 194 组专家计数，完整 BF16 输出与旧入口逐元素一致。所有用例的 PyTorch 同精度抽样相对 L2 为 0。均匀分布及最接近厂商时延的实际分布的全量相对 L2 也为 0。192 组实际计数全部达到同场厂商时延，新入口相对旧入口的配对中位数缩短 20.81 µs。均匀路由的配对时延为 1.134 ms 和 0.985 ms，偏斜且含空专家的配对时延为 1.136 ms 和 1.168 ms。数据位于 `reports/t150-gate-early-scale-prod-xxedkf-audit/gate_early_scale_audit.json`。

两个版本各运行两轮预热和四轮正式 32K 请求。单板双 die、TP=2、并发 1、258 页和 `FULL_DECODE_ONLY` 一致。每个 die 核对到 192 次 Prefill Gate/Up 派发和 48 次 Decode 捕获，正式请求实际重放 127 次 Decode 图。固定输出轨迹哈希与厂商基线一致。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 原权重尺度读取位置 | 4.720128 | 1.845244 | 6.574428 |
| K 循环前读取权重尺度 | 4.716526 | 1.846462 | 6.571270 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

Prefill 中位数缩短 3.60 ms，正式全请求中位数缩短 3.16 ms。额外采集的 Prefill trace 中，rank 0 的 192 次 Gate/Up 累计从 252.64 降至 249.27 ms，Down 为 258.15 和 258.06 ms。当前 `t150_moe.py` 与候选源码 `reports/t150-gate-early-scale-prod-xXEdKf/source/qwen3_int8/t150_moe.py` 的 SHA-256 一致。两组请求和 trace 位于 `reports/t150-gate-early-scale-prod-xxedkf-{stock,candidate}/`。

### SwiGLU 量化与 Decode 的页内读取

SwiGLU 固定 BF16 输入和 INT8 码、FP32 逐行尺度输出，比较 ixFormer 整模使用的 `activation_dynamic_scaled_int8`。65,536×768 真实批次形状的独立图重放为 323.27 µs。一个 warp 处理一行并分别载入 128 列的三个片段后为 227.68 µs，同测厂商为 216.47 µs。码值和尺度与前版逐元素一致，对 PyTorch 同精度输出的全量相对 L2 为 0.01744%。细分样本位于 `reports/t150-pointwise-locality-6mtl3q-segments/swiglu_segments.json`。

启用新的 SwiGLU 入口后，整模 Prefill、Decode 和全请求中位数分别为 4.749405、2.660888、7.420803 s。六轮均为单板双 die 图模式和同一固定轨迹。rank 0 的 192 次 SwiGLU 加定标从累计 61.39 降到 43.41 ms。记录位于 `reports/t150-persistent-v-layout-vfct5y-swiglu/`。

Decode 固定乱序 258 页和 32,895 个有效 KV。Q 和 KV 就绪时，旧版主核单独重放 171.43 µs，完整 Attention 183.45 µs，厂商 FP16 78.60 µs。保持 K/V 为 INT8，把每个 V 头的 token 放到连续位置并每组读取两页后，主核为 136.65 µs，完整 Attention 为 143.70 µs。与该精度和分段的 PyTorch 参考比较，全量相对 L2 为 0.004745%。图重放改变长度和页表后，与原来一页分段的最大相对 L2 为 0.02481%。独立图重放的主核与归并时延分别采样。记录位于 `reports/t150-decode-layout-66zqqm-bench/decode_layout.json`。

将 V 的转置布局用于真实写页，保留现有 K 与尺度布局，从投影 QKV 开始计时。旧版为 186.47 µs，新版为 158.74 µs，同场厂商为 94.43 µs。全量同精度相对 L2 为 0.007525%，两边图重放均与各自已对拍输出逐元素一致。独立基准的第一次布局调用存在局部导入遮蔽，修正写页入口后复跑通过。结果位于 `reports/t150-persistent-v-layout-vfct5y-decode-{stock,layout-v2}/decode.json`。

V 在每个物理页内由按 token 成行改为按通道连续放置 token。写页直接产生这种布局，Prefill 的页准备和 Decode 的 PV 读取同一份 INT8 V 和 FP32 尺度。双 die 的四段 Prefill 均核对首末层，结果与按旧页内顺序读取逐元素一致。两项 Attention 特化同时开启时采用该布局，可用 `FLAGOS_T150_TRANSPOSED_V=0` 重跑旧布局对照。

同一批六轮请求，单用 SwiGLU 优化的 Prefill、Decode、全请求为 4.749405、2.660888、7.420803 s。加上 V 布局后分别为 4.748617、2.457561、7.215008 s，端到端净省 205.8 ms。实际工作树复跑三轮为 7.223860、7.222646、7.224180 s，中位数 7.223860 s。两个 die 每轮各重放 127 次 Decode 图，输入输出轨迹与原生相同。相对同机原生 W8A8，全请求提速 1.094×，Decode 提速 1.072×。同一代码的独立 Decode 时延为 158.78 µs，厂商是 94.52 µs。

覆盖 1、35、8,192 个写入 token。在原图内改变投影视图、slot 和空写标记后，K/V 的码值和尺度与正常布局逐元素一致，使用同样大小的页内存。六轮对照见 `reports/t150-persistent-v-layout-vfct5y-{swiglu,layout}/requests.json`。实际工作树复跑、独立 Decode 和写页验证见 `reports/t150-transposed-v-verify-n8homc-{bench,isolated,write}/`。

### Decode 页内主核拆分

同一 32,895 有效 KV、258 个乱序页、每两页一组，从 INT8 Q 和 KV 就绪开始运行独立图。完整项目路径约 140.23 µs，包含约 134.62 µs 的页内主核。厂商 FP16 完整路径约 78.05 µs。以下为在同卡上分别重放的主核变体，每项改变后均与未改动主核交替计时。

| 主核变体 | 本轮未改动主核（µs） | 诊断变体（µs） |
| --- | ---: | ---: |
| 保留 QK、Softmax 及写出，移除 V 读取和 PV | 135.55 | 52.36 |
| 保留 V 读取，以列校验和代替 FP16 PV | 135.98 | 98.24 |
| 读取预存的 INT32 QK 结果，再执行 Softmax 与 PV | 139.31 | 144.39 |
| 提前载入 V，保留完整计算 | 135.13 | 132.45 |

预存 QK 和提前载入 V 的完整结果与现版逐元素一致。省略阶段会同时改变寄存器占用和访存安排，各行的差值用于定位开销，不能相加作为独立算子时延。实验将优化重点缩到 V 读取、FP16 转换和 PV 计算。原始样本位于 `reports/t150-decode-stages-qgxda0-bench/decode_stages.json`。

### Decode PV 与 Q 头对照

沿用相同的输入和页内布局，从 Q/K/V 的码值与尺度就绪开始计时，包含归并。从 16 个 Q 头的 tile 改成每个 KV 头只读自己对应的 8 个 Q 头，并使用两个 warp。FP16 PV 的完整时延从 141.36 降至 133.40 µs。正常长度、短尾、页表缺页的输出均与前版逐元素一致。空历史的两版输出逐项为零。

使用 127 个非零级别的 INT8 P 和两个 warp 时，完整时延为 131.03 µs。同精度 PyTorch 相对 L2 为 0.2442%，与现版 FP16 PV 的输出差为 1.515%。使用 255 个非零级别时，页内求 V 列和以及提前生成列和的变体分别为 233.05 和 193.73 µs。各量化变体均验证了短尾、缺页和空历史。空历史用零输出逐项验证，代替首次运行里的零参考相对 L2。`uint8` P 和 `int8` V 的混合点积在该 FlagTree 后端编译失败。

实际工作树使用每组 8 个 Q 头的 FP16 路径。计入新 token 的定标和写页后，独立 Decode 为 152.96 µs，厂商为 94.42 µs。完整同精度相对 L2 为 0.007525%。原始结果位于 `reports/t150-pv-verify-oemhpw-pv/decode_pv.json` 和 `reports/t150-compact-decode-1js1wo-isolated/decode.json`。

32K 整模 A/B 各预热两轮、正式计时四轮。两组都使用相同的 INT8 KV 页、固定输入和输出轨迹，两个 die 每轮各重放 127 次 Decode 图。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 调整 Q 头分组前 | 4.754671 | 2.459558 | 7.221515 |
| 每组 8 个 Q 头，FP16 PV | 4.753874 | 2.425712 | 7.189223 |
| 同机厂商 W8A8 六轮对照 | 5.260252 | 2.630586 | 7.900932 |

新版四轮全请求为 7.188318、7.191315、7.187626、7.190127 s，中位数再省 32.3 ms。两组及厂商的固定轨迹哈希一致。源代码复跑及原始样本位于 `reports/t150-compact-decode-1Js1Wo/source/`、`reports/t150-compact-decode-1js1wo-{stock,compact}/requests.json`。

### Decode 页循环与搬运

保持每组两页、8 个 Q 头和 FP16 PV。从 Q 及分页 KV 就绪开始，单级循环体替代两页展开后，主核由 132.32 降至 116.61 µs，计入归并后由 139.15 降至 122.41 µs。正常长度、短尾以及页表缺页的完整输出与展开路径逐元素一致。空历史输出逐项为零，完整同精度相对 L2 为 0.004745%。

双级版本在编译结果中生成异步拷贝，共享内存从约 33 KiB 增至 82 KiB。计入归并的时延为 358.74 µs。单级循环中把 V 读取提前的候选为 123.00 µs。采用单级循环体，保留原来的页内读入次序。对照见 `reports/t150-decode-pipeline-lozckg-bench/decode_pipeline.json`。

工作树接入后，从投影 QKV 开始，包含定标、写页和归并的独立图时延为 136.29 µs，同测厂商为 94.78 µs。前一次同口径工作树时延为 152.96 µs。项目完整同精度相对 L2 为 0.007525%，两侧图重放与各自通过对拍的结果逐元素一致。独立记录位于 `reports/t150-loop-decode-olayej-isolated/decode.json`。

真实 32K 请求沿用行优先的 O/QKV 投影，在同板两个 die 上预热两轮、正式计时四轮。每轮每个 die 均重放 127 次 Decode 图。输入和输出轨迹哈希与厂商、两页展开版一致。

| Decode 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 两页展开 | 4.745244 | 2.431896 | 7.186149 |
| 单级循环体 | 4.745930 | 2.327273 | 7.081705 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

新版正式全请求为 7.091649、7.080927、7.080060、7.082484 s。相对于行优先投影加两页展开的版本，全请求中位数缩短 104.44 ms，其中 Decode 缩短 104.62 ms。工作树复跑源码位于 `reports/t150-loop-decode-OLAYEJ/source/`，请求记录位于 `reports/t150-loop-decode-olayej-bench/requests.json`。

### Decode PV 操作数布局与转换

每个 KV 组的 8 个 Q 头沿用原来的在线 Softmax。PV 改为计算 `VᵀPᵀ` 后转置输出，将 V 的 INT8 码平移到 0–255，构造 1024–1279 的 FP16 码字并减去 1152。全部 256 个有符号 INT8 码在这条转换中逐值精确。编译结果显示，旧版载入 V 后再为 FP16 V 分配 128×128 共享缓冲。新版在 PV 左操作数布局中完成转换，PV 只为 8×128 的 P 分配共享缓冲。

Q 和分页 KV 就绪时，同场单级循环版与新版的完整时延分别为 123.68 和 72.51 µs，原生 Flash Attention 为 84.23 µs。仅换位或仅改转换的候选均慢于同场对照。新版正常长度、短尾和缺页的输出均与原版逐元素一致，空历史输出逐项为零。探针和编译结果位于 `reports/t150-decode-value-mma-sfnwiz-bench/`。

用实际工作树复测，从投影 QKV 到完整输出，计入定标、写页和归并。32,895 个有效 KV 时，Triton‑TLE 为 88.88 µs，厂商为 94.87 µs。32,832 个有效 KV、257 个物理页时分别为 88.71 和 95.33 µs。两组完整同精度相对 L2 分别为 0.007525% 和 0.005176%，两侧图重放均与各自已通过对拍的结果逐元素一致。样本见 `reports/t150-transposed-pv-gdfrcb-{long,odd}/decode.json`。

32K 整模预热两轮、正式计时四轮。两 die 每轮各重放 127 次 Decode 图，输入和输出轨迹哈希与原生和上版一致。

| Decode 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 上版单级循环 | 4.745930 | 2.327273 | 7.081705 |
| PV 操作数换位，V 精确按位转换 | 4.738395 | 2.049203 | 6.796672 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

新版四轮全请求为 6.798965、6.796730、6.795091、6.796614 s。相对上版，Decode 中位数缩短 278.07 ms，全请求缩短 285.03 ms。工作树复跑源码见 `reports/t150-transposed-pv-gDFRcb/source/`，原始请求见 `reports/t150-transposed-pv-gdfrcb-bench/requests.json`。

### 独立 Softmax 图复验

固定 256×32,768，双方输出 FP16。输入就绪到写出完成的图重放中位数为厂商 CoreX PyTorch FP16 309.41 µs、项目 INT8 65.84 µs，提速 4.70×。项目全量相对 L2 为 0.0006494%，两条图均复现已对拍的结果。记录位于 `reports/t150-pv-verify-oemhpw-softmax/softmax.json`。

### 残差 RMSNorm 与 INT8 定标

图重放从 BF16 激活、残差和归一化权重就绪开始，输出 BF16 归一化结果与更新后的残差、INT8 码和 FP32 逐行尺度。厂商使用 ixFormer 的 `residual_rms_norm_with_quant` 并开启 `return_normed`。最初按原地更新读取 `sgl_kernel.fused_add_rmsnorm` 的结果，读到的是调用前的输入。以下数据来自修正后的融合入口。

分别按实现的舍入口径建立 PyTorch 参考。厂商先将残差和舍入到 BF16，从 FP32 的归一化加权结果生成 INT8 码和尺度。项目实现从 FP32 残差和计算均方，将单位向量和加权输出分别舍入到 BF16，再按该结果定标。2,048 和 8,192 行上，厂商反量化输出相对 L2 分别为 0.01486% 和 0.01516%，项目分别为 0.03627% 和 0.03991%。

宽度为 2,048 时，2,048 行的同场厂商为 76.01 µs，项目为 86.03 µs。8,192 行分别为约 264.5 µs 和 285.5 µs。16 warp 的候选在 8,192 行约为 280 µs，仍高于原生，保留当前实现。样本和参考对拍见 `reports/t150-norm-rounding-zeu0a1-bench/rmsnorm_rounding.json`。

8,192 行的候选使用 4 个 warp，每次写出两个相邻的 INT8 码。保留原 INT8 张量字节布局、两次 BF16 舍入和 FP32 逐行尺度，BF16 输出和残差仍全量写出。三组输入分别为 263.29–263.57 µs，同场厂商为 264.56–264.73 µs。项目全量反量化输出对同精度 PyTorch 参考的相对 L2 最高 0.03897%。采用同一 4 warp 写法的 2,048 行候选为 76.40–76.48 µs，仍略高于厂商的 76.07–76.18 µs。候选数据见 `reports/t150-rms-pack-repeat-d3pkhd-bench/rmsnorm_pack_repeat.json`。

天垓 vLLM 在有残差且需要定标的 8,192×2,048 形状启用打包。实际 `rmsnorm_bf16` 入口在三个种子上的图重放为 263.17–263.44 µs，未打包路径为 283.76–284.47 µs，同场厂商为 264.45–264.70 µs。计时包含 BF16 归一化输出、BF16 残差、INT8 码和 FP32 尺度四项写出。归一化、残差和反量化输出对同实现 PyTorch 全量参考的相对 L2 最大分别为 0.00218%、0 和 0.03794%。FP32 尺度与未打包入口逐元素一致，有少量 INT8 码值变化。每个种子均包含一行残差相消输入。原始样本见 `reports/t150-rms-packed-prod-iei5d8-isolated/rmsnorm_pack_prod.json`。

32K 整模采用同一单板双 die TP=2、vLLM `FULL_DECODE_ONLY` 和原样本配置。两轮预热后的四轮正式请求均在每个 die 重放 127 次 Decode 图，输出轨迹哈希与原生一致。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| Gate/Up 短尾版 | 4.737836 | 2.031167 | 6.777070 |
| 叠加 RMSNorm 打包 | 4.721720 | 2.015762 | 6.747911 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

打包版四轮全请求为 6.749645、6.750386、6.746176、6.744972 s。独立采集的 rank 0 Prefill trace 中，388 次同规模 RMSNorm 核的累计设备时间从 108.66 降至 99.73 ms。打包只在有残差且需要定标的 Prefill 入口派发。源码和请求及 trace 分别位于 `reports/t150-rms-packed-prod-iei5D8/source/` 和 `reports/t150-rms-packed-prod-iei5d8-bench/`。

### O 与 QKV 投影的写出拆分

固定 M=8,192、K=2,048，O 的 N=2,048、QKV 的 N=2,560，输入包含 INT8 激活和权重、逐行与逐通道尺度。重新采样的完整图时延分别为 308.52 对厂商 278.14 µs、390.46 对厂商 333.70 µs。项目和厂商的完整输出均按 PyTorch 同精度参考验证。

保留 INT8 矩阵乘，用每个 tile 的 INT32 累加和代替完整写出，O 从 307.91 降至 257.84 µs，QKV 从 387.51 降至 322.30 µs。首末 tile 的累加和与 PyTorch 一致。保留 BF16 全量写出，仅省去两项定标，时延只降约 6–8 µs。改用 block pointer 写出，结果逐元素一致，时延接近原版。对照将差距集中到全量输出和对应的布局转换。校验和版本测量的是简化写出，无法作为完整 GEMM 结果。数据位于 `reports/t150-dense-tail-xh8gye-bench/dense_tail.json`。

### O 与 QKV 投影的输出块调度

在相同输入、分块和两级流水下，手工打包连续 BF16 输出增加了布局转换，共享内存从 64 KiB 增至 128 KiB。调换矩阵乘的操作数，以及在同一程序内将 M 或 N 分成两块分别计算和写出，均比原版慢。将生成的输出布局直接改为更宽的向量或矩阵累加器顺序，也未降低完整时延。各变体的全量结果均可逐元素对拍。原始记录位于 `reports/t150-dense-store-xrkm28-bench/dense_store.json`、`reports/t150-dense-split-store-2af1hn-bench/dense_split_store.json` 和 `reports/t150-dense-output-layout-tgsrie-bench/dense_output_layout.json`。

将调度顺序从一组行块共用同一列块，改为同一行块连续处理各列块。对旧实现交替重放时，O 从 312.46 降至 280.47 µs，QKV 从 391.93 降至 358.58 µs。另与厂商交替重放时，O 为 278.87 对 276.67 µs，QKV 为 353.04 对 334.30 µs。两种形状对 PyTorch 全量同精度参考的相对 L2 均为 0。单列轮转及拆开 QKV 尾部两列块的候选收益较低。这个对照改变了各块的发射顺序，既可能影响激活复用，也可能影响输出写回。重复样本见 `reports/t150-dense-row-order-w8nkyc-bench/dense_row_order.json`。

将行优先调度接回 `scaled_int8_gemm` 后，正式入口独立图重放的 O 为 276.64 对厂商 276.46 µs，QKV 为 353.72 对厂商 332.95 µs。两侧对 PyTorch 同精度参考的全量相对 L2 均为 0。结果位于 `reports/t150-row-projection-kcjzxz-dense/dense_runtime.json`。

同卡 32K 整模 A/B 各预热两轮、正式计时四轮。两个 die 每轮各重放 127 次 Decode 图，固定轨迹哈希与原生一致。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 原投影调度 | 4.748475 | 2.431443 | 7.188523 |
| 行优先调度 | 4.745244 | 2.431896 | 7.186149 |

另采一轮 rank 0 trace，192 次 O 投影由累计 58.792 降到 54.884 ms，192 次 QKV 由 73.932 降到 69.269 ms。合计缩短 8.571 ms。正式端到端中位数相差 2.374 ms，接近相同配置下的轮间波动。新版全请求时延为 7.184784–7.187694 s。复跑源码见 `reports/t150-row-projection-KcjzXz/source/`，两组请求记录和 trace 见 `reports/t150-row-projection-kcjzxz-{stock,row}/`。

### Prefill QKV 网格与写回复验

厂商整模 trace 中，两种稠密投影用 256×256×64 分块、1,024 线程和 64 KiB 共享内存。QKV 的发射网格为 10×32，O 为 8×32。将项目入口的行优先网格改成相同的二维坐标，QKV 的同场配对为 359.91 对厂商 334.55 µs，实际入口另测为 354.34 对 333.78 µs。反转网格主轴和两个列块一组的三维网格均更慢。固定 QKV 运算和完整输出，改成 3,072 或 4,096 元素的物理行距、预分块权重，以及在 K 循环中展开两步也未改善时延。校验和诊断在一维网格上为 331.20 µs，与该轮项目完整投影的时差为 22.74 µs。它仍包含每块的归约和校验和写出。原始记录见 `reports/t150-dense-grid-cmds83-bench/grid.json`。

在相同计时边界下，128×512、512×128、256×512、512×256 和双级 K128 的完整 BF16 输出均与实际入口逐元素一致，时延均高于 256×256×64。两级与三级 K32 候选均在当前 FlagTree 后端的编译 pass 中失败。记录见 `reports/t150-dense-tiles-wdslzc-bench/tiles.json`。

生成的 TTGIR 在矩阵累加器布局下完成定标并舍入到 BF16。默认 4×4 warp 的写出布局使用两次寄存器和 lane 的交换。基于同一份 IR，把一个 warp 内对应的两个矩阵块用一次交换变成连续成对写出，QKV 为 357.37 µs，原 IR 的对应复测为 356.48 µs。改变 warp 分配为 8×2、2×8、16×1 或 1×16 的完整结果均与 PyTorch 同精度参考逐元素一致，最快的替代分配为 390.44 µs。生产入口保留 4×4 和原写出布局。实验在独立复跑目录编译修改后的 IR。记录见 `reports/t150-dense-warp-store-4xduja-bench/dense_warp_store.json`。

CoreX 默认写回的 LLVM 产物每块有 32 条 `stp.vs.pred.i32`。在同一布局中关闭 STP 路径后，这些指令改为普通全局写出，寄存器数由 99 增至 153，QKV 的交替测量由约 359.55 增至 468.05 µs。保留 STP 更改缓存策略时，`.cg`、`.cs`、`.wt` 的完整时延均增加。各项与 PyTorch 参考的全量相对 L2 均为 0。原始记录见 `reports/t150-dense-cache-fwhu6m-bench/store_cache.json`。

保留 STP 和原布局，在独立编译实验中将 32 个 warp 写回偏移换成由寄存器布局推导的字节常量。O 和 QKV 全量输出均逐元素相同。QKV 配对时延为 356.98 µs，重新编译的原 IR 为 357.86 µs。另在 Triton 源码中分开计算 tile 基址与 tile 内偏移，QKV 为 358.15 µs。两组对照均保留完整 BF16 写出，生产入口沿用原实现。编译产物和记录见 `reports/t150-dense-stp-const-xylijx-ir/` 和 `reports/t150-dense-stp-offset-u1ohxx-affine/`。

### Prefill QKV 的块内计时与输入供数

在相同的 256×256×64 分块、完整 BF16 输出和图重放下，记录每个块的设备计数器。插桩版与正式入口逐元素一致，O 和 QKV 的 PyTorch 同精度全量相对 L2 均为 0。寄存器、共享内存开销保持在 99 个寄存器和 64 KiB。以下为各阶段的块内计数中位数，时间点跟随生成指令记录。末尾计数在 BF16 写指令之后读取，包含发射和其中的等待，完整写回时延仍以设备事件为准。

| 投影 | 入口到矩阵乘循环末尾同步 | 同步到第一条 BF16 写出 | 第一条写出到末尾计数 |
| --- | ---: | ---: | ---: |
| O 投影 | 42,588 | 1,568 | 5,060 |
| QKV | 44,088 | 1,412 | 5,120 |

同测正式入口为 O 276.34 µs、QKV 352.76 µs，厂商分别为 276.86 和 332.61 µs。QKV 的块内计数增加主要出现在地址计算、输入载入和矩阵乘所在的第一段。两种投影在原生整模 trace 中使用相同的矩阵乘模板。块内计数来自项目实现，厂商的整核时延来自独立图重放。记录位于 `reports/t150-dense-phases-v2-hw3qrr-bench/dense_phases.json`。

将激活或权重的物理行距从 2,048 调为 2,112、2,176 或 2,304 字节，保持逻辑形状和运算一致。其中激活行距 2,112 的 QKV 首段中位数由 43,820 降至 42,744，完整诊断核为 355.81 µs，对同测厂商 334.03 µs。把激活布局复制纳入图后为 549.47 µs。单独改变 A/B 的读缓存提示，以及为权重增加行距，均未弥补完整 QKV 差距。所有完整输出逐元素一致。记录位于 `reports/t150-dense-operands-bzhvuq-bench/dense_operands.json`。

### Prefill QKV 的 K 尾段

查看 LLVM 产物时，发现两级流水在每轮矩阵乘后发出下一段 A/B 的加载。用独立编译实验调整预取的发射位置。只将权重加载提前时，独立 QKV 由 357.97 降至 352.86 µs，同测厂商为 332.60 µs。增加逐轮分支以跳过末轮预取时为 413.14 µs。输出均逐元素一致。原始记录位于 `reports/t150-dense-prefetch-vgdb6j-bench/dense_prefetch.json`。

使用源代码显式让 A/B 跨迭代保留时，生成产物失去部分或全部 SME 加载，完整时延增加。将最后一段 K 乘加移到两级流水循环之外，保留 SME 加载，完整 QKV 由同组对照的 356.64 降至 346.00 µs，厂商为 332.47 µs。O 投影在同一调整下约 279.73 µs，原对照为 278.85 µs。所有通过计时的完整输出均与现有入口逐元素一致，同精度 PyTorch 全量相对 L2 为 0。试验记录位于 `reports/t150-dense-prefetch-source-vqy6uq-bench/dense_prefetch_source.json`。

`scaled_int8_gemm` 在天垓 150、M=8,192、N=2,560、K=2,048 的 BF16 输出路径采用 K 尾段处理。两组种子与旧入口交替重放，QKV 由 355.24–355.78 降至 348.75–349.12 µs，每组配对省 6.49–6.66 µs。另与厂商交替重放时分别为 345.73–346.22 和 333.16–333.68 µs。O 投影为约 278 µs。更换图中的激活和尺度后复验，整张输出与原版及 PyTorch 同精度参考逐元素一致。单算子记录位于 `reports/t150-qkv-peel-joint-h3nlc5-dense/dense_runtime.json`。

同一张天垓板的双 die 上，固定 32,768 输入、128 个输出、TP=2、并发 1、258 个 KV 页和 `FULL_DECODE_ONLY`。两个版本各预热两轮、正式计时四轮。每个 die 在覆盖核对时执行 192 次 Prefill QKV 和 48 次 Decode QKV 捕获，所有正式请求实际重放 127 次 Decode 图。输出轨迹哈希与厂商相同。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 原 QKV 循环 | 4.727978 | 1.846648 | 6.583808 |
| QKV 尾段移出循环 | 4.726179 | 1.841415 | 6.576701 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

本轮 Prefill 中位数缩短 1.80 ms，全请求中位数缩短 7.11 ms。代码改动作用于 Prefill QKV，Decode 样本单独列示。两组整模日志及请求记录位于 `reports/t150-qkv-peel-joint-h3nlc5-{stock,candidate}/`。当前 `int8_gemm.py` 与候选源码 `reports/t150-qkv-peel-joint-h3nLc5/source/qwen3_int8/int8_gemm.py` 的 SHA-256 一致。

### Prefill QKV 的尺度时序与尾段读入

保持 INT8 输入和完整 BF16 输出，在 K 循环入口、尾段乘加之前及乘加之后对照逐行和逐通道尺度的读取位置。把行尺度移到 K 循环前，在两组输入上分别节省 1.67 和 2.74 µs。与厂商交替重放时分别为 344.25 和 343.82 µs，同场厂商为 333.47 和 333.03 µs。O 投影在同一调整下耗时增加，权重尺度提前读取的收益较小。各候选对拍均逐元素一致。原始结果位于 `reports/t150-dense-scale-f3h6nf-bench/dense_scale_timing.json`。

在每轮 K 循环加入设备计数器后，测得的是供数等待与块内同步，以及从同步返回到下一段输入发射前的循环体。O 和完整循环的 QKV 的阶段计数相近。已拆尾段的 QKV 在计时插桩后，寄存器从 100 增至 112，时延由 346.20 增到 381.85 µs。提前取行尺度的候选在插桩后，寄存器从 117 增至 130，时延由 342.84 增到 627.58 µs。因此保留未插桩的完整图重放作为性能对照。阶段样本位于 `reports/t150-dense-loop-phases-x75wkz-bench/dense_loop_phases.json`。

已拆尾段的 LLVM 产物会在循环中预取最后一段 K，离开循环后再次读取同一段。通过独立编译探针让尾段从已有共享内存数据读取，去掉两条重复的 SME 载入和相关等待。两组 BF16 输出逐元素一致，PyTorch 同精度全量相对 L2 为 0。保留末次同步时为 349.50–350.04 µs，同组原调度为 346.12–346.14 µs。再去掉末次同步也未改善时延。原始结果位于 `reports/t150-dense-last-k-reuse-dbms1n-bench/dense_last_k_reuse.json`。

在源码中交换 A 和 B 的读取顺序、给 K 维载入加边界判断，以及把最后两段 K 都移出流水循环。两组输入的完整输出均逐元素一致。相同场次，仅提前读取行尺度的 QKV 为 343.35–343.42 µs。先读取权重或拆出两段尾部的版本约为 348–349 µs，加入 K 维边界判断后约为 671 µs。原始结果位于 `reports/t150-dense-load-order-njubdk-bench/dense_load_order.json`。

### SwiGLU 两行循环

在 Qwen3 的 65,536×768 BF16 输入上，每个程序串行计算两行，分别读取输入的前半和后半。与一行一程序的旧版交替进行图重放，旧版约 227.57 µs，两行候选约 220.30 µs，对厂商 217.03 µs。输出的 INT8 码和 FP32 尺度与旧版逐项一致。改为打包写出或在定标时显式乘倒数，变化在约 1 µs 内。后者会改变少量码值。诊断记录位于 `reports/t150-swiglu-serial-wb6lta-bench/swiglu_serial.json` 和 `reports/t150-swiglu-store-native-lwiebo-bench/swiglu_store.json`。

采用两行循环后，工作树正式入口为 220.22 µs，同场厂商为 216.98 µs。项目对同精度 PyTorch 参考的相对 L2 为 0.01738%。在真实模型 rank 0 的额外 Prefill trace 里，192 次 SwiGLU 的设备累计时间从 43.424 降到 42.546 ms。四轮正式整模 Prefill、Decode、全请求中位数分别为 4.744225、2.049301、6.802354 s。全请求比上一版约多 5.68 ms，仍比同机原生 W8A8 快 1.1615×。两 die 每轮各重放 127 次 Decode 图，固定轨迹哈希与上一版、厂商一致。工作树源码和样本位于 `reports/t150-swiglu-serial-prod-lXTWDK/source/` 和 `reports/t150-swiglu-serial-prod-lxtwdk-{isolated,bench}/`。

用两个随机种子复测 65,536×768 BF16 形状，原入口为 220.37–220.60 µs，配对厂商为 216.88–217.33 µs。合并读取 gate 和 up 后，图重放为 220.33–220.43 µs，码值及尺度均与原实现逐元素一致。改用三行循环、256 加 128 列、带掩码的 512 列，时延均增加。FP32 绝对值用整数位比较的版本在首个样本为 220.35 µs，同精度 PyTorch 的相对 L2 为 0.01733%。将比较缩到 BF16 位宽的实验在当前 CoreX LLVM 后端的 `v4bf16 fabs` 指令选择处中止。记录见 `reports/t150-swiglu-{reduce-kfie65,vector-tc3z7c,maxbits-bpivc9}-bench/`。

两个种子的原入口为 220.30–220.63 µs。关闭 `STP` 写回后为 219.90–219.97 µs，同场厂商为 216.98–217.28 µs。两种写回的 INT8 码和 FP32 尺度逐元素一致，PyTorch 同精度相对 L2 为 0.01738% 和 0.01846%。记录位于 `reports/t150-swiglu-stp-7sk19h-bench/swiglu_stp.json`。

按行改变复用顺序并对照 `.cg` 读缓存策略。保留完整合同且逐元素一致的最快候选为 219.92–219.96 µs，同场厂商为 217.22–217.39 µs。另一个探针读取相同数量的 BF16 元素，用简单位运算生成同大小的 INT8 输出，并写出一份 FP32 逐行数据，时延为 219.71–219.75 µs。该探针省去了激活、行内归约和定标，且改变了寄存器使用。结果显示，在当前映射和内存布局下进一步简化算术的收益有限。原始记录位于 `reports/t150-swiglu-row-access-uvoxxn-bench/swiglu_row_access.json`。

厂商 trace 显示主核发射 4,096 个块，每块 1,024 线程，无共享内存。项目以每 lane 一对 BF16 元素实现每 warp 一行。初版写尺度时将每个 warp 的归约结果重排给同一 warp，生成 64 字节共享内存和一次块内同步。让完成归约的 warp 直接写自己的尺度后，两项均消除。保持 16 个 warp 时，两个种子的配对图重放由 267.09–267.26 µs 降至 219.02–219.13 µs。默认编译设置下，两个 warp 的候选为 218.40–218.42 µs，同场厂商为 216.94–217.05 µs。单独关闭 STP 写回的诊断候选最低为 217.78–217.97 µs。INT8 码和 FP32 尺度均逐元素一致。拆回逐元素载入后，编译产物又出现共享内存及同步，完整时延增加。

显式 Gluon 布局试验在当前镜像中因缺少 `gluon_ir` 绑定而在编译阶段结束。上述实测均使用常规 Triton 前端。记录位于 `reports/t150-swiglu-scale-store-o30fdr-bench/swiglu_scale_store.json`、`reports/t150-swiglu-scale-default-hy4lte-bench/swiglu_scale_default.json` 和 `reports/t150-swiglu-plain-scale-mynpi7-bench/swiglu_plain_scale.json`。

两个 warp 的实现保留相邻元素成对读入和 warp 内的尺度写回。采用 `.cg` 写出 INT8 码后，两组输入的配对时延为 217.99–218.04 µs，同场厂商为 216.94–216.99 µs。码值与尺度逐元素一致。将行内元素交错成 16 或 32 个相邻元素对的连续段，时延增至约 226 或 235 µs。共用定标倒数可将除法数由 12 降到 7，时延为 217.65–217.78 µs，两组分别出现 952 和 990 个码值变化。原始记录位于 `reports/t150-swiglu-store-order-v2-le2aop-bench/swiglu_store_order.json`。

将部分成对读入合成 64 位载入并用 32 位写出四个 INT8 码，编译产物由六条 32 位载入变为两条 64 位和两条 32 位载入，两组输出仍逐元素一致。默认编译设置下该方案约为 228 µs，同场的两元素方案约为 218 µs。原始记录位于 `reports/t150-swiglu-mixed-words-7twmmn-bench/swiglu_mixed_words.json`。

正式入口在天垓 150 的 65,536×768 BF16 输入上启用两个 warp 的实现，BF16 输入和 INT8 输出分别要求四字节和两字节对齐。两组种子与旧入口配对时，时延由 220.20–220.37 降到 218.12–218.27 µs。另与厂商配对时，时延为 217.93–218.18 µs，厂商为 217.05–217.15 µs。固定输入及变更激活后的图重放，码值和尺度均与旧入口逐元素一致，PyTorch 同精度相对 L2 最高为 0.01846%。验证覆盖未对齐的输入或输出、FP16 小批次、空行数及用户传入的对齐输出。原始记录位于 `reports/t150-swiglu-warp-prod-md9v4q-operator/swiglu_warp_entry.json`。

分进程的整模 A/B 预热两轮，各计时四轮。额外采集的 rank 0 Prefill trace 中，192 次 SwiGLU 的累计时延由 42.210 降到 41.959 ms。候选的 Prefill 请求中位数多 2.41 ms，两组的时延范围重叠。随后在同一个 vLLM 进程中于计时前切换实现，交替运行两种配对顺序。四轮预热后的 16 次正式请求共八对，Prefill 和全请求的配对中位数分别缩短 0.76 和 1.32 ms，均有六对更快。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 两行串行，交替测试 | 4.716516 | 1.842717 | 6.569637 |
| 两个 warp 并行，交替测试 | 4.715803 | 1.842295 | 6.566848 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

所有正式请求均使用同一张板的两个 die、32,768 输入和 128 输出、TP=2、并发 1、258 个 KV 页及 `FULL_DECODE_ONLY`。每个 die 每轮实际重放 127 次 Decode 图，输入和输出哈希与原生一致。分进程记录及 trace 位于 `reports/t150-swiglu-warp-prod-md9v4q-{stock,candidate}/`，交替测试记录位于 `reports/t150-swiglu-interleaved-ppxxxw-bench/requests.json`。本地 `portable/swiglu.py` 与候选源码 `reports/t150-swiglu-warp-prod-mD9V4q/source/portable/swiglu.py` 的 SHA-256 一致。

### 单 token 投影的向量归约

O 和 QKV 的单 token 形状分别为 M=1、N=2,048 或 2,560、K=2,048。固定 INT8 输入、FP32 定标和 BF16 输出，八组权重轮流进入同一张图。每程序改为归约两列，O 用两个 warp，QKV 用一个 warp。与旧版交替重放时，O 由 13.88 降至 12.37 µs，QKV 由 16.23 降至 14.16 µs。两种形状的全量同精度相对 L2 都为 0。同场厂商约为 10.7 和 12.3 µs。

权重作为矩阵乘左操作数的候选可以正确编译，并使用了 INT8 矩阵指令。将单个 token 放进矩阵 tile 后，图重放约为 34.8–59.9 µs。实际路径沿用 INT32 向量归约，且完整分块直接载入。对照见 `reports/t150-gemv-operands-aigjna-bench/gemv_operands.json`。

正式投影入口复测的八组权重单次时延，O 为 12.24 对厂商 10.78 µs，QKV 为 14.38 对厂商 12.34 µs。两种形状的单权重组也通过完整对拍。另核对了 K=384 的掩码载入路径，其输出对同精度参考的相对 L2 为 0。结果见 `reports/t150-gemv-narrow-wusjmt-isolated/dense.json`。

采用新投影后，32K 整模预热两轮、正式计时四轮。每个 die 每轮各重放 127 次 Decode 图，固定输入及输出轨迹与上版和同机厂商一致。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 上版单 token 投影 | 4.744225 | 2.049301 | 6.802354 |
| 两列向量归约 | 4.744774 | 2.027717 | 6.782050 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

四轮全请求为 6.781498、6.780682、6.782603、6.784428 s。Decode 中位数缩短 21.58 ms，全请求缩短 20.30 ms。工作树复跑源码在 `reports/t150-gemv-narrow-wuSJmt/source/`，正式请求记录在 `reports/t150-gemv-narrow-wusjmt-bench/requests.json`。

### 单 token 投影的权重读取诊断

轮换同样八份完整 INT8 权重，O 和 QKV 的厂商时延为 10.80、12.33 µs，项目为 12.25、14.39 µs。保留权重读取和行内整数归约，用每行 INT32 校验和作输出的诊断为 9.42、11.14 µs。各行校验和与 PyTorch 一致。这组诊断简化了激活读取、乘法、定标和写回，时差包含这些路径以及不同的寄存器和发射布局。

完整合同下，将四个 INT8 载入合成一次 32 位载入再解包，或显式改变权重缓存策略，配对收益最大约 0.18 µs，两种形状均未达到厂商时延。所有完成计时的完整候选与项目原入口逐元素一致，对全量 PyTorch 同精度参考的相对 L2 为 0。内联 PTX 写法由当前 CoreX 后端的汇编解析器拒绝。记录见 `reports/t150-gemv-traffic-8xkghg-bench/gemv_traffic.json` 和 `reports/t150-gemv-dot4-iwhdWP/bench.log`。

### 天垓单 token 投影的 INT8 四路点积

CoreX 汇编器接受 `ml_dot4_add_i32_i8`。将四个连续的有符号 INT8 码作为一个字读取，用这条指令计算四项乘加，再以 INT32 对 K 归约。乘激活和权重尺度及转换输出的合同沿用原投影。单算子候选用一个 warp 计算两列，编译分配 24 个寄存器，无 spill 或共享内存。将打包数据解开后使用标量算术的对照为 12.12 和 14.31 µs。四路点积在同一批数据上的设备事件时间为 9.76 和 11.39 µs。候选与原入口完整输出逐元素一致。原始数据和编译产物见 `reports/t150-gemv-corex-dot4-rwblfs-bench/`。

实际 `scaled_int8_gemm` 入口仅在天垓 150 的两种单 token、K=2,048 形状使用四路点积，并检查激活和权重的四字节对齐。以下是八份权重轮换的设备事件中位数。旧实现、新实现和厂商的 BF16 输出对同精度 PyTorch 全量参考的相对 L2 均为 0。

| Decode 投影 | 项目旧实现（µs） | 四路点积（µs） | 同场厂商 W8A8（µs） |
| --- | ---: | ---: | ---: |
| O | 12.227 | 9.975 | 10.744 |
| QKV | 14.371 | 11.520 | 12.294 |

单份权重的两种形状也追平厂商。带用户分配的输出、`-128` 与 `127`、未对齐输入，以及 FP16 和 BF16 输出的八个边界用例均与独立参考逐元素一致。K=384 回退样本的相对 L2 为 0。门槛针对实际模型的两种投影形状。源码和单测记录分别位于 `reports/t150-corex-dot4-prod-rQQLEq/source/` 和 `reports/t150-corex-dot4-prod-rqqleq-isolated/dense_dot4_production.json`。

单独启用稠密投影四路点积时，32K 图模式四轮的 Prefill、Decode、全请求中位数为 4.729143、1.997494 和 6.735767 s。相对上版 Decode 缩短 18.27 ms，全请求缩短 12.14 ms。对照和新版本均在每个 die 每轮重放 127 次，输入和固定输出 token 哈希一致。额外的 rank 0 trace 记录 127 次 `cudaGraphLaunch`，该 profiler 在当前 CoreX 环境未展开图内设备调用。样本位于 `reports/t150-corex-dot4-prod-rqqleq-bench/`。

### Decode 专家投影的 INT8 四路点积

将同一条有符号点积用于 MoE Gate/Up 和 Down。每次图重放轮换四组各八个专家的输入。厂商 Gate/Up 输入在计时前已按专家就绪，输出按专家顺序对拍。两侧 Down 均写回路由顺序，厂商权重使用 ixFormer 需要的转置布局。Gate/Up 的候选采用每程序两列和一个 warp，Down 采用八列和两个 warp，均在网格中相邻派发不同专家。

候选 Gate/Up 由 37.96 降至 23.37 µs，Down 由 34.02 降到 23.74 µs。与同场厂商分别配对为 23.36 对 74.48 µs 和 23.71 对 33.96 µs。候选全量输出与旧实现及同精度 PyTorch 参考逐元素一致。改变图输入中的专家编号并加入无效路由后重放，输出仍与对应参考相同，无效路由输出为 0。候选记录位于 `reports/t150-corex-route-dot4-j8gqvo-bench/route_dot4.json`。

将两条专家投影接回 `route_gemv` 后，实际入口的 Gate/Up 为 23.38 对同场厂商 74.45 µs，Down 为 23.74 对 33.95 µs。相对旧入口的配对测试分别由 38.01 降至 23.43 µs、33.97 降至 23.69 µs。相对 L2 均为 0，未对齐输入走旧入口，重放后替换路由及无效路由校验通过。包含 Gate/Up、SwiGLU、Down 的组合相对 PyTorch 同实现参考及重放改变路由后的相对 L2 均为 0。联合版 O 和 QKV 再测为 9.98 对 10.72 µs、11.54 对 12.35 µs。原始记录位于 `reports/t150-corex-dot4-joint-q6ffii-{dense,experts,pipeline}/`。

联合版图模式的固定请求各预热两轮、正式计时四轮。工作代码的两个 kernel 模块与复跑快照通过 SHA-256 核对。快照的验证驱动在图捕获时记录四个投影的实际发射，两个 die 均记录 O、QKV、Gate/Up、Down 各 48 次。正式计时每轮每个 die 重放 127 次，固定输入和输出哈希与原生相同。

| 路径 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 四路点积前 | 4.721720 | 2.015762 | 6.747911 |
| 仅稠密投影使用四路点积 | 4.729143 | 1.997494 | 6.735767 |
| 稠密与专家投影均使用四路点积 | 4.728844 | 1.845917 | 6.584088 |
| 同机厂商 W8A8 | 5.260252 | 2.630586 | 7.900932 |

联合版的四轮全请求为 6.583322、6.586928、6.583600、6.584575 s。相对仅替换稠密投影，Decode 节省 151.58 ms，全请求节省 151.68 ms。复跑入口为 `reports/t150-corex-dot4-joint-q6FFiI/controller.sh`，计时和每 die 的捕获核对见 `reports/t150-corex-dot4-joint-q6ffii-bench/requests.json`。

## 环境与源码

- 主机为 u79。PCIe 路径显示逻辑设备 0 和 1 同属物理插槽 10，各有 32 GiB HBM。
- 单算子使用 CoreX 4.5.0、PyTorch 2.10.0 和 FlagTree 0.6.0+iluvatar.git7d5dbab6。容器镜像 ID 为 f7ca2198aa97。
- 通用 kernel 来自 e81c7955c1dac4d8b2b8198fe3554ff1cb598ded，迁移首轮保留了算子实现。天垓原生分页计时和 32K 请求驱动见 ce13043。
- 复跑目录为 u79 的 /data1/flagos-qwen3-tiangai150。原始报告位于该目录的 reports。

## 同精度正确性

| 算子 | 样本范围 | 最大相对 L2 |
| --- | --- | --- |
| W8A8 expert Down | Qwen3 rank 0 的已发布权重，M 为 1、8、64、2,048 | 0 |
| RMSNorm 和逐 token 定标 | 5×2,048，含相消零行 | 0 |
| SwiGLU 和逐 token 定标 | 5×768，含零行 | 0 |
| 独立 Softmax | 4/8 bit 共 22 例 | 0 |
| 稠密 Attention | 4/8 bit 共 14 例 | 0.08652% |
| 分页 Attention | 4/8 bit 共 26 例 | 0.08813% |

相对 L2 使用独立 PyTorch 同精度同实现参考。分页性能样本为 8,192 新查询、32,768 总 KV、16 个 Q 头、2 个 KV 头、head dim 128、页长 128。该形状的抽样查询与 PyTorch 同实现参考的相对 L2 为 0.00284%。

## 单算子同卡浮点对照

| 路径 | 浮点基线 | 通用 INT8 | 计时边界 |
| --- | ---: | ---: | --- |
| 独立 Softmax 256×32,768 | 0.306 ms | 0.061 ms | 各自的输入就绪 |
| 8K×32K 分页 Attention | 23.988 ms | 771.669 ms | Q 和分页 KV 就绪 |
| 8K×32K 分页 Attention | 24.123 ms | 771.048 ms | 浮点 QKV 就绪，包含 KV 写页及候选量化 |

分页基线为 ixFormer FP16。写页对照由 PyTorch 更新 FP16 页后调用 ixFormer。独立 Softmax 基线为 CoreX PyTorch FP16 Softmax。

GEMM 比较同一层同一专家的 CoreX FP16 Linear 和通用 W8A8 GEMM，K=384、N=2,048。激活为固定种子的合成 FP16。

| M | FP16 µs | INT8 输入就绪 µs | PyTorch 动态定标加 INT8 GEMM µs |
| ---: | ---: | ---: | ---: |
| 1 | 10.97 | 13.20 | 52.93 |
| 8 | 11.05 | 13.61 | 62.77 |
| 64 | 11.59 | 11.78 | 77.92 |
| 2,048 | 48.73 | 188.48 | 310.82 |

RMSNorm 和 SwiGLU 使用 CoreX `sgl_kernel` 的融合浮点实现对照。计时从输入就绪到输出完成。RMSNorm 包含残差相加，低比特实现含逐 token 定标，两侧均预分配输出或复用输入缓冲。

| 单算子 | M | 厂商浮点 µs | 通用 INT8 µs | 加速比 | 同精度相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 residual RMSNorm，宽度 2,048 | 1 | 5.937 | 5.808 | 1.022× | 0 |
| BF16 residual RMSNorm，宽度 2,048 | 2,048 | 63.560 | 66.625 | 0.954× | 0.03828% |
| FP16 SwiGLU，宽度 384 | 1 | 3.623 | 4.190 | 0.865× | 0 |
| FP16 SwiGLU，宽度 384 | 2,048 | 13.210 | 14.873 | 0.888× | 2.052×10⁻⁶% |

每组采 40 个设备事件样本。原始结果见 `u79:/data1/flagos-qwen3-tiangai150/reports/elementwise-native-env/result.jsonl`。

## SGLang eager 迁移诊断

原版 BF16 权重已比对冻结版本的分片布局和大小。W8A8 权重来自 RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8 的公开版本 b2b37fb1c4cd5a5769b841ef1f672627b8304d8e，七个分片均匹配发布方的 SHA-256。

固定输入由 qwen3_int8/bench_fixed_request.py 生成。SGLang 基准通过 `/generate` 的流式响应校验输入和输出 token 数，分别记录 TTFT、首 token 后的 Decode 和请求到末 token。vLLM 请求驱动还会核对逐次返回的 token ID 并记录 SSE 完成时间。

2026-12-03，在同一张板的两个 die 上，CoreX SGLang 原版 BF16 和原生 W8A8 各完成一轮 32K 预热和三轮正式请求。每轮核对服务端返回的 32,768 输入和 128 输出，并确认首个流式响应仅含一个生成 token。正式计时关闭 profiler、CUDA Graph、分段图和重叠调度，Prefill 按 2,048 token 分块，BF16 KV 池限制为 33,024 token。模型最大上下文也设置为 33,024，给请求保留调度器的长度余量。

| 阶段 | BF16 三轮中位数 | W8A8 三轮中位数 | 加速比 |
| --- | ---: | ---: | ---: |
| Prefill TTFT | 36.429 s | 30.521 s | 1.194× |
| Decode | 23.578 s | 19.912 s | 1.184× |
| 请求到末 token | 60.009 s | 50.432 s | 1.190× |

两组使用 CoreX SGLang `0.0.0.dev12226+g56e19b7a9`，镜像 ID 为 `dc67a0a57f53`。两组均关闭 FlagGems 的 ATen 替换，保留镜像自带的融合算子派发。SGLang Attention 走默认 Triton 后端，两组都存储 BF16 KV。W8A8 启动日志确认使用 `compressed-tensors`，激活动态逐 token 定标，权重静态逐通道定标。

服务使用 Radix KV 回收路径，在每次请求结束、计时完成后清空缓存。Prefill 日志核对 `#cached-token: 0`。关闭 Radix 缓存的试验会在完成整次请求后触发 KV 池回收异常。两组全请求范围分别为 59.989–60.016 s 和 50.409–50.462 s。原始样本和配置位于 `u79:/data1/flagos-qwen3-tiangai150/reports/sglang-bf16-flush-32k/` 和 `u79:/data1/flagos-qwen3-tiangai150/reports/sglang-w8a8-flush-32k/`。

## SGLang eager 的 Transformer 分阶段 profiling

同一固定请求单独采样。两组各采集 16 次 Prefill forward 和前 18 次 Decode forward。每个 die 按 GPU 启动关联归集，表中取两个 die 的均值。每项按该组 GPU 区间的并集计时。动态定标行记录可独立识别的 INT8 定标 kernel，融合在专家路径里的操作归入 MoE 专家。

| 路径 | BF16 Prefill s | W8A8 Prefill s | BF16 Decode 18 步 ms | W8A8 Decode 18 步 ms |
| --- | ---: | ---: | ---: | ---: |
| Attention 主核与 KV | 29.272 | 29.274 | 742.548 | 741.704 |
| QK Norm、RoPE 及其搬运 | 0.529 | 0.539 | 409.722 | 410.608 |
| QKV 与 O 投影 | 0.370 | 0.143 | 55.685 | 26.514 |
| MoE 专家 | 6.504 | 0.943 | 335.089 | 65.565 |
| MoE 路由与 TopK | 0.039 | 0.039 | 22.357 | 23.438 |
| 显式动态 INT8 定标 | 0 | 0.049 | 0 | 8.200 |
| die 间通信 | 0.876 | 0.907 | 97.998 | 82.584 |
| 残差与 Norm | 0.060 | 0.060 | 13.691 | 13.647 |
| GPU 活跃时间 | 37.710 | 31.979 | 1,702.549 | 1,392.679 |

Prefill 的 GPU 时间主要省在 MoE，原生 W8A8 跑到了 cuInfer 的 INT8 grouped GEMM，Attention 主核仍约 29.27 s，占 W8A8 Prefill GPU 活跃时间的约 91.5%。Decode 采样中，MoE 专家时间下降 269.5 ms，Attention 主核和 QK Norm、RoPE 基本持平。后者的热点包含 BF16 拷贝。

CPU 调度范围单列统计。Prefill 约为 225.315 ms 和 101.475 ms，Decode 18 步约为 23.855 ms 和 23.527 ms。端到端加速比采用上面的关闭 profiler 数据。诊断原始 trace 和分析 JSONL 位于 `u79:/data1/flagos-qwen3-tiangai150/reports/sglang-bf16-flush-32k-profile/` 和 `u79:/data1/flagos-qwen3-tiangai150/reports/sglang-w8a8-flush-32k-profile/`。

## SGLang eager 中的通用 GEMM 接入

在镜像 `f7ca2198aa97` 上使用 FlagTree `0.6.0+iluvatar.git7d5dbab6`。试验把 Qwen3 第 0 层 Attention 的输出投影 `o_proj` 接到现有 `qwen3_int8/int8_gemm.py`。激活代码和逐 token 尺度仍由 SGLang 的动态 INT8 定标产生，权重采用发布检查点的逐通道尺度。GEMM 输出 BF16。

两组容器均将 SGLang 动态定标的舍入调用改接至 FlagTree 通用 `libdevice.round`。在卡上用精确的正负半整数验证了舍入结果。替换 GEMM 的试验中，两个 die 均触发实际调用。Prefill 的 `M=2048` 各核对前 8 行，Decode 的 `M=1` 各核对整行，`N=K=2048`。独立 PyTorch 使用相同 INT8 输入、INT32 累加和相同尺度，输出转换至 BF16 后计算相对 L2。四组抽样均为 0。

两组使用同一 FlagTree 镜像和同一 W8A8 检查点。关闭 profiler 并固定 32,768 输入、128 输出，每组一轮预热、三轮计时。服务端实际记录的每组 64 个正式和预热 Prefill 分块都重新计算。

| 阶段 | 原生 W8A8 s | 首层 `o_proj` 用通用 GEMM s | 加速比 |
| --- | ---: | ---: | ---: |
| Prefill TTFT | 17.997 | 18.023 | 0.999× |
| Decode | 19.781 | 19.915 | 0.993× |
| 请求到末 token | 37.796 | 37.937 | 0.996× |

本组接入后，全请求中位数增加 141.3 ms，约 0.37%。原生运行的全请求范围为 37.755–37.800 s，通用 GEMM 运行的范围为 37.920–37.942 s。前一节的 BF16 与原生 W8A8 对照来自 CoreX SGLang 镜像，表中两列均来自本节的 FlagTree 镜像。

接入代码为 `qwen3_int8/sglang_t150_dense_gemm.py`。原始样本、命令和分 die 校验记录位于 `u79:/data1/flagos-qwen3-tiangai150/reports/sglang-w8a8-tle-round-stock/` 和 `u79:/data1/flagos-qwen3-tiangai150/reports/sglang-w8a8-tle-round-custom/`。

## 2026-12-04 · 32K Prefill Attention 固定偏移

单算子使用 8,192 个新 query、32,768 个总 KV token 及乱序物理页。图重放从投影后的浮点 QKV 计到 Attention 输出，包含定标、写页和 KV 布局准备。厂商对照使用 ixFormer FP16 分页 Attention。

| 实现 | 单算子中位数（ms） | 相对同测厂商 FP16 |
| --- | ---: | ---: |
| 在线 Softmax、FP16 PV | 25.615 | 1.004× |
| 固定行偏移、BF16 PV，按 Q/K 范数保护 | 22.265 | 1.155× |
| 确认页表完整后省去逐页缺页判断 | 21.115 | 1.218× |
| 将 V 加载提前到 Softmax 前 | 21.283 | 1.208× |
| 两项调度优化与按 tile 数值回退 | **20.620** | **1.247×** |

合用候选的厂商对照为 25.714 ms。1.5× 对应 17.143 ms，当前差 3.477 ms。PyTorch 使用相同 INT8 Q/K 码、逐 token 逐头尺度、BF16 PV 操作数和 FP32 累加。普通输入全量相对 L2 为 0.00529%，256 个 query tile 均走固定偏移。将 Q/K 幅值放大 12 倍后，256 个 tile 均走在线 Softmax，时延为 25.750 ms，BF16 PV 同精度全量相对 L2 为 0.00259%。两组图输出均与通过对拍的结果逐元素一致。

固定偏移路径在页表完整且数值范围满足条件时提前载入 V。它从实际 Softmax 分母判定 tile 是否需要在线重算。原先单独采用全层 Q/K 范数上界时，24K 和 32K 两段在双 die 的 192 次调用中，只有 63 次命中固定偏移。改为检查每个 tile 的实际分母后，同一真实请求的后两段共 49,152 个 tile，均命中固定偏移。

| 32K 输入、128 输出、TP=2，六轮中位数 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 原自研版 | 4.723 | 1.845 | 6.577 |
| 按 Q/K 范数保护的固定偏移 | 4.670 | 1.843 | 6.522 |
| 按 tile 回退、验证页表与 V 预取 | **4.309** | **1.842** | **6.160** |

实际请求使用单板双 die、并发 1、固定生成轨迹和 vLLM FULL_DECODE_ONLY。每轮每个 die 重放 127 次 Decode 图。完整 Prefill trace 中，24K 和 32K 两段的 Attention 主核双 die 均值分别由 870 和 1,218 ms 降至 695 和 971 ms。正式 Prefill 净省 413 ms。

固定偏移版做图消融时，完整路径为 22.450 ms，仅保留 QK、定标和指数的路径为 8.922 ms。消融版本的寄存器从 225 降至 175，差值包含布局和指令调度变化。后续优先检查 P 到 PV 矩阵乘的布局转换和 V 供数。INT8 PV 的 Q512 全宽为 31.350 ms，有 72 个 spill。改用两段 D64 后为 36.529 ms。Q256、16 warp 消除 spill 后为 39.963 ms，说明去掉溢出本身不足以兑现当前 INT8 PV 路径的收益。

天垓报告根目录为 /data1/flagos-qwen3-tiangai150/reports。已验证的候选源码在 t150-prefill-tile-preload-GRwlVn/source。两个单算子报告在 t150-prefill-tile-preload-grwlvn-check-{0,1}。整模数据在 t150-prefill-tile-preload-grwlvn-e2e，对照在 t150-prefill-fixed-guard-juo0uh-e2e-online16。消融在 t150-prefill-fixed-phase-cost-lpi0zn-measure-v2。样本 JSON 记录请求配置、两 die 的重放次数与回退计数。

Q256×K128 单级为 20.810 ms。相同 tile 的两级流水为 50.080 ms，共享内存由 32 KiB 增至约 96.5 KiB。增加到 16 warp 的单级路径为 27.239 ms。Q512 手工跨页保留下一页 K 为 101.883 ms。上述对照均通过同精度检查，现有 Q512×K128 路径的 20.620 ms 为本轮最佳。

## 2026-12-04 · 32K Prefill 的 PV 定标、布局和流水复测

仍采用 8,192 个新 query、32,768 个总 KV token、128-token 物理页及乱序页表。计时从投影 QKV 到结果，含定标、写页和 KV 准备。15 个配置均通过各自 PyTorch 同精度抽样对拍，并逐元素核对图重放输出。厂商 FP16 在这些配置的对照中为 25.714–25.716 ms。

| 改动 | 测得时延（ms） | 编译资源与观察 |
| --- | ---: | --- |
| INT8 PV，整段共用 P 尺度，127 个非零级别，Q256 | 25.697 | 213 个寄存器，无 spill。P 仍从共享内存装入 PV 点积。 |
| INT8 PV，255 个非零级别，Q256 | 37.022 | P 使用有符号码，归一化前按 V 的前缀和补偿零点。256 个寄存器，6 个 spill。 |
| QK 和 PV 同时转置，直接按转置布局载入 V，Q512 | 25.134 | 128 KiB 共享内存，68 个 spill。 |
| Q128×K128，4 warp，一级与两级流水 | 20.900 / 99.076 | 两组均无 spill。共享内存由 32 KiB 增至约 96.5 KiB。8 warp 的两级版本为 66.387 ms。 |
| Q512×K64，16 warp，一级与两级流水 | 21.812 / 26.501 | 两组均为 64 KiB 共享内存，无 spill。 |
| Q256×K64，8 warp，一级与两级流水 | 22.112 / 27.374 | 共享内存由 32 KiB 增至约 48.3 KiB，无 spill。 |

INT8 PV 用首、中、尾三个可见 K 页估计每行的整段 P 尺度，暂存 V 采用逐 KV 头尺度，内循环直接延续 INT32 累加。固定尺度版本去掉了逐页重新定标和位移。K64 版本将每个物理页分成两个片上操作数，仍使用原有页表。Q512×K64 的两级流水在共享内存用量相同且无 spill 的情况下，比单级多用 4.688 ms。

最快的已验证配置仍为 Q512×K128 的 BF16 PV，共 20.620 ms、1.247×，全量同精度相对 L2 为 0.00529%。与 1.5× 门槛差 3.477 ms。该配置已取得 1.842 s 的 32K 图模式 Decode 六轮中位数。本节新增候选的证据范围是单算子。

服务器原始图重放报告见 `reports/t150-static-pv-wzap5e-*`、`reports/t150-joint-layout-kulbat-*`、`reports/t150-q128-kv-pipeline-xxmzmq-*` 和 `reports/t150-k64-kv-pipeline-tdxhsv-*`。每个报告包含设置、误差、编译资源和设备计时。本地汇总见 `.artifacts/reports/tiangai150-prefill-32k-20261204/pv-layout-iterations.json`。

## 2026-12-04 · 32K Prefill 的 V 供数与两段 KV 归并

单算子仍使用 8,192 个新 query、32,768 个总 KV token 和乱序物理页。21 个配置均通过各自同精度 PyTorch 的抽样对拍，图重放输出与已对拍的输出逐元素一致。V 地址复用对照采用周期性合成 V，其余对照采用非重复合成 V。

| 对照 | 图重放中位数（ms） | 观测 |
| --- | ---: | --- |
| 同一组 V 数据使用 256 个地址或复用一个地址 | 20.678 / 20.568 | 两组使用同一份生成代码，V 地址掩码在运行时读取。 |
| V 只载入一次并跨页保留 | 31.139 | 寄存器增至 256，产生 103 个 spill。 |
| BF16 V 暂存与 INT8 V 暂存后在主核恢复 BF16 | 20.619 / 23.046 | 两种路径按相同尺度恢复同一组 BF16 操作数。寄存器由 207 增至 224。 |
| 每页规约分母与保留八组部分和后统一规约 | 20.618 / 20.929 | 整个 LLVM IR 中包含 shuffle 的行数从 229 减至 205。该统计为静态指令位置数量。 |
| 相邻页的早载入或晚载入，Q512×K64 | 27.355 / 25.769 | 同场未错开页的 K64 主核为 21.814 ms。两种错开方式均无 spill。 |
| BF16 PV 固定偏移与 FP16 PV 固定偏移 | 20.618 / 20.619 | FP16 版用 `exp2(score - 4)`。Q/K 幅值放大 12 倍后，256 个 tile 全部在线回退，完整时延 25.763 ms。 |
| 两段 KV 同次发射，原归并与 32 行归并 | 21.623 / 21.531 | 归并单独图重放由 0.365 降到 0.320 ms。两个对应输入就绪主核分别为 20.828 和 20.819 ms。 |

两段 KV 并行处理时，固定偏移使两段分子和分母可直接相加。32 行归并把归并核的寄存器从 203 降到 39。主核和归并的独立图数据用于定位耗时，完整时延以包含定标、写页和准备的图为准。

用于整模的已验证版本仍是 20.620 ms、1.247× 的 Q512×K128 配置。该版本的完整同精度相对 L2 为 0.00529%，已测整模 Decode 六轮中位数为 1.842 s。当前单算子离 1.5× 仍差 3.477 ms。

原始报告分别位于 `reports/t150-v-feed-nwnuqb-*`、`reports/t150-denom-partials-n84ug0-*`、`reports/t150-v-stagger-l2gahh-*`、`reports/t150-fixed-pv-fp16-l12bl7-*`、`reports/t150-fixed-kv-split-b5ughe-*` 和 `reports/t150-split-merge-yoapwz-*`。本地汇总见 `.artifacts/reports/tiangai150-prefill-32k-20261204/feed-and-split-iterations.json`。

## 2026-12-04 · INT8 PV 的 P 布局、定标与时间分解

对照使用 8,192 个新 query、32,768 个总 KV token、乱序 128-token 物理页，CUDA 图重放包含 Q/K/V 定标、KV 写页及暂存。厂商 FP16 在本组对照中约为 25.715 ms。

QK 累加布局到 INT8 PV 输入布局需要两次寄存器与 lane 位交换。将转换拆成两次 shuffle 后，Q256 共享内存由 48 KiB 降到 32 KiB，耗时 26.568 ms。另一种实现让 PV 在页循环中使用重新编号的查询行。若在循环末重排整个 INT32 累加器，Q512 需要 256 KiB 共享内存，超过 128 KiB 限额。按原查询行号写结果并只重排分母后，Q256 和 Q512 分别为 25.543 和 25.391 ms。

| 改动 | 图重放中位数（ms） | 同场观察 |
| --- | ---: | --- |
| P 的舍入结果复用同一次 INT32 转换 | 22.728（Q256） / 22.779（Q512） | P 和分母共用同一份码值。去掉单独的 floor 以及 FP32 到 INT8 的重复转换。 |
| 每次循环处理 K128 或 K256，Q256 | 22.721 / 29.690 | P 定标仍按 128-token 物理页抽样。两组无 spill。 |
| 融合 QK 定标与 P 的偏移，Q512 | 22.115 | 抽样输出与使用原定标方式的静态 P 参考一致。 |
| 定点多项式或查表生成 P，Q512 | 46.833 / 176.642 | 两组通过各自同实现抽样对拍。相对于原静态 P 的相对 L2 为 1.475% / 0.603%。出现 60 / 39 个 spill。 |
| 融合定标后将 V 加载提前，Q512 | 22.879 | 输出与融合定标版一致，218 个寄存器，无 spill。 |
| 暂存 K 时按物理页和 KV head 统一尺度，Q512 | 22.118（BF16 PV） / 21.267（INT8 PV） | 同实现抽样相对 L2 分别为 0.00445% 和 0。 |
| 用简化整数码生成 P 的消融，Q512 | 12.559 | 保留 INT8 QK、PV、因果遮罩和分母累加，省去 P 的真实定标、锚点估计和指数。该行仅用于定位。 |

用原生事件节点记录完整图内的暂存与主核边界。采用页尺度后，BF16 PV 的暂存由 0.113 升至 0.131 ms，主核和保护逻辑由 20.316 升至 21.793 ms。INT8 PV 的暂存由 0.101 升至 0.115 ms，主核和保护逻辑由 21.752 降至 20.890 ms。页尺度的主要差异发生在主核，P 数值变换仍有可测的优化空间。

已完整验证的最快版本仍为 Q512×K128、BF16 PV 的 20.620 ms、1.247×。该版本的同实现全量相对 L2 为 0.00529%，六轮正式请求的 Decode 中位数为 1.842 s。本节新增候选采用单算子图重放及分段诊断，1.5× 的 17.143 ms 门槛尚差 3.477 ms。

各配置的原始报告路径、11 次分段重放样本和数值检查见 `.artifacts/reports/tiangai150-prefill-32k-20261204/p-operand-iterations.json`。复现实验的暂存脚本位于同级的 `p-operand/` 目录。

## 2026-12-04 · INT8 PV 最近舍入版验收

天垓 150 使用 Q512×K128。K 在 Prefill 暂存时按 128-token 页和 KV head 定标，V 在暂存时按 KV head 定标，QK 和 PV 使用 INT8 矩阵乘并以 INT32 累加。把 P 的 127 倍定标合入指数输入，使用 `llvm.nvvm.f2i.rn` 直接生成最近舍入的整数码值，PV 和分母共享这份码值。同场只更换取整写法，`+0.5` 后截断的版本是 21.278 ms，内建最近舍入版是 14.544 ms。

以下记录采用乱序物理页，从投影后的 QKV 开始计时，包含定标、写页、暂存和输出归一化。单算子通过 CUDA 图重放计时，对拍范围为完整输出。

| 8,192 个新 query | 厂商 FP16（ms） | INT8 PV（ms） | 加速比 | 同精度相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| 32K 总 KV | 25.717 | 14.542 | **1.768×** | **0.00501%** |
| 24K 总 KV | 18.538 | 10.532 | 1.760× | 0.00509% |
| 32K 总 KV，Q/K 幅值放大 12 倍 | 25.716 | 14.553 | 1.767× | 0.00864% |

压力用例中，INT8 PV 相对使用同一页级 K 的 FP16 PV 浮点参考，抽样相对 L2 为 95.43%。统计取 3 个查询位置各 2 个头。全量同精度对拍使用独立的 PyTorch 页内 K 定标、逐 KV head V 定标、P 编码和 INT32 累加参考。

同种子 CPU 复算中，压力样本仅截顶 P 的相对 L2 为 95.44%，仅把 V 改为逐 KV head 定标为 1.14%。使用所有可见 key 的真实最大分数作为 P 锚点，保留 INT8 P/V，六行的相对 L2 降至 1.16%。分行结果和复算脚本位于天垓报告目录 `t150-p-pressure-decomposition-VAGIqo/`。

### vLLM 整模验收

Qwen3-30B-A3B-Instruct-2507 使用同一块天垓 150 双 die，TP=2，32K 输入、128 输出，并发 1，固定生成轨迹，四个 8K Prefill 分块和 FULL_DECODE_ONLY。自研两组各预热两轮、正式计时六轮。INT8 PV 路径通过 `FLAGOS_T150_PREFILL_I8PV=1` 启用。每个 die 确认 24K、32K 两个段各触发 48 层，且每轮各重放 127 次 Decode 图。

| 配置 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 厂商 BF16，同口径存档 | 5.869 | 2.871 | 8.749 |
| 自研 W8A8，BF16 PV，本轮对照 | 4.309 | 1.837 | 6.156 |
| 自研 W8A8，长段 INT8 PV | **3.810** | **1.847** | **5.667** |

相对本轮自研对照，Prefill 缩短 499.0 ms，Decode 增加 10.0 ms（0.545%），全请求缩短 488.9 ms。相对同口径厂商 BF16，全请求和 Decode 分别为 **1.544×** 和 **1.554×**。

三组单算子报告、两组正式请求、分 die 调用计数及源码 SHA-256 已保存在 `.artifacts/reports/tiangai150-prefill-32k-20261204/i8pv-acceptance.json`。同目录的 `i8pv-runtime.patch` 以 `t150-prefill-tile-preload-GRwlVn/source` 保留版本为基准，已执行补丁适用性检查。测得的整模源码位于天垓报告目录 `t150-i8pv-vllm-w2NQD7/source`。独立算子验证与整模接入的七个核心函数经 AST 核对一致。

## 2026-12-04 · 全行最大值与逐页在线 Softmax

天垓 150 单 die，8K 新 query、32K 总 KV，乱序 128-token 物理页。主对照使用 Q512×K128。CUDA 图重放从投影后的 QKV 开始，包含定标、KV 写页、暂存和输出归一化。每组预热 5 次，计时 17 次，表中为中位数。压力输入将同一用例的 Q 和 K 各放大 12 倍，V 保持原值。

| 路径 | 普通时延（ms） | 相对厂商 FP16 | 普通全量 L2 | 压力时延（ms） | 压力全量 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 抽样最大值，INT8 PV | 14.551 | 1.767× | 9.442% | 14.547 | 96.852% |
| 全行最大值，两遍 QK，INT8 PV | 21.642 | 1.188× | 6.017% | 21.709 | 1.173% |
| 逐页在线 Softmax，INT8 PV | 30.265 | 0.850× | 1.790% | 30.274 | 1.166% |
| 按 tile 检查分母并在线回退，BF16 PV | 20.613 | 1.247× | 0.230% | 25.767 | 0.169% |

各组厂商 ixFormer FP16 约为 25.716 ms。表中的 L2 是相对使用该路径相同 Q/K 码值及尺度的稳定 PyTorch FP16 PV 参考的全输出误差。该参考的 V 保留逐 token、逐 KV head 尺度。前三行的 INT8 PV 对照使用页级 K 和逐 KV head 的 V 定标，BF16 PV 路径使用逐 token、逐头 K 定标。另用独立的 PyTorch 复现逐个候选的数值合同，四组在两种输入下的全量同实现相对 L2 均小于 0.009%，通过 1% 项目判定线。各组图重放输出与通过对拍的输出一致。

全行最大值先扫描所有因果可见的 K 页求每行最大值，第二遍 QK 用这一个锚点编码 P。真实最大值避免压力下的过早饱和。普通输入仍有较多小权重，INT8 共用一个行尺度时会把部分权重舍入为零。逐页在线版为每页单独求最大值，页内以近邻舍入编码 INT8 P，再用 FP32 把页贡献和历史累加器的分子、分母归并到同一尺度。减少普通输入小权重的舍入损失后，误差从 6.017% 降到 1.790%。压力下已有的 V 定标单因素复算为约 1.14% 的抽样 L2，剩余误差还包含 V 的定标损失。

全行最大值版把扫描独立成核并消除主核 spill 后，时延为 23.646 ms。增加到四个 KV 分区后为 23.727 ms。逐页在线版将 Q512 改为 Q256 后消除 spill，时延为 32.519 ms，同精度与浮点参考误差均与原版基本一致。页级整数移位归并为 39.476 ms、2.346%。共用运行尺度的整数归并为 27.339 ms、7.371%。把 V 的逐 token 尺度折到 P 的候选为 38.533 ms、2.081%。这些复测表明，消除 spill 或直接改用整数归并并未同时追回时延与精度。另一项 BF16 成对转换探针被当前后端的指令选择拒绝，无可用计时。

当前兼顾普通输入时延和浮点 PV 偏差的选择是 INT8 QK 配 BF16 PV。普通输入 256 个 tile 都通过分母检查并走固定偏移，压力输入 256 个 tile 全部走在线 Softmax。全行最大值与逐页在线两条新路线的结果来自单算子。已存档的 BF16 PV 整模配置全请求为 6.156 s，相对同口径厂商 BF16 为 1.421×。抽样 INT8 PV 的历史整模 1.544× 对应本节第一行的定标机制。

16 组通过对拍的图重放结果及转换探针错误记录见 `.artifacts/reports/tiangai150-prefill-32k-20261204/stable-p-iterations.json`。两条主路线和变体的暂存脚本位于同级 `p-operand/` 目录。

## 2026-12-04 · 默认逐 tile 回退与整模分阶段 profiling

天垓自研 vLLM 入口处理四个 8K 新 token 的 Prefill 块。累计 KV 为 8K、16K 时使用 INT8 QK、在线 Softmax 和 FP16 PV，累计为 24K、32K 时使用 Q512×K128 的 INT8 QK、BF16 PV。第一遍检查页表和数值范围并尝试固定偏移，再逐 tile 检查 Softmax 分母。标记的 tile 由下一次 kernel 调用执行在线 Softmax 并覆盖结果。入口已保留独立算子原有的精度选择。设置 `FLAGOS_PREFILL_RECORD_GUARD=1` 可记录每个 die 的实际回退计数。

### 正式端到端

Qwen3-30B-A3B-Instruct-2507，单板双 die TP=2，并发 1，32,768 输入、128 输出，四个 8K Prefill 块，258 个 KV 页和 `FULL_DECODE_ONLY`。关闭 profiler，预热两轮后取六轮中位数。每次请求两 die 各重放 127 次 Decode 图，固定输出轨迹一致。24K、32K 两段每次请求合计检查 49,152 个 tile，本组样本的触发数为 0。

| 配置 | Prefill（s） | Decode（s） | 全请求（s） |
| --- | ---: | ---: | ---: |
| 厂商 BF16，同口径存档 | 5.869 | 2.871 | 8.749 |
| 自研默认 BF16 PV | **4.317** | **1.846** | **6.172** |
| 加速比 | **1.360×** | **1.555×** | **1.418×** |

当前 TPOT 为 14.539 ms。按同一厂商基线，1.5× 对应全请求 5.833 s，差 339 ms。正式样本结束后另采 profiling 请求，图内模块标记和其他诊断开销独立于上表。

### Prefill 模块

两 die 分别从 PyTorch CUDA trace 计算设备忙时后取均值，共 4,317.57 ms。重叠的设备时间只计一次，若涉及多个类别则在类别间均分。各投影与专家核按每层的写页、路由、SwiGLU 和输出归并位置核对。Prefill profiling 请求墙钟为 4,377.89 ms。

| 模块 | 双 die 均值（ms） | Prefill 设备忙时占比 |
| --- | ---: | ---: |
| Attention、KV 写页及准备 | 2,446.43 | 56.66% |
| MoE Gate/Up | 249.65 | 5.78% |
| MoE Down | 258.26 | 5.98% |
| MoE SwiGLU | 41.95 | 0.97% |
| MoE 路由、搬运与归并 | 235.13 | 5.45% |
| TP 通信 | 598.88 | 13.87% |
| RMSNorm 与 RoPE | 336.24 | 7.79% |
| QKV 投影 | 67.72 | 1.57% |
| O 投影及准备 | 78.86 | 1.83% |
| 其余 | 4.46 | 0.10% |

单看 Attention 主核，8K、16K、24K、32K 四段分别为 182.20、526.92、694.77、970.85 ms，后两段占主核时间 70.14%。量化、暂存和写页计入 Attention 模块总时延。

### Decode 图内与图外

原生设备 trace 的请求 Decode 为 1,915.79 ms。两 die 各记录 127 次图重放。以下设备时间先逐 die 去重，再取均值。

| 时段 | 时间（ms） | Trace Decode 占比 |
| --- | ---: | ---: |
| CUDA Graph 设备执行 | 1,613.16 | 84.20% |
| 图外 GPU kernel 与传输 | 90.31 | 4.71% |
| 其余墙钟时间 | 212.32 | 11.08% |

同一 trace 请求中，CPU `schedule` 直接计时 5.51 ms，`update_from_output` 为 3.10 ms，合计 8.61 ms，占 Decode 墙钟 0.45%。两项 CPU 时间可以与设备工作重叠。212.32 ms 是按设备忙时求出的剩余墙钟时间。

对另一个请求在实际 CUDA Graph 插入原生边界事件，覆盖第 1、19、37、55、73、91、109、127 步，每步在双 die 各取一份样本。平均标记图时延为 13.948 ms/步，常规设备 trace 的未插标记图时延为 12.702 ms/步。下表用各模块占标记图的份额描述图内分布。

| 模块 | 标记图每步（ms） | Decode 图内占比 |
| --- | ---: | ---: |
| Attention 与 KV | 4.310 | 30.90% |
| MoE | 4.035 | 28.93% |
| RoPE | 2.017 | 14.46% |
| RMSNorm | 1.105 | 7.92% |
| QKV 投影 | 0.625 | 4.48% |
| O 投影 | 0.670 | 4.81% |
| TP 通信 | 1.167 | 8.37% |
| 其余 | 0.019 | 0.13% |

### 默认源码复验

与本地 kernel 文件同一 SHA-256 的整理版在普通和压力输入分别为 20.620、25.753 ms，完整 PyTorch 同实现相对 L2 为 0.00529%、0.00259%。256 个 tile 的回退数分别为 0、256。整理版又实际完成两轮关闭 profiler 的正式请求，Prefill 4.311 s、Decode 1.844 s、全请求 6.167 s，两 die 每轮各重放 127 次图。

六轮正式数据、两个 die 的 Prefill 分组、Decode 图内事件和调度时间，以及默认源码复验记录位于 `.artifacts/reports/tiangai150-guarded-profile-32k-20261204/profile-data.json`。计算脚本见同目录的 `analyze_profile.py`。服务器的原始文件位于 `reports/t150-guarded-profile-rsowf2-e2e/prefill-rank{0,1}.json`、`reports/t150-guarded-profile-rsowf2-ixsys/decode.sqlite` 和 `reports/t150-guarded-profile-rsowf2-native/requests.json`。

## 2026-12-04 · 24K、32K Attention 回退归因

在同一板的两个 die 上对照默认 BF16 PV 和抽样锚点 INT8 PV。使用相同 vLLM 配置、32K 输入、128 输出、TP=2、并发 1 及 `FULL_DECODE_ONLY`。每组预热一轮、正式计时两轮，再独立采集一条 Prefill trace。两组每次请求的两个 die 均各重放 127 次 Decode 图。正式计时的 Prefill 分别为 4.31691 和 3.80982 s，全请求分别为 6.17130 和 5.67177 s。

| 两 die 平均 GPU 活动 | INT8 PV（ms） | BF16 PV（ms） | 差额（ms） |
| --- | ---: | ---: | ---: |
| 24K 段，48 层 Attention 主核 | 489.57 | 694.37 | +204.79 |
| 32K 段，48 层 Attention 主核 | 680.40 | 970.69 | +290.30 |
| 两段写页、定标、暂存和保护等核外活动 | 37.31 | 47.21 | +9.90 |

主核差额合计 495.09 ms，按 96 层调用平均为 5.16 ms/次。加入核外差额约为 504.99 ms，对应正式请求的 507.09 ms Prefill 差额。8K、16K 两段主核累计差额低于 0.1 ms。BF16 PV 的 tile 回退数为 0，两段的空回退启动合计 0.88 ms。

### 固定 P、V 码值的 PV 精度对照

保留抽样 INT8 PV 的 QK、因果遮罩、尺度、最近舍入和分母，复用同一份 P 码与 V 码。对照把 V 码在暂存时转成 BF16，把 P 码在 PV 前转成 BF16，使用 BF16 乘法和 FP32 累加，输出处仍使用同一份 V 尺度。两组与各自的 PyTorch 同实现参考完整对拍通过，同一形状的两臂输出逐元素一致。计时从投影后的 QKV 开始，含定标、写页、暂存和输出的图重放。

| 8K 新 query | 保留 INT8 PV（ms） | 相同码值用 BF16 PV（ms） | 差额（ms） |
| --- | ---: | ---: | ---: |
| 24K 总 KV | 10.531 | 18.502 | +7.971 |
| 32K 总 KV | 14.543 | 25.717 | +11.174 |

该对照测到的是 PV 相关供数、格式转换、计算和融合调度的联合代价。实际默认 BF16 PV 在同形状分别为 14.866、20.616 ms，使用原有的浮点 P、V 准备及早发射 V 加载。生成的原版循环中每页 QK 两组均为 64 条 INT8 矩阵乘指令，PV 分别为 64 条 INT8 和 128 条 BF16 矩阵乘指令。

块内时钟标记同时受指令调度和异步供数影响，记录供诊断。仅保留 QK 或 QK 与 P 的校验和消融改变了寄存器与布局，BF16 的 QK + P 候选出现 40 个 spill，超过完整主核时延。可用于归因的量是同场整模 trace 的主核净差和固定 P、V 码值对照的 PV 路径净差。

成对 trace、每层时延、块内计数、校验和消融和固定码值对照见 `.artifacts/reports/tiangai150-attention-breakdown-20261204/attention-breakdown.json`。服务器原始记录位于 `reports/t150-attn-split-vU6SAe/` 和相应的 `t150-attn-split-vu6sae-*` 目录。

## 2026-12-04 · INT8 PV 的 P 页组定标实验

### 真实激活上的 P 量化误差

在天垓 150 单板双 die 上运行 Qwen3-30B-A3B-Instruct-2507，vLLM 使用 TP=2 和 `FULL_DECODE_ONLY`，请求为固定 32K token 输入、128 token 输出。对 24K、32K 总 KV 两段各抽取 7 层、每层 9 个查询位置及两 die 的所有查询头，共 4,032 个查询头行。采集时固定原快版的 INT8 Q、按 128-token 物理页定标的 INT8 K 和按 KV 头定标的 INT8 V。离线对照复用同一份 QK 分数、V 码值及尺度，以浮点 P 计算的输出为参考。各页组按本组分数最大值生成 0–127 的码值，按组尺度归并 PV 分子和 Softmax 分母。

| P 尺度 | 两段合并相对 L2 | 32K 段相对 L2 | 两段逐行相对 L2 P99 | 被映射到 0 的概率质量，逐行均值 |
| --- | ---: | ---: | ---: | ---: |
| 原快版，抽样锚点整行定标 | 20.112% | 21.024% | 136.656% | 37.566% |
| 真实最大值整行定标 | 14.236% | 15.099% | 122.880% | 32.427% |
| 1 页一尺度 | 0.510% | 0.558% | 4.062% | 1.045% |
| 2 页一尺度 | 0.813% | 0.894% | 6.410% | 1.793% |
| 4 页一尺度 | 1.161% | 1.255% | 10.106% | 2.938% |

原抽样锚点在 654 行出现至少一个饱和码。取真实最大值消除了饱和，整行共用 127 级量化仍会把许多小权重舍入为零。两页组在 32K 段把舍入为零的概率质量从真实行最大值的 34.489% 降到 1.808%，该段逐行误差 P99 为 6.413%。这些数值反映固定请求采样下改变量化 P 引起的输出变化。项目的同实现正确性另行对拍。

### 32K 分页 Attention 图计时

在同一设备用合成输入测 8K 新 query、32K 总 KV、128-token 物理页。计时从投影后的 QKV 就绪到 Attention 输出，覆盖定标、KV 写页和暂存。每组执行 5 次预热、17 次计时，分别重放厂商 FP16 和 INT8 PV 的设备图。厂商基线为 25.714–25.718 ms。所有低比特路径保留 INT8 QK 和 INT8 PV，矩阵乘均采用 INT32 累加，图重放输出与校验输出一致。

| 实现 | Q × K 物理分块 | 时延（ms） | 主核寄存器数 | 主核 spill 数 | PyTorch 同实现全量相对 L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原快版，抽样锚点 | 512 × 128 | 14.542 | 217 | 0 | 0.00501% |
| 1 页组，单遍 | 512 × 128 | 30.924 | 256 | 14 | 0.00482% |
| 2 页组，宽 K 单遍 | 256 × 256 | 99.511 | 256 | 64 | 0.00492% |
| 4 页组，宽 K 单遍 | 128 × 512 | 257.416 | 256 | 403 | 0.00497% |
| 2 页组，K128 两遍 | 256 × 128 | 37.388 | 182 | 0 | 0.00492% |
| 4 页组，K128 两遍 | 256 × 128 | 34.567 | 182 | 0 | 0.00497% |

K128 两遍实现先逐页计算 QK 取得共享峰值，再逐页生成 INT8 P 并做 INT8 PV，组末一次性归并分子和分母。两组均消除了宽 K 方案的 spill，第二遍 QK 和组间归并仍在计时范围内。最快的局部尺度实现耗时为厂商 FP16 的 1.20 倍。两页组复现了精度收益，最快的两页实现耗时为厂商 FP16 的 1.45 倍。本轮候选停留在单算子对照，整模运行用于采集原快版激活。

本地汇总、采样分析和实验生成脚本位于 `.artifacts/reports/tiangai150-real-p-groups-20261204/`。其中 `real-p-analysis.json` 含逐层、逐段统计，`graph-results.json` 含完整计时和校验配置。服务器记录位于 `reports/t150-real-p-group-6DDU8V/` 及同批次 `reports/t150-real-p-group-6ddu8v-*` 目录。

## 2026-12-04 · INT8 PV 的备选编码与厂商浮点回退

### 真实激活的精度筛选

继续使用天垓 150 单板双 die、Qwen3-30B-A3B-Instruct-2507 的 32K 输入和 128 输出轨迹。两次采集的输入和输出哈希一致，重叠编码配置的误差统计逐项相等。两段共 4,032 个查询头行，32K 段为 2,016 行。在相同的 INT8 Q/K/V、QK 分数及尺度下，对照浮点 P 的输出。共比较 33 个编码设置，包括已测的页组基线。

| 32K 段的代表设置 | P-only 相对 L2 | 逐行相对 L2 P99 |
| --- | ---: | ---: |
| 抽样锚点，127 级整行最近舍入 | 21.024% | 137.780% |
| 真实行最大值，127 级确定性扰动舍入 | 3.864% | 30.222% |
| 真实行最大值，255 级确定性扰动舍入 | 2.504% | 20.848% |
| 128 键页内累计质量舍入 | 4.135% | 42.304% |
| 页内平均 V 补偿舍入质量 | 5.134% | 37.462% |
| 对 16 个高分键精确补偿，压低其余权重的锚点 | 3.614% | 47.308% |
| 1 页局部真峰值 | 0.558% | 4.048% |
| 2 页局部真峰值 | 0.894% | 6.413% |
| 真实行最大值，高低位 INT8 残差 | 1.458% | 21.034% |
| 真实行最大值，高低位 INT8 残差加确定性扰动舍入 | 0.132% | 1.318% |
| 9 页探针加 2 bit 裕量，高低位 INT8 残差加确定性扰动舍入 | 1.046% | 47.884% |

高低位方案先生成 0–16,319 的权重码，以 radix 128 分解成高位码与有符号低位残差，后者落在 −64 到 63。两路各用一次 INT8 PV、INT32 累加，分母对完整码值求和。扰动随逻辑 key 位置确定，减少长尾权重一致向零舍入造成的偏差。9 页探针加 2 bit 裕量的方案仍有 184 行发生饱和。单点舍入、累计质量舍入、均值补偿和稀疏修正主要用于筛精度，记录保留了各自未入选的变体。

### INT8 PV 单算子图计时

设备图对照为 8K 新 query、32K 总 KV，覆盖 Q/K/V 定标、KV 写页、暂存和 Attention 输出。同场厂商 FP16 为 25.714–25.717 ms。表中所有成功版本均完成 PyTorch 同精度、同实现的全量输出对拍，相对 L2 在 0.0043%–0.0051%，图重放与验证输出一致。整段主核的 LLVM 均为 `i32x4.i8x8` 矩阵指令。分段版本从原实验容器的编译缓存中复核前缀和尾部主核，归并核单独执行。

| INT8 PV 坐标与定标 | 时延（ms） | 主核 spill |
| --- | ---: | ---: |
| 原快版，抽样锚点，Q512×K128 | 14.542 | 0 |
| 逐页在线，只计算一次尺度比指数，Q512×K128 | 31.448 | 14 |
| 逐页在线，Q256×K128，分 2 段归并 | 33.573 | 0 |
| 逐页在线，Q256×K128，分 4 段归并 | 33.995 | 0 |
| 两页同一真峰值，Q128×K256 | 189.057 | 64 |
| 整行真峰值，高低位残差，Q256×K128 | 36.182 | 0 |
| 整行真峰值，高低位残差加扰动，Q256×K128 | 38.244 | 0 |
| 9 页探针，高低位残差加扰动，Q256×K128 | 29.104 | 0 |

真实峰值的残差方案达到本轮最低 P-only 误差。该实现增加了 QK 扫描和 PV 点积，实测耗时为厂商 FP16 的 1.49 倍。9 页探针消除了整行 QK 扫描，合成单测仍比厂商慢，真实激活尾部误差也更高。Q512×K128 的 32-warp 配置请求 2,048 线程，设备上限为 1,024，启动拒绝。回到设备允许的 16 warp 后已提交补充测试。

### 厂商浮点回退的整模对照

在 W8A8 模型中，把 24K 和 32K 两段交给 ixFormer 的完整浮点 Prefill Attention。用原页表将 INT8 KV 反量化到临时连续页，保留低比特 Cache 供 Decode 使用。同形状单算子图中，24K 的原生 FP16 文档口径和保留 INT8 页的厂商调用分别为 18.535、18.609 ms，32K 分别为 25.713、25.820 ms。临时页与 PyTorch 反量化参考逐元素一致。Attention 输出与厂商直接消费 PyTorch 临时页的输出也逐元素一致，抽样 PyTorch 浮点参考相对 L2 低于 0.030%。

整模以同一 32K 输入、128 输出在单板双 die、TP=2 的 `FULL_DECODE_ONLY` 下预热一轮并计时两轮。厂商回退在两个 die 各覆盖 24K 和 32K 两段的 48 层。两条 W8A8 路径都使用现有特化 Decode。

| Qwen3-30B 配置 | Prefill（s） | Decode（s） | 全请求（s） | 相对存档原版 BF16 |
| --- | ---: | ---: | ---: | ---: |
| 原版 BF16，ixFormer Attention 与 MoE，存档 | 5.869 | 2.871 | 8.749 | 1.000× |
| W8A8，长 Prefill 自研 INT8 QK + BF16 PV | 4.311 | 1.848 | 6.167 | 1.419× |
| W8A8，长 Prefill 改用厂商浮点 Attention | 4.672 | 1.836 | 6.516 | 1.343× |

两条 W8A8 路径同场差 0.349 s，主要在 Prefill。当前 32K 路线采用自研 INT8 QK + BF16 PV。厂商浮点回退保留为实验开关供比较，残差扰动方案保留为 INT8 PV 精度对照。

本机到堡垒机的 SSH 在握手阶段超时，原版 BF16 复跑和补充的 Q512×K128（16 warp）两个结果待取回。表格的 1.419× 和 1.343× 因此使用已完成的同口径 BF16 存档，两条 W8A8 的时延来自本轮同场实验。真实激活只覆盖固定测试轨迹，P-only 误差用于量化诊断。

本地 `real-p-options.json`、`performance-summary.json` 和复现实验脚本位于 `.artifacts/reports/tiangai150-pv-options-20261204/`。服务器原始数据位于 `reports/t150-pv-options-3PnU2F/` 以及同批次 `reports/t150-pv-options-3pnu2f-*`。
