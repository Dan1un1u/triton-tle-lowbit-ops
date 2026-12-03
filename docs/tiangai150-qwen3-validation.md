# 天垓 150 Qwen3-30B 迁移验证

2026-12-02 至 12-03。验证对象为 Qwen3-30B-A3B-Instruct-2507。整模请求固定 32,768 输入、128 输出，并发 1。整模使用同一张板的两个逻辑设备，单算子使用该板的逻辑设备 0。

## 跨芯片端到端口径

正式对照沿用 910C 的 vLLM `FULL_DECODE_ONLY`。Prefill 按 8,192 token 分块，Decode 捕获 batch size 1，KV 页长 128，单板双 die TP=2，关闭前缀缓存和 profiler。复用 910C 的固定输入及 128 个输出 token 轨迹。厂商基线各做两轮预热和十二轮计时。Prefill 从请求被调度计到首 token，Decode 从首 token 计到末 token，全请求采用 `LLM.generate` 的墙钟时间。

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
