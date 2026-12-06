# 低比特 Attention 与 log2 Softmax

`low_bit_attention` 接收 `[batch, heads, tokens, head_dim]` 的量化 Q、K、V。`quantize_rows` 对最后一维做对称量化，INT4 以低位在前的方式把两个有符号值打包进一个字节。Q/K/V 各有一份逐行 FP32 scale，输入应是有限值。

Attention 对 QK 执行 INT8 点积和 INT32 累加，合入 Q/K scale 后按块做在线 Softmax。默认 PV 也执行 INT8 点积和 INT32 累加。每个 KV 块先把 V scale 合入概率，再用零点 −128 将非负权重映射到完整的 INT8 范围，在 INT32 累加结果中校正零点。`block_keys` 同时是这一量化分组的长度。同精度参考应使用相同的 `block_keys`。打包 INT4 在 kernel 内展开为 INT8 参与点积。

分页接口的 `reuse_value_sums=True` 可为每个逻辑 KV tile 先计算一次 V 码值的 INT32 和。后续 query tile 共用这个和来校正 PV 的零点，保持原有量化规则。基准测试用 `--reuse-value-sums` 比较这条路径，计时包含求和 kernel。

支持 GQA、因果与非因果计算。因果 query 默认从 `keys - queries` 开始，`query_start` 可显式指定块的位置。单 token GQA decode 把共享 KV 的 Q 头放在同一个 tile 中。长 KV 可通过 `keys_per_split` 并行计算，再合并各分段的最大值、分母和分子。

`low_bit_softmax` 接收低比特 logits，融合反量化、指数和归一化，计算标准 Softmax。`log2_softmax` 在行最大值处对齐后把相对距离舍入为整数指数，以二的幂作为权重。`legacy_exp15=True` 保留指数 15 的饱和边界。两种实现支持 32K 行，可用 `lengths` 指定各行的有效前缀。

`log2_softmax(..., nr64=True)` 迁移了 `htp-research` 提交 `064cd2d24d7c0d86c87647661ce5fbdca0bd7277` 中 `runtime/qwen3/src/dsp/attention_u8_core.c` 的 NR64 归一化。输入仍采用当前的逐行 scale。指数饱和到 15 后，分块累加整数权重，用 64 项中点查表与一次 Q30 Newton–Raphson 更新计算倒数，按旧规则舍入成 UINT8 概率，再乘以 `1/255` 返回所选输出 dtype。`verify --operator softmax --nr64` 对照独立 PyTorch 实现，并逐码核对舍入后的 UINT8 概率。

昇腾上，32K 列、无掩码的 INT8 NR64 路径在输出为对齐的 FP16 时，由同一个 Triton 程序完成整行的统计和归一化。

`log2_softmax(..., tiled=True)` 可用 2048 列分块处理长行。先合并各块的最大码值，再以整行最大值计算各块舍入后的权重和，最后归一化。此顺序保留原有舍入和饱和规则。`verify --operator softmax --log2-tiled` 覆盖普通与指数 15 饱和两种规则。

标准 Softmax 在行宽超过后端单块上限时，先并行计算每块的最大值与指数和，再按行最大值汇合各块并写回归一化结果。昇腾路径的块宽为 2048，因此 32K 的一行可拆为 16 块。

昇腾的 Softmax 和 Attention 写回按 64 字节对齐各行，必要时用临时缓冲区写回原形状。打包 INT4 Attention 在昇腾直接按半字节解码，CUDA 使用交错展开。两条路径读取相同的 INT4 码值和尺度。

融合 Attention 的 `log2=True` 先把绝对分数对齐到整数 log2 网格，再做分块归一化。这样在线更新行最大值时，各块可以使用同一个幂次比例重标定。独立 Softmax 的相对距离舍入与这个模式各有对应的 PyTorch 参考。

## 分页 KV

`allocate_paged_kv` 创建 `[pages, page_size, kv_heads, storage_width]` 的 K/V 数据和同布局的逐行 scale。`write_paged_kv` 直接量化并写入 `slot_mapping` 指定的物理位置，支持 QKV 投影切出的非连续头视图。负 slot 跳过写入。调用方负责分配不同的物理 slot，并在同一执行流安排写入和读取。

`quantize_qkv_to_paged` 在一次发射中完成 Q/K/V 逐行量化，返回量化 Q 并写入 K/V 物理页。vLLM 传入本步 K/V 时使用这个入口，只读历史缓存时单独量化 Q。

`low_bit_paged_attention` 接收 `[total_query_tokens, query_heads, head_dim]` 的 Q 和设备端 `block_table`、`seq_lens`、`query_start_loc`。`query_start_loc` 从零开始，是每个请求当前 query 数的累加值，最后一个值为总 query 数。每个请求的 query 对应其当前序列的尾部，历史 KV 从页表定位。工作负载可以包含不同的上下文长度、分块 prefill 和单步 GQA decode。若填充请求有 query 行而 KV 长度为零，对应输出行写零。

昇腾的 INT8 Q64×K128 长 prefill 在计算前把每页 K/V 的 scale 按 KV 头整理成连续张量。该步骤沿用已有页表和 KV 缓存格式，开销计入算子基准。

vLLM 继续管理页面的分配和生命周期。低比特码值及其尺度存进同一个物理页，随整页一起移动。当前桥接沿用 vLLM 的原生页分配大小。要提高缓存容量，需要按压缩后的页大小调整 vLLM 的分配。

`stage_active_kv=True` 在本次调用内按逻辑顺序暂存当前批的 KV，按原 scale 将打包 INT4 码值展开一次。Attention 可直接计算临时页的地址，仍用页表屏蔽无效页。临时 K/V 按当前批的页表上限分配，INT4 还需要一份展开后的 Q。基准测试用 `--stage-active-kv` 计入暂存和展开的开销。

```python
from quant_attention.attention import low_bit_paged_attention
from quant_attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv

k_cache, v_cache = allocate_paged_kv(pages, page_size, kv_heads, head_dim, head_dim, bits=8, device=query.device)
write_paged_kv(key, value, slot_mapping, k_cache, v_cache)
output = low_bit_paged_attention(
    quantize_token_heads(query), k_cache, v_cache, block_table, seq_lens, query_start_loc,
    max_query_len=max_query_len, max_seq_len=max_context_len,
)
```

## 接入 vLLM-Ascend

项目的 `flagos_tle_attention` 插件接入 vLLM-Ascend 0.20.2rc1 的标准 Attention 后端。它从 vLLM 读取设备端页表、序列长度、query 偏移和 slot 编号，在分块 prefill 和 decode 中量化 Q，并将 K/V 码值与逐行 scale 写入已有缓存页。vLLM 仍按原生浮点缓存大小分配物理页。

在已有 FlagTree 的 vLLM-Ascend 环境中，从仓库根目录安装插件。用 Qwen3 MoE 的本地权重启动初步验证。

```bash
python -m pip install --no-deps --no-build-isolation .
VLLM_PLUGINS=ascend,flagos_tle_attention FLAGOS_TLE_ATTENTION_BITS=8 \
  vllm serve "$model" --enforce-eager --kv-cache-dtype auto \
  --max-model-len 32896 --max-num-batched-tokens 8192 \
  --enable-chunked-prefill --no-enable-prefix-caching
```

将 `FLAGOS_TLE_ATTENTION_BITS` 设为 `4` 可验证打包 INT4。`FLAGOS_TLE_ATTENTION_LOG2=1` 启用融合 Attention 中的 log2 模式。检查服务日志中的 `FLAGOS_TLE_ATTENTION phase=prefill` 与 `FLAGOS_TLE_ATTENTION phase=decode`，分别确认两个阶段的算子调用。

对照整模 ACLGraph 时，使用 `FLAGOS_TLE_ATTENTION_ACLGRAPH=1` 与 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 启动低比特路径。decode 以页表容量和填充后的批次形状捕获，重放从 vLLM 的设备缓冲区读取页表、长度和 slot。服务日志的 `graph_capture=1` 与 vLLM-Ascend 的 `Replaying aclgraph` 分别记录算子进入捕获和服务重放。

同一模型可用 `FLAGOS_TLE_ATTENTION_PREFILL=direct|reused|staged` 对比多 token prefill 路径。`reused` 复用 V 码值和，`staged` 在此基础上按逻辑顺序暂存 KV。昇腾桥接用 16×32 的 Q/KV 分块，PyTorch 参考也按 32 个 KV token 一组量化 PV。服务日志记录实际执行的 `mode`，启动对照前可用 `verify --operator vllm-bridge --prefill-mode staged` 检查对应路径。

批次的最大 query 长度为 1 时，`FLAGOS_TLE_ATTENTION_DECODE=direct|split512` 选择单步路径。`split512` 使用 16 行 query tile，每 512 个 KV token 产生一组部分结果后合并。运行 `verify --operator vllm-bridge --decode-mode split512` 可检查该配置的缓存写入和注意力输出。

在 910C 上复现 Qwen3-30B-A3B-Instruct-2507 的 32K 输入、128 token 输出对照时，`FLAGOS_TLE_ATTENTION_ACLGRAPH=1` 配合 `FLAGOS_TLE_ATTENTION_DECODE=split512`，实测 TPOT 为 91.63 ms。原 direct 配置为 159.32 ms。启动参数使用 `FULL_DECODE_ONLY`，可从 worker 日志核对 `mode=split512 graph_capture=1` 和 `Replaying aclgraph`。

`--operator vllm-bridge` 用同形状的缓存页验证 32K 分块 prefill、页搬移和后续单步 decode。CUDA 测试还会更新输入与 slot 后重放图，验证整条量化写页、读取和 Attention 路径。请求调度和整模性能通过实际 vLLM 服务验证。

昇腾可以用 `--graph-replay` 检查这条算子路径的 ACLGraph 捕获和重放。验证会改变 query、KV 长度和写入 slot，核对新写入的 KV 码值及 scale，再检查 KV 长度为零的填充行。两请求测试在捕获后替换页表，将有效请求的 KV 长度从 1 增至 2049，核对同一个图的输出。vLLM 端到端脚本在同一执行模式下对照原始 BF16、原生 W8A8 和接入低比特 Attention 的 W8A8。

逐头 V、固定 P 的 INT8 prefill 可用 `FLAGOS_TLE_ATTENTION_VALUE_SCALES=/path/to/scales.json` 启用。文件按 TP rank 和 Attention 层名索引，每层提供与本 rank 的 KV head 数相同的正 FP32 尺度。服务启动前从代表性输入校准，每个尺度在缓存生命周期内固定。它和 `FLAGOS_TLE_ATTENTION_BITS=8`、`FLAGOS_TLE_ATTENTION_PREFILL=direct` 配合使用。

在 Ascend910_9382 上，单请求、8,192 个新 token、最多 32,768 总 KV、16 Q 头、2 KV 头、D128 和 128 token 页会进入 Q64×K128 路径。实际调度命中时，后端记录 `FLAGOS_TLE_FIXED_P_PREFILL`、query 长度和 KV 上界。其他输入使用原有调度，并读取以相同逐头尺度写入的 V 码值。独立 A/B 同时测量 INT8 PV、FP16 PV 和 log2 权重。

浮点在线 Softmax 的 INT8 PV 路径默认将同页的第 `k` 和 `k+64` 列 P 码成对写成 INT16。Cube 按 INT8 字节读回，V 以相同的页内顺序准备。K/V 缓存仍按 vLLM 的分页格式存储。

设置 `FLAGOS_TLE_ATTENTION_PREFILL_PV=fp16` 可在同一个逐头 V 配置上选择逐页在线最大值的 FP16 PV。该路径使用 INT8 QK 和 INT8 分页缓存，在 PV 乘法时将 P 和 V 码表示为 FP16。检查 `pv=fp16 log2=0 running_max=1` 可确认实际调用。配合 `split512` decode，在固定的 32K 输入、128 token 输出下首 token 为 4.31 s，端到端为 15.92 s。

设置 `FLAGOS_TLE_ATTENTION_PREFILL_PV=fp16_pair` 可在相同条件下每两页更新一次在线最大值，以 FP32 自然指数生成概率，使用一次 K256 FP16 PV。QK 仍按 Q64×K128 执行 INT8 点积。完整前缀使用 64 行 Vector 分片，因果边界接续前缀状态并使用 32 行分片。通过 worker 日志的 `pv=fp16 log2=0 running_max=1 paired_pv=1` 核对调用。

设置 `FLAGOS_TLE_ATTENTION_PREFILL_PV=bf16_carry` 可在相同的 910C 长 prefill 条件下使用 BF16 概率权重和 V 码值，在 Cube 内保留 FP32 前缀 PV 累加。前缀以零为锚点，独立 Vector 核用已写出的 FP32 分母判断各查询块能否使用该状态。分母超出范围的块通过两页 FP16 在线路径重算，因果尾部接续经检查选出的状态。可用 `pv=bf16_carry log2=0 running_max=1 paired_pv=1 carry_pv=1` 核对 vLLM 调用。公开分页入口使用 `pv_int8=False, running_max=True, paired_pv=True, carry_pv=True` 和逐头 V 尺度。

## 验证

在对应芯片的 FlagTree 环境中，从仓库根目录运行。

```bash
python -m quant_attention.verify --reference-only
python -m quant_attention.verify --device npu --output-dtype float16 --long-prefill --output correctness.json
python -m quant_attention.verify --device npu --operator paged --output-dtype bfloat16 --long-prefill
python -m quant_attention.verify --device npu --operator softmax --output-dtype float16 --nr64
python -m quant_attention.verify --device npu --operator vllm-bridge --output-dtype bfloat16
python -m quant_attention.verify --device npu --operator vllm-bridge --output-dtype bfloat16 \
  --decode-mode split512 --graph-replay --output aclgraph-correctness.json --compiler-evidence aclgraph-compiler.json

python -m quant_attention.benchmark --device npu --operator attention --bits 8 --queries 8192 --keys 32768
python -m quant_attention.benchmark --device npu --operator attention --bits 8 --queries 1 --keys 32768
python -m quant_attention.benchmark --device npu --operator attention --paged --bits 8 --queries 1 --keys 32768
python -m quant_attention.benchmark --device npu --operator attention --paged --include-kv-update --bits 8 --queries 1 --keys 32768
python -m quant_attention.benchmark --device npu --operator attention --paged --include-kv-update --reuse-value-sums --block-queries 64 --bits 8 --queries 8192 --keys 32768
python -m quant_attention.benchmark --device npu --operator attention --paged --include-kv-update --reuse-value-sums --stage-active-kv --block-queries 64 --bits 4 --queries 8192 --keys 32768 --full-reference
python -m quant_attention.benchmark --device npu --operator softmax --bits 8 --keys 32768 --rows 256
python -m quant_attention.benchmark --device npu --operator softmax --bits 8 --keys 32768 --rows 256 --log2
python -m quant_attention.benchmark --device npu --operator softmax --bits 8 --keys 32768 --rows 256 --log2 --log2-tiled
python -m quant_attention.benchmark --device npu --operator softmax --bits 8 --keys 32768 --rows 256 --log2 --nr64
```

4、8 bit 使用相同的验证入口。数值测试使用独立的 PyTorch 参考复现对应的位宽、量化分组、PV 量化和 log2 舍入与饱和规则。`||输出−参考||₂ / ||参考||₂` 要求低于 1%。

`--compiler-evidence` 单独记录目标设备、FlagTree 版本、缓存命中、降低到各阶段 IR 的耗时和生成文件的 SHA-256。如果后续设备执行或图重放失败，已完成编译的记录可用于定位。

性能测试使用相同的逻辑输入和输出形状，交替采集单流设备事件并报告中位数。Attention 的昇腾 FP16 基线为 `FusedInferAttentionScore`。默认从已准备的输入计时，任务书的算子耗时门槛用 `low_bit_over_fp16 <= 0.83` 判定。加 `--require-task-ratio` 时，未达标的测试在写入记录后返回失败状态。

性能报告中 `checked_outputs.relative_l2_below_1_percent` 判定低比特算子与同位宽、同规则 PyTorch 参考的正确性。`fp16_baseline_matches_reference` 单独校验厂商 FP16 路径的输出，确保计时对应同一组输入和算子语义。Attention 默认检查首、中、尾 query，每个 KV 组选一个 query head。Softmax 检查整张输出，昇腾 FP16 通过 `aten::_softmax.out` 调用 CANN，两条路径均预分配输出。

Attention 设 `--full-reference` 时，还按 query 分块对照同规则 PyTorch 参考，计算全部低比特输出的 `low_bit_full_relative_l2`。这个误差也须低于 1%，参考计算在计时前完成。

使用 `--graph` 在 CUDA 或 NPU 上测图重放。两条路径分别检查图输出与已对拍输出是否逐元素一致，结果写入 `checked_outputs.graph_replay_matches_verified_output`。原有的 CUDA 入口 `--cuda-graph` 仍记录 `checked_outputs.cuda_graph_matches_eager`。

三端当前分块、图模式复跑命令和单算子数据见 [同源 kernel 复测](../docs/portable-kernel-validation.md)。

## 分页 Prefill 自动调优

`--autotune --graph` 用同一组输入编译并检查多个 launch 配置。每个候选先与 PyTorch 同精度同实现参考抽样对拍，再核对图重放输出。调优器按图重放中位数排序，对最快的合格候选做全量对拍。编译失败、超出片上资源或对拍失败的候选留在报告中。时延包含配置引入的 KV 布局整理和分段归并。`--include-kv-update` 把本次 Q 定标和 KV 写页也计入。

INT8 PV 的 `--block-keys` 同时规定 P 的定标分组。每次搜索固定这个数值合同，比较 Q tile、流水深度和 KV 分段。FP16 PV 的搜索也比较 K tile。以下命令分别在两台服务器的目标容器内运行，生成各自的 BF16 输出配置。

```bash
python -m quant_attention.benchmark --device npu:0 --operator attention --paged \
  --graph --autotune --queries 8192 --keys 32768 --tune-contexts 8192 16384 24576 32768 \
  --block-queries 64 --block-keys 128 --reuse-value-sums --include-kv-update \
  --warmup 2 --repeats 9 --output ascend-prefill-tiles.json

python -m quant_attention.benchmark --device cuda:0 --operator attention --paged \
  --graph --autotune --queries 8192 --keys 32768 --tune-contexts 8192 16384 24576 32768 \
  --block-queries 128 --block-keys 64 --fp16-pv --include-kv-update \
  --warmup 2 --repeats 9 --output tiangai-prefill-tiles.json
```

启动调用通用分页 Attention 的进程前，把 `FLAGOS_TLE_PAGED_TUNING` 设为对应 JSON 在容器内的路径。进程按设备、FlagTree/PyTorch 版本、kernel 源码和输入形状匹配记录，直接使用命中的参数。形状未命中时使用调用方给出的 launch 参数。910C 上述配置对应 vLLM-Ascend 的 `FLAGOS_TLE_ATTENTION_PREFILL=reused` 路径。需要为单次调用固定参数时，可设置 `use_tuned_tile=False`。

## 计时边界

分页测试在昇腾使用相同物理页表的 FP16 `FusedInferAttentionScore` TND 接口。`--include-kv-update` 增加一组从本步投影产出的 FP16 Q/K/V 开始的计时，分别包含 TLE 量化和写页，以及 CANN 原生写页。两个计时入口共享相同的输入、页表和缓存布局。本机 CUDA 分页诊断使用 FP16 稠密 FlashAttention SDPA，在写入模式下将本步 K/V 拷入稠密缓存。

与现有 910C TP=2 的 32K 请求对照时，分块 prefill 固定 8192 个 query，KV 长度依次取 8192、16384、24576 和 32768。四次分页算子计时分别计入写页，服务的 TTFT 和 TPOT 通过 vLLM 请求单独测量。

长序列分页基准可以用 `--block-queries 128` 测较大的 query tile。此配置使用 4 warps、1 个流水级。与 64 行 tile 对照时固定 `--block-keys 64`，使 PV 量化分组一致。

上述入口验证单算子。32K 及以上的模型得分、五款国产芯片的对应基线、4-bit 整模相对 FP16 的平均提速和部署模板需要各自的运行记录。
