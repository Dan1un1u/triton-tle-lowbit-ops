# 摩尔线程 S5000 负责人交接

从 Qwen3-30B-A3B-Instruct-2507 的 W8A8 路径接续。芯片负责人负责 kernel、后端派发及正确性和性能验证。服务器接入和公共环境由项目 leader 管理。修改算子合同前，按模型调用需求和 leader 对齐形状、布局、scale、舍入和计时边界。

## 从冻结点开分支

GitHub 冻结分支为 `handoff/s5000-kernels`，恢复点为 `qwen3-30b-s5000-handoff-20261206`。可以克隆原仓库或自己的 fork。把 `your-id` 换成个人标识。

~~~bash
git clone https://github.com/Dan1un1u/triton-tle-lowbit-ops.git s5000-work
cd s5000-work
tag=qwen3-30b-s5000-handoff-20261206
git fetch https://github.com/Dan1un1u/triton-tle-lowbit-ops.git "refs/tags/$tag:refs/tags/$tag"
git switch -c work/s5000-your-id "$tag"
~~~

从 leader 领取 SSH 登录名、堡垒机地址和已确认的主机指纹。用常用本机直连，在本机 SSH 提示中输入凭据。

~~~powershell
ssh -p 2224 -o ProxyCommand=none -o ProxyJump=none -o StrictHostKeyChecking=yes '登录名@堡垒机域名'
~~~

服务器上可以用离线 Git bundle 创建个人副本。个人提交推到自己的分支或 fork，需要恢复时从同一个标签再开分支。

~~~bash
export FLAGOS_S5000_ROOT=/data/flagos-qwen3-s5000
frozen="$FLAGOS_S5000_ROOT/baselines/qwen3-30b-s5000-20261206"
dev=your-id
mkdir -p "$FLAGOS_S5000_ROOT/developers/$dev"
cd "$FLAGOS_S5000_ROOT/developers/$dev"
git clone --branch handoff/s5000-kernels "$frozen/s5000.bundle" repo
cd repo
git switch -c "work/s5000-$dev" qwen3-30b-s5000-handoff-20261206
~~~

## 复跑 8K 分块整模

用 `mthreads-gmi` 自行查看空闲卡。下面的 `0` 是物理卡编号示例。脚本使用一张 S5000 80 GiB、TP=1，给两组各起一个独立的临时容器，源码、模型和 FlagTree overlay 以只读方式挂载。每次运行使用新名称，结果写在 `$FLAGOS_S5000_ROOT/reports/` 下。

~~~bash
mthreads-gmi
gpu=0
tool=backends/mthreads_s5000/tools/replay-8k.py
python3 "$tool" verify
python3 "$tool" compare
python3 "$tool" pair "$dev-8k-01" "$gpu"
~~~

`verify` 检查镜像、模型元数据、FlagTree overlay、输入轨迹及冻结源码。`compare` 核对仓库中的实测样本、图重放和派发，并输出两组的中位数。`pair` 用当前工作分支跑两组，并在两臂切换时最多等待 30 秒让显存释放。两组也可分别用 `bf16`、`w8a8` 起跑，复用 `compare bf16-result.json w8a8-result.json` 对照。加 `--profile` 会在正式计时结束后单独采集一条图模式 trace。使用 [profile_32k.py](../backends/mthreads_s5000/profile_32k.py) 的 `summarize` 和 `plot` 分开看 Prefill、Decode。设备核函数累计时长用于归因，整请求收益采用未插桩样本的墙钟时间。 [运行环境及开关](../backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json)

## 冻结结果

相同请求为 32,768 个输入 token、128 个输出 token，并发 1。Prefill 每块 8,192 个新 token，共四块。KV 页长 64，图配置为 vLLM `FULL_DECODE_ONLY`，每次请求重放 127 次 Decode 图。两臂都在摩尔线程官方 vLLM-MUSA v0.28.0 镜像上，BF16 用 `FLASH_ATTN`，W8A8 用项目派发和已冻结的 FlagTree overlay。BF16 预热 1 次、采样 3 次，W8A8 预热 3 次、采样 8 次。

| 阶段 | 官方 BF16 | 自研 W8A8 | 加速 |
| --- | ---: | ---: | ---: |
| Prefill | 3.1964 s | 2.3849 s | 1.340× |
| Decode | 2.1117 s | 1.2547 s | 1.683× |
| 整请求 | 5.3098 s | 3.6432 s | 1.457× |

这组作为 8K 正式验收口径的阶段结果。1.5× 对应 3.5399 s，当前还差 103.34 ms。三项中位数分别从各轮样本计算。两臂复用同一套固定 token 轨迹，精度验收以单算子对拍和独立模型任务评测为准。 [BF16 原始样本](../backends/mthreads_s5000/baselines/qwen3-30b-20261206/runs/bf16-8k.json) · [W8A8 原始样本](../backends/mthreads_s5000/baselines/qwen3-30b-20261206/runs/w8a8-8k.json) · [32K 单块历史对照](../backends/mthreads_s5000/baselines/qwen3-30b-20261206/historical/README.md)

## 量化与实现入口

- 稠密投影和 MoE 使用静态逐输出通道 INT8 权重、动态逐 token 或逐路由行 INT8 激活与 FP32 scale。矩阵乘 INT32 累加，应用尺度后写回 BF16，部分后处理在写回中融合。
- Attention 保留浮点 Q/K Norm 和 RoPE，Q 在其后生成逐 token、逐头的 INT8 码和 FP32 scale，K/V 量化写入 64-token 页。Prefill 采用 INT8 QK、FP32 在线 Softmax、FP16 P × FP16 V 和 FP32 PV 累加，返回 BF16。V 从 INT8 页读取后展开为 FP16。首块使用因果尾核，后续块增加历史前缀核与在线状态合并。Decode 按 KV 头组织 K，双页计算并合并 FP32 状态。
- RMSNorm 和 SwiGLU 的非线性计算保留浮点，并向后续投影生成 INT8 激活和行尺度。它们在整模中可以融合，单算子验收仍独立、对齐输入输出。

| 修改对象 | 入口 |
| --- | --- |
| 后端派发、图模式计数 | [portable_runtime.py](../backends/mthreads_s5000/portable_runtime.py)、[bench_32k.py](../backends/mthreads_s5000/bench_32k.py) |
| 分页 Attention、KV 定标与写页 | [native_prefill_experiment.py](../backends/mthreads_s5000/native_prefill_experiment.py)、[decode_head_major_key.py](../backends/mthreads_s5000/decode_head_major_key.py)、[native_qkv_writeback.py](../backends/mthreads_s5000/native_qkv_writeback.py) |
| 通用 Attention、独立 Softmax | [attention.py](../quant_attention/attention.py)、[softmax.py](../quant_attention/softmax.py) |
| 通用 GEMM、S5000 专家投影 | [int8_gemm.py](../qwen3_int8/int8_gemm.py)、[native_prefill_experts.py](../backends/mthreads_s5000/native_prefill_experts.py)、[fused_decode_down.mu](../backends/mthreads_s5000/fused_decode_down.mu) |
| RMSNorm、SwiGLU | [rmsnorm.py](../portable/rmsnorm.py)、[prefill_swiglu.py](../backends/mthreads_s5000/prefill_swiglu.py)、[gate_pair_runtime.py](../backends/mthreads_s5000/gate_pair_runtime.py) |

冻结源码和实测使用的原生 `.so` 随 Git 标签保存。部分原生 kernel 的 `.mu`、构建命令和对照脚本来自各阶段源码包，固定在服务器的 `$frozen/native-packs/`，由 leader 提供对应 MUSA 编译环境和头文件。当前可用已编译二进制复跑。进入这些实验前先把源码包复制到个人目录。 [原生源码包索引](../backends/mthreads_s5000/baselines/qwen3-30b-20261206/native-packs.md)

## 单算子口径与首轮交付

单算子按同卡厂商 FP16 基线，分别记录输入已就绪、含边界准备两种计时，正式对照选择双方实际等价的计时起止点。Attention 含量化和写页时，两臂都从已完成 Q/K Norm、RoPE 的 QKV 起步，止于 Attention 输出。另报已就绪 KV 的核内计时。融合内的在线 Softmax 同时归入 Attention，独立 Softmax 另测。精度和同精度同实现的 PyTorch 参考比较，相对 L2 < 1%。单算子性能目标为至少 1.2×。 [FP16 单算子原始证据与缺项](../backends/mthreads_s5000/baselines/qwen3-30b-20261206/operator/README.md)

1. 在个人分支复跑两臂，记录提交、物理卡、镜像、原始 JSON、图重放和派发。W8A8 的每轮 Prefill 应记录 192 次 Attention 和 384 次 RMSNorm，Decode 每轮应重放 127 次图。
2. 以已冻结的 8K 建立个人基线。在设备 trace 中确认具体耗时后，再对一个环节做 A/B。提交时同时给同卡 FP16 单算子、同精度 PyTorch 对拍及 32K 输入的 Prefill、Decode、整请求结果。Prefill 的历史 Attention 是已有 profiling 中的大项，需确认其改动能兑现墙钟收益。
