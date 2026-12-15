
# 海光 BW1000 芯片负责人交接
**开发从 `handoff/bw1000-kernels` 最新提交开个人分支。** 老标签仅供恢复历史成绩。已开工的成员先在个人分支保存改动，再合并上游交接分支。不要把旧工作目录里的预编译文件复制到新目录。单次 A/B 固定同一物理卡、同一请求和图配置，另一次实验可重新选空闲卡。先看下文“Attention 开发闭环”。


从 Qwen3-30B-A3B-Instruct-2507 的已验收 W8A8 配方接续。芯片负责人负责 BW1000 kernel、派发与正确性、性能验证。服务器账号、接入和公共环境由项目 leader 管理。算子输入输出、尺度、舍入或计时边界有变动时，先按模型实际调用需求和 leader 对齐。 [团队 W8A8 合同](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/94bf818a23ff1a5a6922bb1705713f9ce5fae5cc/docs/qwen3-w8a8-contract.md)

## 从冻结点开始

交接分支为 `handoff/bw1000-kernels`，实测恢复点为 `qwen3-30b-bw1000-handoff-20261209`。从交接分支最新提交建个人分支，也可以在自己的 fork 上接续。分支及标签的修改由 GitHub 冻结规则限制。

~~~bash
git clone --branch handoff/bw1000-kernels https://github.com/Dan1un1u/triton-tle-lowbit-ops.git bw1000-work
cd bw1000-work
git switch -c work/bw1000-your-id
~~~

从 leader 领取服务器入口和已确认的主机指纹。使用常用本机和原有直连方式，在本机 SSH 提示中输入凭据。

~~~powershell
ssh -p 2224 -o ProxyCommand=none -o ProxyJump=none -o StrictHostKeyChecking=yes '登录名@堡垒机域名'
~~~

如果服务器 GitHub 直连超时，可用服务器上的交接包克隆。离线包保留开发入口。

~~~bash
resources=/data/flagos-qwen3-bw1000/baselines/qwen3-30b-bw1000-20261209
git clone --branch handoff/bw1000-kernels "$resources/bw1000-attention-20261215.bundle" bw1000-work
cd bw1000-work
git switch -c work/bw1000-your-id
git remote set-url origin https://github.com/Dan1un1u/triton-tle-lowbit-ops.git
~~~

在个人分支提交。使用自己的 fork 时把 `origin` 指向 fork。服务器内镜像用于初始化和恢复。

在服务器自己的目录操作。用站点监控，或查看 `/sys/class/drm/renderD*/device/gpu_busy_percent` 和同目录的 `mem_info_vram_used`，确认空闲卡。下面以验收过的 PCI `0000:f5:00.0` 对应的 `/dev/dri/renderD135` 为例，可替换为空闲的 BW1000 render 节点。工具根据 PCI 找到对应的 card 节点，每次只暴露一张卡，使用独立临时容器和输出目录。镜像、模型、编译器和输入以固定版本复用。 [运行锁定信息](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime-lock.json)

~~~bash
tool=backends/hygon_bw1000/tools/replay.sh
gpu=/dev/dri/renderD135
output="$HOME/bw1000-runs/week1"

bash "$tool" verify
bash "$tool" compare
bash "$tool" pair "$output/pair-01" "$gpu"
bash "$tool" operators "$output/operators-01" "$gpu"
bash "$tool" profile "$output/profile-01" "$gpu"
~~~

每个命令使用新的输出子目录。也可以在 `operators` 的卡节点后追加 `gemm`、`attention`、`softmax`、`rmsnorm` 或 `swiglu`，只跑指定项。`compare` 无参数时重算仓库内的冻结样本。启动命令在结果目录记录提交号、工作树状态、镜像 ID 和物理卡。个人分支修改后可从同一入口运行 A/B。

服务器固化的依赖目录是 `/data/flagos-qwen3-bw1000/baselines/qwen3-30b-bw1000-20261209`。其中 `compiler/` 是已验证的 FlagTree `0.6.0+hcu3.6`，`fixtures/` 有第 47 层 Attention/SwiGLU 实际输入及第 0、23、47 层各四块 RMSNorm 输入。BF16 和 ModelScope 获取的 RedHatAI W8A8 权重已在 `/public-flash/flagos-qwen3-bw1000/models`。迁移到其他机器时用 `BW1000_RESOURCES` 和 `BW1000_MODELS` 指定同版本副本，运行 `verify` 核对版本、输入和模型元数据。选用的原生 `.so`、后端源码、原始计时样本和 AITER 调优表随分支保存。 [编译器指纹](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/external/compiler.sha256) · [输入指纹](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/external/fixtures.sha256)

## 五个独立算子

统一使用单卡图模式，以同卡官方 **FP16** 的对齐边界为分母。以原始样本中位数计算加速比。数值对拍使用独立 PyTorch 同精度、同实现参考，按实际码值、尺度、布局和舍入点计算，要求相对 L2 **严格低于 1%**。

| 算子与输出名 | 复跑形状和计时边界 | 厂商 FP16 | 自研 | 加速 | 已测相对 L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| GEMM · `gemm.json` | M8192、N2048、K2048。两臂各自准备好输入后计时，候选读 INT8 及行、列尺度，输出 FP16。读取固定项 `128x128x128-w8-s2-g4`。 | 258.520 µs | 188.040 µs | **1.375×** | 0.000688% |
| 分页 Attention · `attention.json` | 第 47 层真实尾块，8K 新 Q、32K 总 KV，32 个 Q 头、4 个 KV 头。从 Norm/RoPE 后的 QKV 就绪到 FP16 输出，计入新页写入，候选计入定标、暂存和重排。读 `32768` 下的 `paired-lds-v-reverse-keys`，用 `vendor_fp16 / full`。 | 26.997 ms | 17.694 ms | **1.526×** | 0.01093% |
| 独立 Softmax · `softmax.json` | `[256,32768]`，准备好各自分数输入到 FP16 概率。基线是 DTK `aten::_softmax`。测量值来自通用 Softmax 入口。 | 64.720 µs | 47.480 µs | **1.363×** | 0.003593% |
| RMSNorm · `rmsnorm-a/b.json` | `[8192,2048]` 的 FP16 激活与 `[2048]` gain 到 FP16 输出。两次独立进程各测 12 份真实输入，每份 151 轮、每轮 16 次图回放。时间取 B 的各输入时延中位数，加速取配对比值中位数。 | 59.785 µs | 49.765 µs | **1.20159×** | 0.000792% |
| SwiGLU · `swiglu-entry-verified.json` | 第 47 层实机 Gate/Up `[65536,1536]` 准备为 FP16，计到 FP16 `[65536,768]`。基线为 AITER `silu_and_mul`。 | 281.560 µs | 229.560 µs | **1.227×** | 0.000228% |

RMSNorm 两次复跑的中位加速比分别为 **1.20208×** 和 **1.20159×**，24 组中 23 组达到 1.2×，最低 1.19992×。独立 RMSNorm 从已经准备好的 FP16 激活起算，整模对应的 Post-Attention 路径包含 BF16 残差和送往专家的 INT8 定标。GEMM 公共形状按固定取样行对拍，Attention、Softmax、RMSNorm 和 SwiGLU 比较各自完整输出。Attention 额外检查缺页。实际 QKV 投影 `M8192,N5120,K2048` 的预排输入至 FP16 输出对照另报 **1.234×**。 [五项原始数据](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/evidence) · [实际 QKV 对照](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/evidence/qkv-deployed-tile-gate.json)

## 整模复跑口径

Qwen3-30B-A3B-Instruct-2507 单卡 TP=1、并发 1、32,768 输入、128 输出、8K Prefill chunk、页长 64、520 个 KV 页、vLLM `FULL_DECODE_ONLY`。预填充调度为四个 8,192-token 块，累计 KV 分别为 8K、16K、24K、32K。每条请求重放 127 次 Decode 图。两臂使用同一条固定 token 轨迹，精度由同合同对拍验证，模型任务得分单列。

官方 BF16 使用冻结的海光 vLLM 镜像和 AITER 调优表，预热 1 条后取 5 条。W8A8 独立冷启动捕获图，预热 2 条后取 5 条。Prefill 从请求调度到首 token，Decode 从首 token 到最后一 token，全请求为 `generate` 调用墙钟。三列分别取各自中位数。正式计时和 profiling 分开运行。

| 阶段 | 官方 AITER BF16 | 冻结 W8A8 | 加速 |
| --- | ---: | ---: | ---: |
| Prefill | 4.294296 s | 2.934654 s | **1.463×** |
| Decode | 1.830924 s | 1.120280 s | **1.634×** |
| 全请求 | 6.129578 s | 4.058238 s | **1.510×** |

首次达标的 W8A8 为 4.041089 s、1.517×。上表采用独立复跑作为接手参考。五轮全请求为 4.056327–4.072184 s，均通过对应的 4.086385 s 门槛。官方 BF16 日志应有 192 次 Prefill AITER 调用、Decode 捕获 48 层。冻结 W8A8 每轮四块各命中 48 层，Decode 捕获 48 层 packed-K/packed-V Attention。 [官方 BF16 样本](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/evidence/bf16-verified-repeat.json) · [冻结复跑样本](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/evidence/replay-packed-k-verification.json)

## 修改入口

- **投影与 MoE。** QKV、O、Gate/Up、Down 使用静态逐输出通道 W8、动态逐 token 或专家行 A8。QKV 分块写码、Gate/Up 成对排布、Down 加权归并都保留 BF16 舍入点。 [Prefill MoE](../backends/hygon_bw1000/prefill_moe.py) · [Decode 投影](../backends/hygon_bw1000/decode_gemv.py) · [Decode Down](../backends/hygon_bw1000/decode_epilogue.py)
- **Attention 与 KV。** 四个 Prefill 块和 Decode 共用 INT8 K/V 页及逐 token、逐头 FP32 尺度。QK 为 INT8×INT8→INT32，FP32 在线 Softmax，FP16 PV、FP32 累加，输出 BF16。Prefill 预先将 V 定标展开到 FP16 暂存，Decode 在核内把 V 尺度乘进指数权重。引擎的物理页预留按 BF16 规格计算。 [KV 写入](../backends/hygon_bw1000/prefill_qkv.py) · [Prefill 派发](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/bw1000_attention_wave_worker.py) · [Decode 核](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/attention_decode_fragment_mask.hip)
- **RMSNorm 与 SwiGLU。** Post-Attention Norm 同时输出 BF16 给 Router、INT8 和 FP32 行尺度给专家。SwiGLU 用浮点门控，BF16 舍入后量化给 Down。独立 FP16 验收边界仍按上表。 [融合 Norm→QKV](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/bw1000_qkv_closed_worker.py) · [RMSNorm 原生核](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/rms_lds_ctas.hip) · [独立 SwiGLU](../backends/hygon_bw1000/swiglu.py)

## Attention 开发闭环

**2026-12-15 真机交接验证。** 新编译的尾块库含准备耗时 17.691 ms，厂商 FP16 为 27.001 ms，PyTorch 相对 L2 为 0.01093%。5 轮整模使用同一份库，BF16 与 W8A8 整请求分别为 6.168 s、4.058 s。 [测试记录](validation/bw1000-attention-20261215.json) 保留此次从开发入口运行的实测值和加载证据，历史成绩仍按原始冻结表复现。

32K 尾块在 [bw1000_attention_wave_worker.py](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/bw1000_attention_wave_worker.py) 实际派发 `variant 123`，对应 `paired-lds-v-reverse-keys`。前三块有独立的 token-query 派发。改 [attention_wave_fragment_pairs.hip](../backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/attention_wave_fragment_pairs.hip) 只检验尾块收益。不要把已有 `.so` 或其他 variant 的测试当成源码修改生效的证据。

1. 编辑前先跑 `verify`、`operators`、`pair`、`profile` 作为冻结 A。`verify` 按交接清单检查，编辑后若不匹配，不要自行更新清单。
2. 在个人分支只改上述 HIP 源码。沿用本次 A 的 `gpu`，用下面的命令编译并测试 B。默认单测会复用预编译库，修改源码后必须显式开启编译。每次新建运行目录。

~~~bash
b="$output/attention-b"
BW1000_ATTENTION_BUILD=1 bash "$tool" operators "$b" "$gpu" attention
BW1000_ATTENTION_FROM="$b" bash "$tool" pair "$output/pair-b" "$gpu"
BW1000_ATTENTION_FROM="$b" bash "$tool" profile "$output/profile-b" "$gpu"
~~~

3. 检查 `attention.json` 的 32K 用例。真实第 47 层输入，图重放、33,554,432 个输出、正常页与缺页 PyTorch 相对 L2 < 1% 均需通过。`vendor_fp16` 对 `full`，`candidate` 是输入就绪计时。`attention-build.json` 将源码、编译库和单测结果绑定。源码再改后须重新编译和对拍。
4. 整模只往本次运行目录复制通过单测的库。对照 `attention-loaded.json` 的实际命中、`attention-build.json` 的二进制指纹，检查 32K 的 48 层调用和 Decode 重放。比较两次 `pair` 里 W8A8 的三段时延。另列各自对官方 BF16 的收益。`profile` 只作归因。

## 首周目标与必交项

1. **复现五个单算子和整模。** 在同一张空闲 BW1000 上完成 `pair` 与 `operators`。交付提交号、设备和镜像、复跑命令、完整 JSON 与汇总表。核对相对 L2 < 1%、单算子中位加速 1.2× 及整模 1.5×。与冻结值有差异时，先核对实际派发、原始样本和输入边界。
2. **定位 32K 尾块 Attention。** 用 `profile` 采集当前组合版的图 trace，拆开 Prefill 和 Decode，再定位第 4 块的 8K 新 query、32K 总 KV。重点量 KV 写页、页读取与 FP16 V 暂存、主核和归并。主核内结合设备计数或受控分段对照区分 QK、Softmax、PV 与等待。报告标注重叠阶段和实际关键路径。交付 trace、分段表、用例和所命中的 kernel。
3. **提交一次同卡 A/B。** 从定位结果选一个热点。可以先验证 V 暂存的字节数和是否落在关键路径。A 为冻结版，B 只改该热点，同一张卡、同一组输入和同一张量合同。保留独立 FP16 对照与 PyTorch 对拍，再报告未插桩整模的 Prefill、Decode、全请求中位数。交付代码、原始样本、A/B 表和结论。

**优化目标**是在保住同场冻结版的 Decode 中位数及五项精度门槛的前提下，较同场冻结版将整请求中位时延净省 **30 ms**。以冻结样本为参照，对应约 **4.028 s（1.522×）**。本周以上三项为必交，30 ms 是优化目标。收益不足时保留 A/B 证据并说明关键路径判断。
