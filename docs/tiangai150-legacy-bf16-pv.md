# 历史记录 · 2026-12-15 的 BF16 PV 交接

以下命令只用于复现旧版。接续开发请看[当前手册](tiangai150-owner-quickstart.md)。

**开发从 `handoff/tiangai150-kernels` 最新提交开个人分支。** 老标签仅供恢复历史成绩。已开工的成员先在个人分支保存改动，再合并上游交接分支。不要把旧工作目录里的预编译文件复制到新目录。单次 A/B 固定同一物理卡、同一请求和图配置，另一次实验可重新选空闲卡。先看下文“Attention 开发闭环”。

从 Qwen3-30B-A3B-Instruct-2507 的 W8A8 路径接续。天垓负责人负责 kernel、后端派发及正确性和性能实测，项目 leader 管理服务器接入和公共环境。开工前按模型的调用需求和 leader 对齐算子输入输出、scale、舍入、测试形状及计时范围。

## 从冻结点开开发分支

冻结分支为 `handoff/tiangai150-kernels`，恢复点为 `qwen3-30b-tiangai150-baseline-20261204`。在有 GitHub 权限的机器上克隆原仓库或自己的 fork，确认分支已与上游同步。将 `your-id` 换成自己的标识。

~~~bash
git clone --branch handoff/tiangai150-kernels https://github.com/Dan1un1u/triton-tle-lowbit-ops.git t150-work
cd t150-work
git switch -c work/t150-your-id-attention
~~~

在 fork 中开发时，第一行用自己的 fork 地址，后续命令相同。提交推到个人任务分支。需要恢复结果时，从同一标签另开目录或分支。

## 登录、选卡和启动

从 leader 领取 SSH 登录名、堡垒机地址和已核对的主机指纹。用常用本机直连。密码在本机提示时输入。

~~~powershell
ssh -4 -p 2224 -o ProxyCommand=none -o ProxyJump=none -o StrictHostKeyChecking=yes '登录名@堡垒机域名'
~~~

天垓服务器无 GitHub 连接时，可用服务器上的离线 Git bundle 克隆。开发代码放个人目录，结果及容器按任务命名。

~~~bash
export FLAGOS_T150_ROOT=/data1/flagos-qwen3-tiangai150
frozen="$FLAGOS_T150_ROOT/baselines/qwen3-30b-tiangai150-20261204"
dev=your-id
mkdir -p "$FLAGOS_T150_ROOT/developers/$dev"
cd "$FLAGOS_T150_ROOT/developers/$dev"
git clone --branch handoff/tiangai150-kernels "$frozen/tiangai150-attention-20261215.bundle" repo
cd repo
git switch -c "work/t150-$dev-attention"
~~~

先用 `ixsmi -L` 和 `ixsmi topo -m` 核对板卡与逻辑 die，再查询利用率和显存。以下 `0,1` 是本次验证的逻辑编号示例。每位成员自行选空闲板卡，整模须用**同一物理板的两个 die**。单算子可选一个空闲 die。每次用一个新的运行名。

~~~bash
export PATH=/usr/local/corex/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:${LD_LIBRARY_PATH:-}
ixsmi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
export FLAGOS_T150_DEVICES=0,1
run=backends/tiangai150/tools/replay-32k.sh
bash "$run" verify "$dev-verify-01"
bash "$run" attention "$dev-attention-01"
bash "$run" pair "$dev-pair-01"
~~~

脚本在独立容器里运行。个人仓库、模型和冻结的 overlay 以只读方式挂载，容器向 `$FLAGOS_T150_ROOT/reports/` 下自己的运行目录写结果。镜像、overlay、模型目录和检查点元数据由 leader 提供。复跑工具会检查镜像 ID、overlay 清单、模型元数据和固定 token 轨迹。首次 `verify` 还会校验 overlay 文件内容。 [环境清单](../backends/tiangai150/baselines/qwen3-30b-20261204/runtime-lock.json)

## 对齐阶段基线

整模用 32,768 输入、128 输出、并发 1、单板双 die TP=2、vLLM `FULL_DECODE_ONLY`。Prefill 每块 8,192 个新 token，Decode 每 die 重放 127 次图。正式时间取一次预热后两次未插桩请求的中位数。

| 阶段 | 厂商 BF16 | 自研 W8A8 | 加速 |
| --- | ---: | ---: | ---: |
| Prefill | 5.871 s | 4.317 s | 1.360× |
| Decode | 2.889 s | 1.844 s | 1.567× |
| 整请求 | 8.770 s | 6.170 s | 1.421× |

自研四个 Prefill 块均用 INT8 QK。累计 KV 到 8K、16K 时用在线 Softmax 和 FP16 PV，累计到 24K、32K 时用 BF16 PV 及逐 tile 检查、在线 Softmax 回退。计时同时包含已有的投影、MoE 和 KV 实现。

独立 Attention 计时从投影后的 QKV 开始，含定标、KV 写页、暂存和最终输出。输入是 8K 新 query、32K 总 KV。普通用例为厂商 FP16 25.714 ms、自研 20.620 ms，自研相对同精度同实现的 PyTorch 参考相对 L2 为 0.00529%。压力用例触发全部 256 个 tile 回退，自研 25.753 ms、相对 L2 为 0.00259%。这两组用于分别看常规速度和回退正确性。 [整模原始样本与 Profiling](../backends/tiangai150/baselines/qwen3-30b-20261204/measurements.json) · [单算子样本](../backends/tiangai150/baselines/qwen3-30b-20261204/attention-validation.json)

## Attention 开发闭环

**2026-12-15 真机交接验证。** 普通输入 20.619 ms，FP16 为 25.716 ms。普通和压力输入的相对 L2 分别为 0.00529% 和 0.00259%。单板两个 rank 在两轮 W8A8 都加载单测源码，长段各 48 次。 [测试记录](validation/tiangai150-attention-20261215.json) 保留此次从开发入口运行的实测值和加载证据，历史成绩仍按原始冻结表复现。

从 [t150_prefill_attention.py](../qwen3_int8/t150_prefill_attention.py) 的 `prefill_attention` 修改。整模从 [vllm_t150_portable.py](../qwen3_int8/vllm_t150_portable.py) 派发，单测通过 [benchmark.py](../quant_attention/benchmark.py) 进入同一模块。保留 INT8 QK、在线 Softmax、BF16 PV。32K 请求按 8K 分块，长段 24K 和 32K 都要验。不要用旧 INT8 PV 探索结果代表当前实现。

1. 编辑前跑上面的 `attention` 和 `pair` 作为 A。记录 `git rev-parse HEAD`、物理板及两个 die。用 `profile-prefill` 找出一个热点。
2. 只改一项后提交到个人分支，保持卡号不变，换运行名跑 B。源码在运行期间保持不变。单测以 8K 新 query、32K 总 KV 的普通输入测速，另用压力输入强制 256 个 tile 全部回退检查正确性。两者均要求图重放一致和全量 PyTorch 相对 L2 < 1%。
3. 单测看 `*-ordinary/attention.json` 与 `*-stress/attention.json`。整模看 `*-w8a8/requests.json` 的 `samples[].workers[]`。脚本核对 `prefill_source_sha256` 与当前源码、两个 rank 各自 24K 和 32K 的 `prefill_domain_guard.calls` 各 48，以及 Decode 各重放 127 次。保存回退 tile 数。`profile-decode` 使用历史插桩副本，只用于复现旧图。
4. A、B 分别取 `pair` 中的 W8A8 样本比较，拆报 Prefill、Decode、全请求。单测 FP16、整模 BF16 分开报。计时边界不能跨表相除。

~~~bash
bash "$run" attention "$dev-attention-02"
bash "$run" pair "$dev-pair-02"
bash "$run" profile-prefill "$dev-prefill-02"
~~~

## 第一轮任务和交付

1. 在个人分支完成对拍、单算子和 32K 整模复跑。回传提交号、两颗逻辑 die、镜像 ID、每轮原始结果、相对 L2 和实际派发证据。普通固定请求应在每个 die 的后两块各记录 48 次长段调用。
2. 以 24K、32K 的 Attention 与 KV 路径为首个优化对象。先用 `profile-prefill` 查看设备开销，再根据数据挑一个环节做同卡 A/B，例如读页、暂存或 BF16 PV 供数。候选同时复测完整 Attention 和整模，并单列 Prefill、Decode。单算子误差按相同低比特合同的 PyTorch 参考计算，要求相对 L2 < 1%。
3. 保住 Decode 约 1.57× 的已测收益。若 Decode 和其他路径时延维持现状，整请求 1.5× 对应 Prefill 约 3.99 s，距离冻结版还差约 324 ms。先用本轮实测建立个人基线，再提交后续优化。

~~~bash
bash "$run" profile-prefill "$dev-prefill-01"
bash "$run" profile-decode "$dev-decode-01"
~~~

`profile-prefill` 在无 profiler 的计时请求后采一条 trace，候选使用当前检出源码。`profile-decode` 用冻结的插桩源码复现双 die 图内分解，每 die 采 8 步，输出作为归因证据。正式端到端比较用 `pair`。本轮测量时使用的三份源树及归因脚本一并保存。 [Profiling 源码归档](../backends/tiangai150/baselines/qwen3-30b-20261204/profiling-sources.tar.gz)

| 修改对象 | 入口 |
| --- | --- |
| 通用分页 Attention、独立 Softmax | [attention.py](../quant_attention/attention.py)、[softmax.py](../quant_attention/softmax.py) |
| 天垓 Prefill、Decode 和派发 | [t150_prefill_attention.py](../qwen3_int8/t150_prefill_attention.py)、[t150_decode_attention.py](../qwen3_int8/t150_decode_attention.py)、[vllm_t150_portable.py](../qwen3_int8/vllm_t150_portable.py) |
| GEMM、MoE、RMSNorm 和 SwiGLU | [int8_gemm.py](../qwen3_int8/int8_gemm.py)、[t150_moe.py](../qwen3_int8/t150_moe.py)、[portable](../portable/) |
| 数值口径和历史实验 | [分页 Attention 合同](shared-paged-attention.md)、[天垓验证记录](tiangai150-qwen3-validation.md) |
