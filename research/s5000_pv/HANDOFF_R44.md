# S5000 FP8 Prefill Attention 开发交接草稿

适用 `research/pv-quant-s5000`，延续 `58cbe8b` 的 R30。冻结交接、main 和其他开发者目录保持原状。**从 [replay44.sh](replay44.sh) 开始**。旧的 [replay.sh](replay.sh) 用于复核此前各轮。先在自己的目录原样复跑，再开新候选。运行时用卡号仅在一组同卡对照内固定。

**[本次交接复跑](CLOSEOUT85.md)** 在 3 号卡上从干净文件树起步，四个引擎各自完成 384 题。每次正式复跑都先记录本次使用的提交号和镜像摘要，再挑一张空闲卡。按第二、三节准备，第四节完成四组运行和回退，第七节可以在没有加速卡的电脑上复核结果。

## 一、先确定测什么

| 代号 | 模型和 Attention | 写页器 | 每请求混合 / 浮点层块 |
|---|---|---|---:|
| bf16 | 锁定的 vLLM-MUSA 官方 BF16 模型与 MATE | 原生 | 无自研派发 |
| frozen | 冻结自研 W8A8，原 FP16 PV | 冻结 | 无研究版派发 |
| previous | R30 三层保护 FP8，原双缓冲 | 冻结 | 135 / 57 |
| matched | R44 全 FP16 PV，按消费配对的双缓冲 | 新 | 0 / 192 |
| double | R44 历史 FP8 双缓冲 | 新 | 135 / 57 |
| candidate | R44 历史 FP8 三缓冲，FP16 双缓冲 | 新 | 135 / 57 |

各臂都使用同一版 vLLM-MUSA 0.28.0 和 PyTorch 2.11.0.post2+musa5.2.0。按[冻结运行环境](../../backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json)启动，官方 BF16 保留镜像自带的 Triton 3.2.0，冻结与研究 W8A8 都加载已有的 FlagTree 0.7.0+mthreads3.6 覆盖包，运行时报告 Triton 3.6.0。不要将覆盖包加到官方 BF16 对照。FP8 的历史段和浮点尾段由 MUSA 原生动态库执行。

要归因于 FP8，先看 `double` 对 `matched`。两者使用相同的 QK、软硬件调度规则、缓冲级数和写页器，包含各自所需的真实编码、保护页和归并成本。再看 `candidate` 对 `double`，这项差值反映 FP8 省出的共享存储用于加深缓冲后能带来多少收益。与 previous 比较还包含调度、写页、Softmax、尾核等改进。没有把适配才能加载的 W8A8 当作厂商官方基线。

锁定 Qwen3-30B-A3B-Instruct-2507、单张 S5000、TP=1、32,768 输入、128 输出、并发 1、8,192 分块、64 token 物理页。FULL_DECODE_ONLY 图模式，先执行四个 Prefill 块，每请求重放 127 次 Decode 图。贪心生成，关闭前缀复用，达到固定输出数前忽略停止符，不强制指定输出 token。正式计时不使用 profiler。Prefill 为首次调度至首个 token，Decode 为首 token 到末 token。请求墙钟包含其余框架开销，不强行将前两列之和当作第三列。

## 二、取得代码和准备环境

在自己的本地仓库找干净目录与个人分支。以下命令中的 `MY_ID` 换成自己的短标识。不在研究分支或冻结目录直接改动。

~~~bash
git fetch origin refs/heads/research/pv-quant-s5000:refs/remotes/origin/research/pv-quant-s5000
git worktree add -b work/s5000-pv-MY_ID ../s5000-pv-MY_ID origin/research/pv-quant-s5000
cd ../s5000-pv-MY_ID
git rev-parse HEAD
git archive --format=tar.gz -o ../s5000-pv-MY_ID.tar.gz HEAD
~~~

直连 SSH 后把提交归档解压到自己的服务器空目录。用完整归档，因为 [轨迹输入](../../backends/tiangai150/baselines/qwen3-30b-20261204/trajectory.json) 是跨后端共享的。测量所用的独立镜像、模型、编译头文件与厂商原始源码沿用[冻结上手文档](../../docs/s5000-owner-quickstart.md)及 [runtime-lock.json](../../backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json)。凭据只留在本地 SSH 客户端。所有命令都在个人服务器仓库根目录下运行。使用宿主机已有 Python 3、NumPy、Docker 与 mthreads 运行时，不改公共 Python 或镜像。

~~~bash
set -euo pipefail
umask 077
export FLAGOS_S5000_ROOT=/data/flagos-qwen3-s5000
export PV_RUN="pv-$(date +%s)-$RANDOM"
export PV_SCRATCH=$(mktemp -d "$FLAGOS_S5000_ROOT/developers/$PV_RUN.XXXXXXXX")
# 该只读任务包在 S5000 上有 16 个文件和一份清单。异机可指向同样目录结构的副本。
export PV_INPUTS="$FLAGOS_S5000_ROOT/developers/pv31-20261227-58cbe8b/extra_inputs"
unset PV_FIXTURES PV_GUARD_FIXTURES PV_QA_FIXTURES PV_ALL_FIXTURES
p=research/s5000_pv
test -s "$PV_INPUTS/fresh1/inputs/manifest.json"
python3 -B "$p/check_inputs44.py" "$PV_INPUTS" --out "$PV_SCRATCH/input-check.json"
test -s backends/tiangai150/baselines/qwen3-30b-20261204/trajectory.json
python3 -c 'import numpy; assert __debug__'
# 同名标签已被重新发布。务必按摘要检查，不更新共享标签。
lock=backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json
pinned=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["image"]["digest"])' "$lock")
expected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["image"]["id"])' "$lock")
docker image inspect "$pinned" >/dev/null 2>&1 || docker pull "$pinned"
test "$(docker image inspect "$pinned" --format '{{.Id}}')" = "$expected"
mthreads-gmi -cf
# 自选当前空闲卡，填 0–7 中的一个数字
read -r -p 'GPU ' GPU
export GPU
printf '%s\n' "$PV_RUN" "$PV_SCRATCH" "$GPU"
run_pv_study() { bash "$p/replay44.sh" "$@"; }
~~~

私有目录内存放编译结果和单测证据，日志和大张量在 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-*`。不要将原始激活或任务包放进 Git。重连时恢复同一组变量，避免重复执行成功的写入步骤。空闲检查要求该卡利用率和显存占用均为 0。只有显存为 0 且利用率可能滞后时才会短暂复查，发现非零显存即退出。退出码 75 时先查看设备状态。若被占用，换卡需重做这组对照。每一步都使用独立临时容器和只读代码挂载。

## 三、冷启动至完整单测

~~~bash
run_pv_study build
run_pv_study ir
run_pv_study test-old
run_pv_study test-old-fp
run_pv_study seal-old
run_pv_study capture
run_pv_study capture-guard
run_pv_study capture-qa
run_pv_study writer-main
run_pv_study writer-guard
run_pv_study writer-qa
run_pv_study writer-seal
run_pv_study test-pv
run_pv_study test-fp
run_pv_study test-double
run_pv_study seal
run_pv_study op
run_pv_study reference
run_pv_study routes
run_pv_study smoke
~~~

1. 从原生包在空目录生成历史主核、显式同步对照核、尾核和写页器。旧对照先用原服务器的 `reports/official-v028-prefill-fixtures-1796414322` 完成准确性校验。封装时校验编译产物和 Python 实现。**不要复制其他人的 attention.json 充当本次放行记录。**
2. `capture*` 在单独的非计时请求中采集投影，写盘时使用冻结上游。三个目录覆盖第 0、23、26、47 层，压力样本和问答的第 4、14、45、47 层。每个目录 4 个长度。三份 writer 对照共 48 组，每一组都要求实际 INT8 码和 FP32 尺度与冻结写页器逐位相同。
3. `op` 以真实输入比对候选、浮点 PV、R30 和原冻结路径，分别列投影后和 Norm/RoPE 后两个入口。`reference` 在 CPU 用相同的码、尺度、舍入和保护策略独立检查 BF16 全量输出。`routes` 的官方 FP16 对照包括直接分页和收页后连续 MATE。优先报告同一张表内较快且边界对齐的对照，两边均包含当前 8K 写页及最终 Attention 输出。当前 `routes` 主臂使用带补偿的独立写页，同轮也保留 `pv_legacy` 作控制，108 轮交替，见 `routes-summary.json`。若专门复核第 75 节的旧数据，使用 `routes-legacy`。`op` 记录中的两种边界也要分开，`from_projection` 才是验证整模融合写页器的计时。
4. `smoke` 每臂 6 条，轮转全部六种次序。它重复相同提示，只证明实际派发与可运行性。`verified-smoke.json` 里的 `identity` 和 `op.json`、`ir.json` 要一致。生产派发还受 [launch.py](launch.py)、[serving.py](serving.py)、[natural.py](natural.py)、[proof_chain.py](proof_chain.py) 共同约束。

分层对拍还可执行下列命令。快速版 28 个层块，全层版另采一整条 32K 输入，该步骤建议至少预留 60 GiB 私有磁盘空间。另跑逐层 R51、写页差异审计、导出激活时还需额外空间。全部 192 个层块都独立逐头计算相同量化合同的 PyTorch 结果。每个层块 33,554,432 个输出值。此路径不含模型下游任务评分。

~~~bash
run_pv_study suite
run_pv_study suite-cpu
run_pv_study capture-all
run_pv_study suite-all
run_pv_study suite-all-cpu
~~~

CPU 单进程组耗时较长。若宿主机有余量，可替代最后一条命令，用 `run_pv_study suite-stripe 0` 到 `run_pv_study suite-stripe 3` 分开完成四份，每份仅运行一次。四份都成功才执行 `run_pv_study suite-merge`。相对 L2 门槛对每个层块单独判定。检查 `$PV_SCRATCH/suite-all/reference-suite.json`。

## 四、同卡整模及算法验证

### 推荐复跑，独立引擎

先完成下面四步，得到官方 BF16、R44、冻结自研 W8A8 三组结果。三次执行用同一张空闲卡，每次仅加载一种配置。每次使用独立容器及缓存目录。正式计时关闭 profiler，不把上节的短测试并入统计。

~~~bash
run_pv_study bf16
run_pv_study standalone
run_pv_study frozen
run_pv_study summarize-standalone
~~~

需要留存容器隔离证明时，可在同一服务器另一终端恢复这次的 `PV_RUN`、`PV_SCRATCH`、`GPU` 与 `FLAGOS_S5000_ROOT`。等对应引擎容器启动、输出目录中出现 `image-id` 后，在该引擎退出前执行下面的命令。按实际阶段替换最后一个参数。每个引擎仅需记录一次。此检查不向推理进程插入计时代码。

~~~bash
# 每个容器运行期间按实际角色选一个参数，依次留存四份
python3 -B research/s5000_pv/instances85.py bf16
# 另外三种角色为 standalone、frozen、fp16-pv
# 四份都记录完再检查
python3 -B research/s5000_pv/instances85.py verify
~~~

脚本仅按本次容器名查看指定元数据。核对四份回执中的 PCI 总线、镜像、只读挂载、容器 ID 和启动时间。FP16 恢复容器如果还挂载 FP8 动态库，检查会失败。若错过留存时间，容器退出后不能从另一个容器补录同一份证据。

检查 `verified-standalone.json` 和 `standalone-summary.json`。每项 4 条预热、384 条正式请求。[较早的三组独立复跑](evidence/solo77-summary.json)中，官方 BF16、R44、冻结 W8A8 的整请求均值依次为 5407.61、3043.02、3654.70 ms，R44 对 BF16 为 1.777×。这是 3 号卡另一次完整复跑，主批 5 号卡为 1.756×。以所选卡上本轮同题对照为准。

### 单独回退 FP16 PV

完成上述三组后，沿用同一张卡和同一工作区。下面第一条命令只启动全浮点 PV 引擎，第二条把四组数据按同一批题配对。

~~~bash
run_pv_study fp16-pv
run_pv_study summarize-independent
~~~

* `fp16-pv` 使用 R44 的写页器、FP16 历史核和 FP16 尾核。此前生成的 `op.json`、`ir.json` 保留在工作区用于核验。运行时不挂载 FP8 动态库或 FP8 校验文件。每请求检查 192 处 FP16 PV、零次 FP8 PV、零次 V 标定、127 次 Decode 图重放。看 `verified-fp16-pv.json` 和 `close85.json`。本次[反序复跑](evidence/handoff86/close85.json)的对照值依次为 FP16 PV 3256.59 ms、冻结 W8A8 3624.10 ms、R44 3022.03 ms、BF16 5393.31 ms。
* `frozen` 是第二个回退入口。若新写页器、浮点库或校验文件也不可用，用新前缀和独立工作区单独运行 `run_pv_study frozen`。它直接加载原冻结自研 W8A8。该次独立恢复只验证可用性。正式对照须同卡完整重跑。
* 这两种操作都是新启引擎。遇到设备错误先停下当前组，保留自己目录中的日志和已完成样本。不要在异常引擎内热切换，也不要复位共享设备。
* 设备可能一直显示高利用率而没有新的请求完成。可在宿主机观察下方两个文件的更新时间。等加载、编译和预热完成后再看请求间隔。若数分钟没有更新，先核对自己的容器 ID、挂载、卡号、设备日志与最后一条完整记录。停滞尝试不得拆取部分样本计入均值。只处理自己的容器，未确认设备恢复前暂停。重新验证时换全新的运行前缀，从第 1 题开始跑完整 384 题。换卡则整组重做。

~~~bash
# 以 frozen 为例。文件位于本次 PV_RUN 下。
job_dir="$FLAGOS_S5000_ROOT/reports/$PV_RUN-frozen"
stat "$job_dir/worker.log" "$job_dir/requests.jsonl"
wc -l "$job_dir/requests.jsonl"
docker ps --filter "name=flagos-s5000-$PV_RUN-frozen" --format '{{.ID}} {{.Names}} {{.Status}}'
~~~

本次 1 号卡的两次独立冻结版进程停滞。第二次有显存页错误记录，详见[排除清单](evidence/handoff85/exclusions.json)。四组结果必须以同卡完整运行核对。不得跨卡补列，短测也不能补入正式样本。数值留样基于已经完成的计算，无法保证在设备中断时取回尚未产生的输出。

若要反向验证运行次序，在新的工作区重新完成第三节后，依次执行 `fp16-pv`、`frozen`、`standalone`、`bf16`、`summarize-standalone` 和 `summarize-independent`。每项都用 `run_pv_study`。同一组使用同一张空闲卡，复跑时可换卡。无需为了反序验证长期保留某张卡。

### 留下异常发生时的输入

单独运行诊断。先用 `alerts-control` 演练留样链路。它强制保存任务 #212 的第 16 层、16K 上下文，索引从零开始。核对记录里的 `control` 和 `reason`，强制留样不计入自然越线次数。

~~~bash
run_pv_study alerts-control
run_pv_study alerts-control-cpu
run_pv_study alerts-first
run_pv_study alerts-rest
run_pv_study alerts-check
~~~

两组分别为 48 题和 336 题。复检逐层使用相同的真实输入，始终把冻结版输出送到下一层。每个输出覆盖 8192 × 32 × 128 个值。对冻结版的相对 L2 ≥ 1% 时，在覆盖候选输出前保存当次 Q/K/V 整数码、尺度、物理页索引、页表、相关标定数据和两路输出。每引擎保存前三个现场，其余越线仍计数。检测到非有限值或无效分母时先尝试留样再停止。设备直接中断时可能无法导出现场。逐层比对会同步设备，所有此类日志均不参与速度或任务评分。

看 `$PV_SCRATCH/verified-alerts-{first,rest}.json` 的 `alerts`、`saved` 和 `verified-alerts.json` 的 `summary`。若有留样，运行相应的 `run_pv_study alerts-first-cpu` 或 `run_pv_study alerts-rest-cpu`。即使扫描中止，只要有完整 `record.json` 就可以对该现场复算。报告位于 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-alerts-{control,first,rest}/alerts85/cpu.json`。其中 `reference_l2` 才是同合同 PyTorch 检查，`recomputed_drift` 是对冻结版的算法偏差。原始张量保留在个人运行目录，不能提交到 Git。

### 核实原生 W8A8 能否运行

~~~bash
run_pv_study native-check
~~~

`native-check` 只读挂载模型，用官方镜像直接初始化 vLLM。命令正常结束表示已生成 `$PV_SCRATCH/native85.json`。查看 `status`。若是 `rejected-at-config`，原生 W8A8 没有完成请求，质量栏写“未取得”。若是 `loaded-needs-full-evaluation`，仍需独立完成 384 题、审核派发后才可报分。其他失败保留现场单查。

**复跑时固定镜像摘要。** 2026 年 12 月 28 日在服务器查询到 `v0.28.0-amd64-ph1-musa5.2.0` 的远程标签已从构建于 11 月 4 日的 `5c9c48d53feb…` 指向构建于 12 月 24 日的 `0498b1e0d387…`。第二节的命令按原摘要取镜像。新旧两份可共存，不能混入同一次性能对照。

可选的二次诊断用另一份官方构建。在服务器执行以下操作只读检查这份构建。先用原生镜像复测，若 `published85.json` 明确写入 `blocked-at-import`，才追加 `native-driver-check`。该步骤在临时容器内只读挂载封存镜像自带的 5.2.0 用户态库，不安装驱动，也不更改共享镜像标签。

~~~bash
other=registry.mthreads.com/mcconline/vllm-openai@sha256:0498b1e0d387fcb241861efb47f113e24cb90cd3ded3696d57b0838d45510c84
docker image inspect "$other" >/dev/null 2>&1 || docker pull "$other"
run_pv_study native-published
# 仅本次指定的导入错误，沿用同一张空闲卡
if python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "blocked-at-import")' "$PV_SCRATCH/published85.json"; then
    run_pv_study native-driver-check
fi
~~~

[封存镜像](evidence/native85.json)拦在 `compressed-tensors` 配置检查。[另一份原始镜像](evidence/published85.json)在该服务器导入阶段就遇到缺失符号。[补库诊断](evidence/driver85.json)又回到同一配置检查。上述三次都未完成题目，禁止填入任何质量分数。能力编号 31 和门槛 70 属于这条加载路径的判定，不能拿它们比较两类芯片的硬件能力。

**补齐厂商原生对照时，先确认三件事。**

1. 现有量化权重来自 `vllm-ascend/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8`，使用 `compressed-tensors`，其元数据由 [runtime-lock.json](../../backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json) 固定。要求厂商给出原生支持这个 INT8 方案的镜像摘要、模型修订和驱动配套要求。不同的模型修订、FP8 检查点或重做量化均需单列。
2. 先只读挂载模型，用 [native85.py](native85.py) 的 `OPTIONS` 和 `PROBE` 复核最小加载。保留单卡、图模式、8K 分块等原配置。不得用改写设备能力编号、注入本项目注册或覆盖 Triton 的方式通过原生检查。若改用新镜像，给它独立的版本记录与结果文件，保留本次封存证据。
3. 加载成功后，记录每层线性、MoE、Attention 实际使用的方法和权重、激活类型，确认模型没有自动转浮点。使用 [384 个输入标识](request_ids.txt)的原顺序，逐题验证 127 次重放。整组完成后再计算 EM、F1、字段命中和配对区间。与 R44 对照时在同一张空闲卡上复测两组。

仅在需要兼容性对照时运行以下命令。复用当前卡的三组独立引擎结果。兼容版加载原 INT8 检查点，在进程内补上 MUSA 注册，并用项目已有 FlagTree 编译镜像内的 INT8 线性与 MoE 代码。保留镜像 FlashAttention。此结果仅用于研究质量差异，不列作原生 W8A8 或新的速度基线。

~~~bash
run_pv_study compat-quality
run_pv_study summarize-compat
~~~

### 可选的归因实验

为区分格式和流水深度的贡献，才需要加载三组实现。**历史长时间轮换中有三次设备异常**，详见[异常和排查范围](TECHNICAL_R44.md)。只在能够查看运行情况时做这组额外实验。遇到中断立刻检查自己的日志，整组排除，勿重置共享设备。以下 `formal` 复用上面已经完成的 `bf16` 与 `frozen` 结果，切勿换卡。

~~~bash
run_pv_study formal
run_pv_study summarize
run_pv_study op-double
run_pv_study same-buffer
run_pv_study summarize-buffer
run_pv_study frozen-pair
~~~

* `formal` 在同一进程加载 candidate、previous 和 matched 三组库，按 384 个锁定输入的六种排列各 64 组运行。先测官方与独立冻结基线，确保同一物理卡和同版本环境。查看 `formal-summary.json` 与 `verified-formal.json`。
* `same-buffer` 将 previous 槽换成 FP8 双缓冲并统一写页器。查看 `buffer-summary.json`。`frozen-pair` 将真正的冻结 W8A8 与候选逐请求交替，检查 Decode 是否出现系统性漂移。
* 历史 `audit-first`、`audit-rest` 与 `verified-audit.json` 仍可复查。新一轮请用上面的 `alerts-first` 和 `alerts-rest`，防止偶发差异在重跑时消失。
* 每个任务的时延、EM、token F1、字段命中率和相对基线的配对区间均由 [stage35.py](stage35.py) 离线重算。加速比使用同卡算术平均时延之比。置信区间在域内按提示配对重抽样，不能代替不同硬件和不同日期的复核。

补充集仅作保留验证。使用另一张卡时，也应在同一张卡完成该组全部整模对照。不要与正式 384 混成一个速度结果。

~~~bash
run_pv_study extra-frozen
run_pv_study extra-pv
run_pv_study extra-bf16
run_pv_study summarize-extra
run_pv_study audit-extra
~~~

### 如何判断任务是否还在运行

可在另一个直连终端设置相同的 `FLAGOS_S5000_ROOT`、`PV_RUN`。下面只读自己的报告，只打印请求序号和配置，不打印提示、答案或环境变量。将 `name` 换成对应的步骤名，例如 `formal` 或 `same-buffer`。加载权重、编译和捕获图期间还没有样本。

~~~bash
name=standalone
dir="$FLAGOS_S5000_ROOT/reports/$PV_RUN-$name"
if test -f "$dir/exit-status"; then
    printf 'exit code '
    cat "$dir/exit-status"
fi
if test -f "$dir/worker.log"; then
    awk '$1=="sample" {n+=1; i=$2; a=$3} END {print "rows",n+0,"last",i,a}' "$dir/worker.log"
fi
~~~

起始的负编号为预热。若工作进程仍在却连续多次没有进度，先核对本次容器内的 EngineCore 和物理卡，再查看对应时间的设备错误。退出码 0 只表示进程正常退出，还要看放行检查与逐请求记录是否齐全。若有 XID、非有限输出或摘要不合，不把中断前的记录并入有效样本。只处理本次运行的容器。恢复后使用独立运行前缀，按同一组输入完整复测。

## 五、定位瓶颈并开发下一版

~~~bash
run_pv_study op-trace
run_pv_study trace
run_pv_study trace-triple
run_pv_study slope-build
run_pv_study slope
run_pv_study staging
run_pv_study clocks-build
run_pv_study clocks
export PV_MCU="$FLAGOS_S5000_ROOT/developers/pv31-20261227-58cbe8b/counters/pkg/opt/moore-threads/moore-perf-compute/1.3.0"
run_pv_study counters
run_pv_study counters-suffix
run_pv_study counters-double
run_pv_study counters-double-suffix
~~~

`trace-triple` 对照 FP8 三缓冲和 FP16 双缓冲。`slope-build` 在独立子目录生成改变矩阵次数的诊断核，`slope` 用它们验证边际成本。删算和重复矩阵均不接入整模。`trace` 在双缓冲两臂无插桩计时结束后，另开一次追踪。硬件计数由已有的 Moore Perf Compute 1.3.0 采集。换主机时请指向现有工具目录，勿改驱动。局部时钟探针有自己的 ABI 和扩大过的写回空间，仅通过 `clocks` 启动。串行探针会排空流水，禁止用它的比例拆分生产核墙钟。若固定样本需要排查同一提示在不同运行中的波动，可运行 `run_pv_study fixed-scan 212 16`，它额外执行 30 轮三路诊断，单独留存输出摘要和参考范数。

开发时只改一项。在个人分支对 [generate.py](generate.py) 添加独立变体名，保留当前组合。主核的关键代码在 [skew37.py](skew37.py)、[stage22.py](stage22.py)、[coef32.py](coef32.py)、[pack32.py](pack32.py)。若只改尾部则检查 [causal32.py](causal32.py) 和 [boundary.py](boundary.py) 的成对生成。物理缓存约定在 [runtime.py](runtime.py)，逐层策略在 [v_policy.py](v_policy.py)。更改算法时先修订 [reference.py](reference.py)。在新的 scratch 中重编、做逐位或同合同检查，确认和整模加载的是同一份库，再评估整请求。不得把诊断性删算、错位读写、非有限输出或偶发逐位不一致的内核接到 vLLM。

若需要退回冻结配置，重新启动 `frozen` 入口即可，使用新的运行前缀并重新核实没有研究版调用。交接脚本不替换任何公共库。

## 六、可选研究和可靠性检查

下面的诊断需要先完成上面的 `capture-all`、`op-double` 和 `seal`。不要将诊断结果和 384 条的正式评测相加。

~~~bash
run_pv_study stress
run_pv_study stress-request
run_pv_study budget-screen
run_pv_study budget-capture
run_pv_study budget-cpu
run_pv_study op-budget
run_pv_study budget-reference
run_pv_study budget-run
run_pv_study summarize-budget
~~~

* `stress` 在所有工作区两端加保护值，逐次对照显式同步版本。`stress-request` 对编号 324 的原输入循环三种调度，各重复 18 次。2 号卡[第一次](evidence/fault52.json)、[第二次](evidence/fault76.json)和 7 号卡[第三次](evidence/fault83.json)故障均发生在三种配置轮换的长任务，XID 1000005，固件自动恢复。未能定位到具体指令。当前优先分别启动单配置引擎，勿用中断的任务接续统计。遇到相似情况保留 worker 日志、最后一条完整样本、进程和驱动事件。整组作废，只处理自己的容器，勿复位共享设备。更换运行前缀后从头重跑。
* R51 只更换前缀范围标定，候选和对照必须加载相同历史和尾核、相同写页器。CPU 先独立验证 15 组共 503,316,480 个值。启动前还会检查 135 个层块、实际动态库和标定代码摘要。`budget-summary.json` 中 r44 为默认，budget 为实验方案。与 832 条固定验证集隔离。
* `run_pv_study suite-budget`、`run_pv_study suite-budget-cpu` 依次重算 R51 的 192 个层块。若机器空闲核足够，也可用 `budget-stripe 0` 至 `budget-stripe 3` 四组与 `budget-merge` 代替 CPU 步骤。完成 `op-budget`、`budget-capture`、`budget-cpu` 和 `budget-reference` 后，再运行 `run_pv_study budget-extra` 或 `run_pv_study budget-lookup`。前者需已有同卡 `extra-bf16` 和 `extra-frozen`，交替比较 R51、R44，仍使用相同的 832 条任务。后者先要求本卡已完整运行 `op` 和 `retrieve-new`，再单独启动只运行 R51 的引擎，从头生成 768 道检索题，与 `retrieve-new` 的同卡 R44、冻结结果逐条配对。[汇总入口](single83.py)还核对题序、动态库、写页器、标定程序与环境。仅用于质量，没有混合计算时延。这两步只检查同一版校准能否迁移，没有在验证集上再拟合。
* 完成 `capture-all` 后，使用同一套投影输入依次运行 `run_pv_study boundary-all`、`run_pv_study rounding`、`run_pv_study routes-all`，待上一容器释放设备后再运行下一条。第一步复原 Norm 和 RoPE 后的 BF16 输入，独立记录旧写页器与整模融合写页的差异。第二步在 CPU 用 FP32 除法和最近偶数舍入核对所有码值、尺度。第三步对 48 层各 4 个上下文长度从 QKV 就绪开始计时，使用本分支的补偿除法。各长度独立对照的 48 个层块来自同一提示，不能当作 48 道独立题。
* 运行 `run_pv_study routes-all-check` 前，确保 `suite-all`、`suite-budget` 的 CPU 对拍均完成。它把定时输出逐个链接到上述整模写页和两份 PyTorch 参考，再计算配对区间。若使用自采集的投影，上述所有命令必须指向同一套文件。不要用另一条提示的摘要核验。
* 若复查舍入差异，分别运行 `run_pv_study division` 和 `run_pv_study division-image`。前者在 W8A8 环境中另编译一个只做浮点除法的 MUSA 核。后者只在新容器进程里移除覆盖包路径，使用原镜像。复查旧入口时先运行 `run_pv_study routes-all-old` 和 `run_pv_study boundary-cpu`，再运行 `run_pv_study routes-all-old-check`。也可以在有足够空闲 CPU 时依次提交 `boundary-stripe 0` 至 `boundary-stripe 3`，最后 `boundary-merge` 代替单次 `boundary-cpu`。不要把未经补偿的独立写页当作整模写页。
* `run_pv_study start-extra` 使用与 `extra-pv` 相同的 832 条输入。原三层保护版 R30 与 R44 同一个进程中按 AB、BA 交替，自然生成完整的 128 个 token。先做同卡 `op`。计时关闭 profiler 和分步采集。结果按提示配对，复查对起点版本的 Decode、Prefill 和全请求时差。
* 检查请求间切换实现对 Decode 的影响时，先完成同卡 `formal`。接着依次运行 `run_pv_study bracket-start`、`run_pv_study bracket-current`、`run_pv_study bracket-finish` 和 `run_pv_study summarize-bracket`。三段分别独立启动 R30、R44、R30，每段 4 次预热、384 条正式生成。三次的日志都使用单独插槽名 `candidate`。[验证器](isolate82.py)以原三臂的单测和动态库摘要鉴别实际配置，检查 R30 未加载新写页器，R44 使用新写页器。结果在 `verified-bracket.json`，前后两次 R30 也要各自报告，不能把重复测量当成独立题目。
* `run_pv_study steps` 单独诊断冻结与 R44 的 64 对 Decode 图内和图间时长。需要宿主机 mthreads-gmi 支持采样。该模式额外记录设备事件和时钟，不支持正式计时。
* 若要进一步区分本轮起点和 FP8 格式自身对 Decode 的影响，运行 `run_pv_study steps-baseline` 和 `run_pv_study steps-double`。各取主批前 96 题，六种次序轮转，各 127 次 Decode 图重放。前者需要同卡的 `op` 放行，后者需要 `op-double`。两项都插入了设备事件，结果只用于解释 Prefill 切入 Decode 时的短时波动。
* `run_pv_study joint-first` 后接 `run_pv_study joint-rest`，在阶段 384 条的每个激活层同时执行冻结、匹配浮点、R44 和 R51，并将冻结输出送入后续层。先使用 `budget-capture` 和 `budget-cpu` 生成本地的标定验证。若出现单层块超限，会将至多六组量化后 QKV 保存在该次任务的独立目录，勿提交张量。
* `run_pv_study retrieve-old` 和 `run_pv_study retrieve-new` 各自同卡，分别使用原有 192 条检索题和 768 条新种子。每题在一个引擎里轮转三个配置。需要在所选卡上先做 `op`。两项只保存评分，不进入主时延表。原题与新增题不可合并冒充独立验证。
* 成对使用 `counters` 与 `counters-suffix` 复测三缓冲，`counters-double` 与 `counters-double-suffix` 复测同级双缓冲。每组同时记录匹配的 FP16 路径。计数器重放会扰动时长，保留原始计数字节和工具版本。不要把各次重放的时间相加后当作正式时间。
* 若怀疑某题的算法误差，先用 `run_pv_study witness-short` 和 `run_pv_study witness-short-check` 单独运行编号 212 的输入。更严格的检查是在原 `audit-rest` 所用的物理卡上跑 `witness-rest`、`witness-rest-check`。完整检查保留原先 336 条提示的顺序和 2 次预热。从第 212 号输入第 16 层的三个长块分别取出 QKV、冻结输出、当前输出和同调度浮点结果。该层额外复算在取得原始结果后才触发。若有该卡原来的 `audit-rest.jsonl.gz`，脚本还会校验输入、前序、基准范数差异。CPU 在私有数据上重算全部 32 个头。输出仅用于数值研究。含激活的 `witness73` 目录禁止提交，保存汇总和摘要即可。
* `run_pv_study query-guard` 使用已分析的 192 条原题。O 投影前，最后 128 行或最后 8,192 行用同一隐藏态下额外计算的 FP16 结果。它复用 `op` 放行的两套库，在同一次前向中重复算部分 Attention。该步骤通过 `--query62` 启用，仅用于归因，不会进入正式时延。
* `run_pv_study twin-check` 要求已运行同卡的 `op-double`。逐层附跑另外一套缓冲实现，交换主路径各覆盖 384 条。检查 `verified-twin-check.json` 的 `changes`，每行依次是主路径序号、输入编号、总 KV 长度、层号和 BF16 位模式不同的元素数。这个操作每次执行两个 Attention，不能与常规指标比较速度。
* `run_pv_study phase-screen` 只使用 CPU，依赖 `capture-all` 的 45 个活跃层 × 3 个长度的原始输入。按首段计算四组 V 步长，抽取 128 个常规位置和最后 32 个位置估计误差。只用于验证标定假设。
* [技术说明](TECHNICAL_R44.md)中给出了真实时间、非计时诊断和纯数值模拟的区别。每轮的非默认配置、舍弃理由见 [研究记录](LOG.md)。

## 七、无卡复核研究记录

从仓库根目录使用 Python 3.10 或更高版本、NumPy，不需要模型、设备、SSH 凭据或已编译动态库。保留 Python 断言，不加 `-O`。以下命令从分支内去掉文本和张量的逐请求结果复算，不能代替在目标设备重跑。

~~~bash
p=research/s5000_pv
python3 -B "$p/test_review44.py"
python3 -B "$p/test_close85.py"
python3 -B "$p/review44.py" --resample
python3 -B "$p/close85.py" --extras
python3 -B "$p/tables85.py" "$p/evidence/acceptance85" --check
python3 -B "$p/report44.py" --check
python3 -B "$p/overview44.py" --check
python3 -B "$p/flow75.py" --check
python3 -B "$p/quality44.py" --check
python3 -B "$p/brief44.py" ../S5000-R44.html --rev "$(git rev-parse HEAD)"
python3 -B "$p/export44.py" ../S5000-R44-tables
python3 -B "$p/export44.py" ../S5000-R44-tables --check
~~~

两组测试使用临时副本，验证错误派发、单算子与整模不同卡、错列、W8A8 臂间 Triton 版本不一致、层块缺失或样本错配会被拒绝。研究记录验证程序重新核对单测与整模的动态库签名、调度、实测输入和保护层，重算配对统计。然后核对分项表、速度图、流水图和质量图，在上级目录生成一份浏览器可直接打开的离线报告，页面内可以切换同卡对照和题集。点击底部链接才会访问 GitHub。若使用无 Git 元数据的离线包，省略 `--rev` 或显式传入包内记录的完整提交号。开发时可以用 `--available` 查看已有结果，正式验收若清单缺失则不能通过。

本次交接以 [close85.py](close85.py) 及 [tables85.py](tables85.py) 为准。前者用逐题日志重建完整四组独立引擎的同卡配对，以及另一次已完整结束的 BF16 对 R44 两组对照，复核累计派发、镜像、写页器、回退、捕获、失败排除记录、按相邻请求分组的统计和同一 R44 的重复生成差异。后者核对正式交接表，若要另外导出一份，在新目录运行 `python3 -B "$p/tables85.py" ../S5000-independent`。兼容 INT8 仅在质量表出现。

此前的[表格导出](export44.py)使用新目录。若目录已存在，用 `--check` 验证，或改名后重新导出。CSV 内数值均带单位表头，行内按同一物理卡和同题配对。

* `latency.csv` 分列给出 Prefill、Decode 和整请求。查看主批时选 `stage44-summary.json`，只看 FP8 格式收益时选 `cross44-summary.json` 或 `same78-summary.json`，同时选择 FP16 双缓冲与 FP8 双缓冲。净省为基准减候选，加速比为基准均值除以候选均值。
* `quality.csv` 以百分点报告候选减基准，含 768 道新检索题。多次执行同样的题目不会增加独立样本量。查看分任务去重结果时选择 `domains72.json`。
* `attention.csv` 共 192 行，同一输入分 4 个长度、48 层，给出单测卡上的原始中位时延和两种 L2 百分数。同合同 PyTorch 结果通过输出摘要与计时结果关联。对各层中位数求和后再相除，不要直接平均逐层倍数。

切换到本人新构建的二进制后，先针对本次构建生成放行资料。研究记录里保存的摘要用于回查当时的加载路径，不能拿来给新制品放行。各历史板卡编号只标识当次同卡对照。不要为追求完全相同的时延去占用他人的卡。
