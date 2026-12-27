# S5000 混合精度 PV 交接草稿

> 请从 [R44 研究交接手册](HANDOFF_R44.md) 开始。下文保存历史版本的复跑入口，前半部分的 22 层保护不再是当前推荐。

适用分支为 `research/pv-quant-s5000`。先看[研究结果](RESULTS.md)与[逐步数据流](METHOD.md)。冻结手册中的旧 bundle 只有原版，请单独获取本分支。下面是本机示例，改为自己的目录名和分支名再执行。

~~~bash
git fetch origin refs/heads/research/pv-quant-s5000:refs/remotes/origin/research/pv-quant-s5000
git worktree add -b work/s5000-pv-your-id ../s5000-pv-your-id origin/research/pv-quant-s5000
cd ../s5000-pv-your-id
git rev-parse HEAD
~~~

从 [冻结交接手册](../../docs/s5000-owner-quickstart.md) 的 ddcac941 延伸。当前分支研究范围为 Qwen3-30B-A3B-Instruct-2507 的单请求长 Prefill。运行脚本不会替换冻结库。进入研究版需要同时设置两条候选路径，撤销后重新启动原手册的运行命令即可回到冻结状态。

### 先选对要复跑的版本

本次推荐 **保护 22 层**。与 7 层快版共用同一批核，仅改变按层选择。要测推荐方案，用 `study-guarded` 进行开发对照，用 `eval-pair` 的 `guarded.jsonl` 核验正式结果。要采集投影，仍需执行 `study`。脚本名中的 `fp` 与下表的 FP16 均指 PV，QK 保持 INT8。

| 目标 | 开发入口 | 384 条正式结果文件 | 每请求混合 / 浮点调用 | 同卡参考整请求 |
|---|---|---|---:|---:|
| 官方 BF16 | control | eval-bf/requests.jsonl | 官方入口 | 5.35029 s |
| 冻结 W8A8 | study 中 frozen | eval-w/requests.jsonl | 原 FP16 PV | 3.62690 s |
| 新调度浮点 PV | study 中 matched | eval-matched/requests.jsonl | 0 / 192 | 3.29016 s |
| 保护 7 层 | study 中 candidate | eval-pv/requests.jsonl | 123 / 69 | 3.22350 s |
| 保护 22 层 | study-guarded 中 candidate | eval-pv/guarded.jsonl | 78 / 114 | 3.25419 s |

正式结果文件位于 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-` 加上表中路径。表中秒数来自同卡的 384 条不同提示，不能拿开发入口的单一提示做逐数匹配。另见[逐请求统计和下游分数](TABLES.md)。每次正式运行都要验证对应的派发次数。7 层方案在 384 条上使用 47,232 次混合路径，22 层方案使用 29,952 次，两者都重放 48,768 步 Decode 图。正常计时有波动。若速度或精度明显偏离，先核对每条记录的 `worker.pv.used`、`worker.pv.fp_used`、两对二进制摘要和 `graph_replays`。

## 1. 新成员上手

在自己的工作目录里从 `origin/research/pv-quant-s5000` 新建个人 worktree 和独立分支。请保留服务器上原来的镜像、只读数据和其他人的容器。只用直连 SSH 登录，凭据由本地客户端管理。若服务器不方便访问代码托管站，用本地 `git archive` 将个人提交传到服务器的空目录，记下提交号。不要把密码、私钥或桌面文件放进工作目录。下述命令均在 S5000 服务器上、自己的仓库根目录执行。

先按原手册检查宿主机、锁定镜像、模型和 overlay，做 BF16、冻结 W8A8 和未改源码的历史段 A/A。研究版依赖相同的源码包、原始动态库、原始实机输入与编译头文件。每一组 A/B 选同一张空闲卡，各轮可以换卡。整模正式评测的各组 384 条对照需使用同一张物理卡。若当时不空闲，等它空闲后再继续同组对照。脚本启动独立的临时容器，无需在公共环境安装 Python 依赖。

~~~bash
export FLAGOS_S5000_ROOT=/data/flagos-qwen3-s5000
export PV_REV=26 PV_DEV_SCAN=24
mthreads-gmi
read -rp '选择一张计算和显存均空闲的卡 ' GPU
export GPU
umask 077
mkdir -p "$FLAGOS_S5000_ROOT/developers"
export PV_SCRATCH="$(mktemp -d "$FLAGOS_S5000_ROOT/developers/pv.XXXXXXXX")"
export PV_RUN="pv-$(date +%s)"
r=research/s5000_pv/replay.sh
printf '%s\n' "$PV_SCRATCH" "$PV_RUN" "$GPU"
~~~

记下本次的 `PV_SCRATCH`、`PV_REV` 与 `PV_RUN`，重连后沿用。如果要复现早先的 1.627× 结果，另建目录并设 `PV_REV=17 PV_DEV_SCAN=12`。每套候选用全新目录与名称，不要覆盖旧证据。启动前用 `mthreads-gmi` 看空闲情况，刚退出容器时利用率指标可能滞后数秒。脚本检查失败会退出，无需操作别人的进程。原始测试样本和激活张量仅在服务器保存。

## 2. 先单测再整模

~~~bash
bash "$r" build
bash "$r" ir
bash "$r" test-pv
bash "$r" test-fp
bash "$r" seal-pv
bash "$r" seal-fp
bash "$r" op
~~~

- `build` 使用原交接的 history.sh 提取和编译。历史段分别构建 FP8 和 FP16 的快速核及显式同步参考核。另构建 2 个因果尾核，共 6 个。原生核由 mcc 针对 mp_31 编译，Triton 仅用于标定、暂存等步骤。
- `ir` 验证重新生成的 MP31 LLVM IR。第 26 版稳态迭代要看到 `QK commit PV commit wait1 exp exp exp exp wait0 vote`。FP8 另有四组打包。机器指令的最终调度仍需通过真机测量。
- `test-pv` 在 8K 新 query、32K 总 KV 的第 47 层实机数据上比较冻结、显式同步和部署版，检测逐位稳定性和 V 暂存。 `test-fp` 覆盖 6 组形状和层，包含首块、敏感层。两步各要求 256 次压力重放。正式单算子需要再做包含写页的对比。
- `seal-pv` 和 `seal-fp` 在同一服务器 CPU 上用 PyTorch 对全部 32 个头、33,554,432 个 BF16 输出做独立对拍。检查合格后才生成 `attention.json`、`fp.json`，绑定两套历史核、两套尾核、Python 实现及对拍结果。源码或二进制变化需重新验证。不要手改清单。
- `op` 用旧交接中已量化的动态码和尺度重建共同的投影后输入，比较 FP16 MATE、冻结和候选，并做同合同 CPU 参考。只做快速回归时到这里即可。接下来的 `projected` 使用原始投影，作为更严格的单算子结果。

## 3. 在整模中验证调用，也用它提取原始投影

~~~bash
bash "$r" study
bash "$r" study-guarded
bash "$r" projected
bash "$r" reference-post
bash "$r" capture-suite
bash "$r" reference-suite
bash "$r" ranges
bash "$r" routes
bash "$r" control
python3 -B research/s5000_pv/verify_stage.py \
  --control "$FLAGOS_S5000_ROOT/reports/$PV_RUN-control/requests.jsonl" \
  --study "$FLAGOS_S5000_ROOT/reports/$PV_RUN-study/requests.jsonl" \
  --expect-protected 7 --out "$PV_SCRATCH/replication.json"
python3 -B research/s5000_pv/verify_stage.py \
  --control "$FLAGOS_S5000_ROOT/reports/$PV_RUN-control/requests.jsonl" \
  --study "$FLAGOS_S5000_ROOT/reports/$PV_RUN-study-guarded/requests.jsonl" \
  --expect-protected 22 --out "$PV_SCRATCH/replication-guarded.json"
~~~

`study` 自动设置 `S5000_ATTENTION_FROM` 和 `S5000_GUARD_FROM`。使用同一个 32K 提示，输出为贪心自然生成。6 次预热，每种实现计时 12 次，冻结、同调度 FP16、混合 FP8 三条路径往返交替。另做 1 次同输入逐层比较、24 条独立开发样本、1 次原始投影采集、1 次独立 trace，全部排除在计时外。查看 `$PV_SCRATCH/study.json`、`study-scan.json`、`study-trace.json`。日志位于 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-study`。相对偏差检查时把冻结版输出传到下一层，避免将前层误差传播混入本层误差。

`study-guarded` 用同一组已验证的库复跑保护 22 层的候选，结果写到 `guarded.json`、`guarded-scan.json` 和 `guarded-trace.json`。它不再重复采集投影。两条 `verify_stage.py` 命令分别按具体的层号、实测卡、请求摘要、实际调用和 127 次图重放进行核验。只要新建的 `PV_RUN` 还没有执行过 `study`，就不能直接执行依赖投影的步骤。

`projected` 先核对写回器的 QKV 码和尺度，再对两种计时边界做图重放。第一种从已完成 QK Norm 和 RoPE 的 QKV 到输出，包含双方写页与自研动态量化、标定、暂存和归并。第二种从未做 QK Norm 的真实 BF16 投影开始，使用原有融合写回器，只比较三种自研实现。两者都重新计算首块标定，因此尾块的独立测试比整模复用元数据的做法保守。在首块之后，第 47 层对两种方案都启用 FP8，第 26 层只有 7 层保护版启用 FP8。22 层方案在第 26 层用同调度 FP16 PV。`reference-post` 对第一种边界重新编码输入，对第二种边界读取与整模逐位一致的写回结果，分别运行 PyTorch 全量参考。后者检查从物理量化缓存到最终输出的实现误差。

`capture-suite` 在第 0、23、26、47 层分别回放 8K、16K、24K 和 32K，总计 16 个浮点输出和 6 个混合输出。覆盖两套保护策略实际会选用的入口和同调度全浮点 PV 对照。每次都对照 6 次清空输出及状态后的图重放，并在后两块验证复用的标定表。`reference-suite` 只占用 CPU，按实机物理页和 Q 码对每个输出的全部元素独立验证，逐个要求相对 L2 低于 1%。最后用 `python3 -B research/s5000_pv/contract_suite.py verify "$PV_SCRATCH/contract-suite/reference-suite.json"` 复核覆盖和最大的单次偏差。

`ranges` 在服务器 CPU 处理 16 个投影快照，检查暂存 V 的表示范围、指数重定标之前的上界。这个检查覆盖当前样本，不构成对任意输入的数值保证。 `routes` 额外核对厂商 FP16 和 BF16 分页、连续化后的 Attention 和实际派发。主比较使用 `pv`，它计入一次完整前缀标定。`pv_reuse` 模拟整模中第三、四块重用第二块标定结果，只有先验证两次标定所用前缀、尺度和输出完全一致才会给出这个附加读数。`control` 采集 24 条同提示的官方 BF16 自然生成，只用于观察跨进程复现性。它和 `study` 都只含一条不同的提示，不能用于推断下游精度。

独立编译验收时可参照[7 层复跑记录](evidence/fresh26-meta/replication.json)和[22 层复跑记录](evidence/fresh26-meta/replication-guarded.json)。在另一张单卡上，BF16 中位数为 5.35173 s，7 层和 22 层候选分别为 3.22873 s 和 3.25244 s。推荐方案的混合增量应按同进程的 matched 和 candidate 相减，本次独立复跑为 35.65 ms。不要将 384 条正式均值与单提示中位数直接相减。

## 4. 自然生成与 384 条下游评测

正式对照各组同卡、同输入、同顺序。每条输入 32,768 个 token，输出 128 个，贪心自然生成，EOS 后继续生成至满 128 个，评分按首个 EOS 前文本。TP=1，8,192 分块，64 token 物理页，并发 1，禁用前缀复用。沿用原配置 `FULL_DECODE_ONLY`，Prefill 为普通分块发射，Decode 的 127 步均须命中 MUSA Graph。不得使用增大分块、强制输出 token、打开 profiler 或缩短请求的结果替代。

本次实测的输入包在同机 `$FLAGOS_S5000_ROOT/developers/pvq26/inputs`，仅限有权限的组员只读挂载。脚本不依赖这个目录名。若迁移服务器，复用天垓 5faa5c0 对应的 `fresh1/inputs`，保留 manifest.json 与 block00、01、08、09、10 共五个 JSON。在 `PV_INPUTS` 下保持同一层次。不要把原始语料或真实激活提交到 Git。每个任务的 prompt 和评分规则由 [cases.py](cases.py)、[qa.py](qa.py)、[lookup.py](lookup.py) 固定。启动时校验 tokenizer、样本文件和 [384 个输入摘要](request_ids.txt)。

~~~bash
export PV_INPUTS="$FLAGOS_S5000_ROOT/developers/pvq26/inputs"
bash "$r" eval-bf
bash "$r" eval-w
bash "$r" eval-matched
bash "$r" eval-common
bash "$r" eval-pair
bash "$r" stats
~~~

- `eval-matched` 让 192 次 Prefill Attention 均使用当前调度的浮点 PV，QK 和物理 KV 保持 INT8。与冻结版的差异衡量调度、Softmax 等共用改动。
- `eval-common` 从六个分片各取 8 条固定任务提示。在同一前向内，按每层同一份 QKV 重放冻结、同调度浮点和混合路径，向下一层只传第一次冻结输出。每层还对相同输入重复运算检查稳定性。在宿主机用 [one_compare.py](one_compare.py) 合成两套保护策略在 48 层、4 块上的偏差，输出 `$PV_SCRATCH/common.json`。只记录数值偏差，排除在整模速度和任务评分之外。若需复查早期不同前向之间的波动，可额外执行 `eval-layers`。两次前向即使提示相同，也可能得到不同的中间激活。
- `eval-pair` 从同一个 vLLM 进程跑两种保护范围，按请求交替 A→B 与 B→A。每条 32K 提示均重新处理，写出 `requests.jsonl` 和 `guarded.jsonl`。`requests.jsonl` 是 7 层保护，`guarded.jsonl` 是 22 层保护，额外 15 层只由第 17 版开发集上单处 L2 超过 0.5% 的规则确定。加载的 4 个库保持相同。
- 要只复跑 7 层保护一组，可以用 `eval-pv` 代替 `eval-pair`。两者写相同目录，不能在同一 `PV_RUN` 下重复调用。复跑早期版本时可以省去 `eval-matched` 和 `eval-common`。独立检查 22 层保守方案的三路速度和 trace 用第 3 节的 `study-guarded`。

每条模型命令应完成并退出后再执行下一条。脚本按 `PV_RUN` 保存独立的报告与编译缓存，每次开始前重新确认物理卡空闲。复跑失败时使用新的运行名称，先看 `worker.log` 和 `exit-status`。各个进程分别启动，速度区间仅反映本轮样本的离散性，硬件状态变化需用另一次同卡对照检查。没有可用的官方原生 W8A8 对照时，明确标注 `eval-w` 为冻结的自研 W8A8 + 浮点 PV。[该镜像原生入口报错](evidence/native-failure.txt)来自 compressed-tensors 的设备能力检查。

`stats` 在宿主机用 Python 3 和 NumPy，写入 `$PV_SCRATCH/stage.json`。它检查逐请求输入、派发与图重放。整请求为 generate 墙钟，Prefill 从调度至首 token，Decode 从首 token 至末 token，TPOT 为 Decode 除以 127。前两段之和比整请求少量的差值来自边界外的引擎调用。主结果用基线总时间除以候选总时间，另给中位、P95 及 6 个子集。三项分数分别为双跳问答和单段问答的精确匹配率与 token F1、8 字段检索的整条精确匹配率与逐字段命中率。置信区间用相同请求索引按任务和子集分层配对重抽 20,000 次。

### 补充检查冻结版重复性

两次独立运行即使输入相同，模型中间状态也可能略有不同。另起相同配置的冻结进程，用新的运行名称保留第一次结果。重复批次只用于检验结论的敏感度，不替换原始基线。执行前保留同一张卡和相同的 `PV_INPUTS`。

~~~bash
reports="$FLAGOS_S5000_ROOT/reports"
PV_RUN="$PV_RUN-aa" bash "$r" eval-w
python3 -B research/s5000_pv/stability.py "$PV_SCRATCH/stability.json" \
  --frozen "$reports/$PV_RUN-eval-w/requests.jsonl" \
  --repeat "$reports/$PV_RUN-aa-eval-w/requests.jsonl" \
  --matched "$reports/$PV_RUN-eval-matched/requests.jsonl" \
  --pv "$reports/$PV_RUN-eval-pv/requests.jsonl" \
  --guarded "$reports/$PV_RUN-eval-pv/guarded.jsonl"
~~~

本次[冻结复跑记录](evidence/stability26.json)中，第二批比首次多用 1.47 ms，5 条完整输出改变，EM 判定逐题相同。首次均值 3.62690 s、复跑 3.62837 s。报告应同时保留原始对照和重复性检查。

### 复算本分支的评测附表

在含完整证据的本分支，执行下列离线检查。换成个人新实验时，使用上面生成的 `stage.json`、两套 `*-trace.json` 和 `stability.json` 作为输入即可，不改已有证据。只跑过主实验时可省略 `--repeat`。

~~~bash
p=research/s5000_pv
e="$p/evidence"
python3 -B "$p/verify_stage.py" --version 26 --check-stats
python3 -B "$p/report_tables.py" "$e/stage26.json" "$PV_SCRATCH/TABLES.md" \
  --trace "$e/mdl26-trace.json" --guarded-trace "$e/mdlguard26-trace.json" \
  --repeat "$e/stability26.json"
~~~

## 5. 继续开发

1. 新建自己的实验目录与个人分支。先记录提交号、镜像、配置和设备。每次只改变一个因素，保留当前脚本里的三路对照和部署检查。
2. 先按 [serving.py](serving.py) 看 vLLM 实际派发，再看 [runtime.py](runtime.py) 的页准备、[generate.py](generate.py) 的历史核和 [boundary.py](boundary.py) 的因果尾核。调整分块时要同时对齐 480-query 分界、64-token 页、状态布局和保护页。改舍入、中心化或保护策略时同步更新 [reference.py](reference.py)。
3. [replay.sh](replay.sh) 顶部的 e、g、et、gt 是两套历史和尾核。维护匹配的显式同步对照，保留 INT8 动态物理 KV 和 Decode 入口。更换二进制后，重新执行 test、seal、study。注意封存路径不会自动采用其它实验代码。
4. `bash "$r" orders` 需要先执行 `study`，可复测另外 5 种历史核任务顺序。`bash "$r" clocks` 构建独立的时钟探针，`bash "$r" tail-cost` 构建删减计算的因果尾核，只用于分析。插桩和删减计算的内核均不能挂入整模。优先根据完整请求差分来选方案，探针会改变寄存器和流水行为。核心计算较快而整模没有收益时，先排查命中、额外重排和上下文长度。
5. 分别记录与同合同 PyTorch 的误差、与冻结 FP16 PV 的算法偏差、下游任务分差，缺一项时要明确标注。默认候选和回退路径均需在同卡图模式下测量。更新个人分支即可，不要更新冻结分支。

## 6. 单独复现 FP8、INT8 的增量

这是第 28 轮研究对照，沿用第 26 版的浮点控制组。**不改变第 26 版交接默认值。** 先按第 1 至 3 节在个人目录完成第 26 版的两套库封存和 `study`，确认保存了第 26、47 层真实投影。保持原来的 `PV_SCRATCH`、`PV_RUN`、`GPU`、`PV_REV=26`。按顺序执行以下命令，每条成功退出后继续。每次成对复测应使用同一张空闲卡，容器退出后等待显存与利用率均归零。

~~~bash
bash "$r" formats-build
bash "$r" formats-ir
bash "$r" formats-op
bash "$r" formats-seal
bash "$r" formats-post
bash "$r" formats-fp8
bash "$r" formats-int8
~~~

- `formats-op` 在 BF16 QKV 上比较同调度浮点、FP8、INT8 三个定标方案和 FP8 归约变体。以 `tight28.json` 中的整次重放为准。分段各自独立重放，不能直接相加。
- `formats-seal` 使用生产写页器的量化结果，比较有无显式同步的两版 INT8 narrow，检查重编码、全部输出和二进制。只有 narrow 参加整模实验。另两种 INT8 定标只参加单测。
- `formats-post` 读取同一原始投影，重新归一化、做 RoPE 后从 BF16 重量化，再用 CPU PyTorch 检查第 47 层全部元素。两种输入边界分别与各自参考对齐，禁止交叉核对输出哈希。
- 两条整模命令各自轮换冻结、同调度 FP16 与候选。每条使用 6 次预热、1 次不计时扫描和 36 次正式请求。每种实现重复同一输入 12 次，按真实模型输出进行 128 步生成，不是 12 个独立任务。两种候选均保护第 0、4、14、22、23、24、25、45 层以及首块。检查 `$PV_SCRATCH/formats-fp8.json` 与 `$PV_SCRATCH/formats-int8.json` 里的 `modes` 和 `layers`。相对各自 `matched` 比较，勿混用两轮的背景波动。

仓库内的归档可用 `python3 -B research/s5000_pv/verify_formats.py` 离线复核，见[实验结论](FORMATS.md)。实际输入只留在服务器的个人实验目录。

## 7. 复现 FP8 V 中心与尺度对照

沿用第 26 版构建，设置 `PV_REV=26`。复现时只需一张卡顺序执行各项。先完成原来的 build、封存与 study，后者保存第 0、23、26、47 层的投影。使用第 4 节的同一套 `PV_INPUTS` 做多请求评测。请用个人 `PV_RUN` 和 `PV_SCRATCH` 路径，全程保持 8192 分块。

~~~bash
bash "$r" center-op
bash "$r" center-range
bash "$r" eval-center
bash "$r" eval-sensitive
bash "$r" eval-range
bash "$r" eval-eight
bash "$r" eval-v-pair
~~~

1. `center-op` 比较同调度 FP16、原 FP8 标定、单阶段均值与零中心、固定尺度。读取 `$PV_SCRATCH/op29.json`。完整图计时包括从真实 RoPE 后 QKV 开始的本块量化和写页。`.cal` 是独立标定，`.reuse` 模拟复用已有标定表，对照浮点组不执行这两项。
2. `center-range` 用模型已写好的物理码扫尺度。查看 `clip29.json`、`hr29.json` 和 `hr29.tensors/*.32heads.json`。最后一个文件是第 23 层 32K、16 倍 V 尺度的全量 CPU PyTorch 对拍。此阶段的时延不含当块 QKV 写入，不与第一步绝对值混算。
3. 三项逐层诊断只把冻结输出交给下一层，不采集整模时间或任务得分。`eval-center` 和 `eval-sensitive` 分别扫描原 7 层保护配置之外的 41 层和这 7 层。`eval-range` 只检查 8 个敏感层。不同进程分开加载，跨进程按提示配对，单次诊断内各方案共享完全相同的 QKV。
4. `eval-eight` 在 384 条完整请求上保护 0、4、14、22、23、24、25、45 层。`eval-v-pair` 先核验第 23 层对拍与候选库，再用前 64 条输入轮换两个配置。第一组对第 23 层改用 16 倍尺度 FP8，第二组对该层继续用 FP16。模型结果位于 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-<命令名>/`。第二组用 `guarded.jsonl`，其它用 `requests.jsonl`。保护名单按零起始层号。

离线复核归档只需要 Python 和 NumPy。每条命令会重算一份 JSON，`--out` 可指定新的输出位置。

~~~bash
for action in check layers sensitive range natural pair; do
    python3 -B research/s5000_pv/center_analysis.py "$action"
done
~~~

用自己的新数据时通过 `--folder` 指向个人证据目录。按顺序将三个逐层诊断的请求记录用 gzip 压缩成 `center29.jsonl.gz`、`sensitive29.jsonl.gz`、`range29.jsonl.gz`，另外三份整模记录为 `nat8r29.jsonl.gz`、`centerpair29.jsonl.gz`、`centerpair29-guarded.jsonl.gz`。`check` 和 `pair` 还依赖 `hr29.json` 与 `hr29.tensors` 下的对拍 JSON。`natural` 需要同卡同版本的 `natbf`、`natw`、`natmatched26`、`nat26`、`natguard26` 五个基线压缩文件与 `common26.json`，不可用其它卡的数据替代。

## 8. 复现以 8 层保护为起点的分层 FP8 实验

沿用第 26 版构建与封存步骤。先完成 `study` 和 `center-range`，保留同一 `PV_RUN`、`PV_SCRATCH` 和 `PV_REV=26`。整模任务的 `PV_INPUTS` 需按上文准备。每步使用空闲单卡。运行前确认该任务名称未使用，改名重跑时保留所需的原投影输入。每个配对任务内部的两种配置总在同卡同进程运行。

~~~bash
r=research/s5000_pv/replay.sh
bash "$r" adaptive-op
bash "$r" flex-probe
bash "$r" safe-probe
bash "$r" capture-guards
bash "$r" sweep-guards
bash "$r" eval-flex-audit
bash "$r" eval-safe-audit
bash "$r" eval-safe-a
bash "$r" eval-safe-b
bash "$r" eval-flex-pair
~~~

- `adaptive-op` 对第 0 层做零中心、均值中心和 FP16 的同输入图对照，32K 另做全量 PyTorch 对拍。第 23 层扩大 V 范围的对拍由 `center-range` 提供。两者都从已有物理码开始，不能拿这组时延作为含写页的单算子成绩。
- `flex` 仅保护第 45 层，`safe` 保护第 4、14、45 层，层号从 0 开始。两版都保留首块和页内既有浮点路径。单层版在压力输入上有超限点，仅供对照。
- `probe` 使用原始压力输入及 12 条额外检索输入。两个 `audit` 取相同的 48 条输入，避开上一轮逐层标定子集。二者都只传递冻结输出，不报告吞吐。
- `capture-guards` 用同一压力输入另跑冻结轨迹并保存第 4、14、45、47 层的投影。`sweep-guards` 在前三层复算 25 组中心与步长组合，记录在 `sensitive30.json`。不保留到仓库的投影文件可达数 GB，请预留空间。
- `eval-safe-a` 与 `eval-safe-b` 各跑 192 对自然生成，合计覆盖全部 384 个提示。每条都与 8 层版对测，奇偶交替改变先后顺序。可在同一张空闲卡顺序跑两段。`eval-flex-pair` 取前 128 对。
- 另用 `eval-safe-full` 和 `eval-flex-full` 各跑 384 条连续自然生成。需对照绝对加速比时，与 `eval-bf`、`eval-w`、`eval-matched`、`eval-eight` 在同一物理卡运行。不得把跨卡配对的均值直接除以另一张卡的 BF16 时间。

### 离线分析

用本分支已附记录可直接运行以下命令。每个命令默认读取 `research/s5000_pv/evidence`。复核个人实测时用 `--folder` 指向独立证据目录。

~~~bash
a=research/s5000_pv/adaptive_analysis.py
python3 -B "$a" proof
for i in audit30 safeaudit30 extra30 safeprobe30; do python3 -B "$a" scan "$i"; done
python3 -B "$a" coverage
python3 -B "$a" pair pair30r
python3 -B "$a" combine safe30a,safe30b
python3 -B "$a" full nat30
python3 -B "$a" full natsafe30
~~~

对个人数据，将 `requests.jsonl` gzip 压缩为下表文件名加 `.jsonl.gz`。对应的 `guarded.jsonl`、`scan.jsonl` 分别在文件名后新增 `-guarded`、`-scan` 再加同样后缀。保留原始数据。

| 复跑步骤 | 文件名 |
|---|---|
| eval-flex-audit、eval-safe-audit | audit30、safeaudit30 |
| flex-probe、safe-probe | extra30、safeprobe30 |
| eval-flex-pair、eval-safe-a、eval-safe-b | pair30r、safe30a、safe30b |
| eval-flex-full、eval-safe-full | nat30、natsafe30 |
| eval-bf、eval-w、eval-matched、eval-eight | natbf、natw、natmatched26、nat8r29 |

还需将本人的 `proofa30`、`hr29.tensors` 下的 JSON 以及 `hr29.json`、`sensitive30.json` 放入该目录。将 `eval-common` 得到的 `common.json` 命名为 `common26.json`，用于去掉选层和诊断样本的次级分析。核验若发现目录含 `kernels`，还会检查编译产物。不要拿其他人或另一版二进制的证明文件来补齐。
