# 910C 上的分页 INT8 PV

这个目录研究天垓 150 的 `full_select` 方法能否迁移到昇腾 910C。起点是 910C 冻结 C8 交接版 `ec7c39f`、早期 INT8 PV 试验 `54e3e48` 和天垓实验 `4e3b8b9` 的 `research/pv_quant/WINDOWS.md`。三槽 MIX 流水、实机回放和 vLLM 校验框架取自同一项目并行开发的 `research/pv_quant/pv8_910c`。本目录使用独立副本，未改动其工作区或交接分支。

**结论与入口**　建议从[最终实测和复跑步骤](VALIDATION.md)开始。32K 输入、128 输出时，相对冻结 W8A8，32K 尾块 Attention 提速约 1.202×，整模 Prefill 约 1.118×，整请求为 1.072–1.073×，Decode 保持原 C8。Prefill 减少约 182 ms，其中新调度下单独启用内页 INT8 PV 净省约 56 ms。

针对原先偏差超过 20% 的样本，分页版最差为 0.3910%。同合同 PyTorch 对拍 1,152 份最差 0.1879%。在 1,259 个不同 32K 输入上，相对冻结 C8 的完整输出最差 0.6249%，个别查询行偏差更大。长文问答、原文续写和按目标计分的检索接近冻结 W8A8。严格要求整题全部正确时，检索低 1.70 个百分点，详见[下游数据](VALIDATION.md#下游任务与冻结-w8a8-的同场对照)。

| 想查看的内容 | 路径 |
|---|---|
| 首次复跑，使用最终版本，包含重新编译、精度和下游任务 | [原机复核命令](VALIDATION.md#在原机复核) |
| 48 层单算子和 32K 整模的速度，分开计算流水收益和量化收益 | [两轮同板验证](VALIDATION.md#同板速度复核) |
| 相对冻结 W8A8 的误差和实际答题、续写、检索表现 | [精度验证](VALIDATION.md#误差和下游任务) |
| 调度筛选过程，包括未入选的优化和上版的速度 | [调度实验](SCHEDULING.md) |
| 原快版的误差、跨页舍入方法和各项下游指标的定义 | [精度与反例](PHASES.md) |
| 算法和流水从早期试验到八层保护的演进 | [早期消融](RESULTS.md) |
| 复现调度筛选阶段的单算子、整模和 PyTorch 对照 | [调度筛选命令](SCHEDULING.md#复跑) |
| 根据原始运行记录重新汇总 | [运行清单](runs.json) · [核验程序](evidence.py) · [核验结果](evidence.json) |

以下介绍计算规则和分版本的复现实验。服务器上的原始输入、模型权重、编译产物和逐请求记录不进 Git。

| 想核实的问题 | 参照物与指标 |
|---|---|
| 原来整行量化造成的 20% 以上偏差能否消除 | 用同一张量、相同 QK、V 和掩码，分别以整行和分页算法对冻结 C8 的输出计算相对 L2 |
| 910C 内核是否正确 | 由独立 PyTorch 代码从整数码及尺度重建同一算法，逐份比较 BF16 输出，门槛 1% |
| 提速来自流水还是整数化 | 同卡比较冻结 C8、新流水全浮点 PV、混合 PV 和敏感层保护，固定解码轨迹 |
| 下游是否持平 | 以自由问答、真实原文续写和有序检索对比同场冻结 W8A8 C8。原始 BF16 仅供参考 |

## 改了哪一段

固定 Qwen3-30B-A3B-Instruct-2507，单板双 die，TP=2，批量 1。vLLM 一次调度 32,768 个输入 token，Attention 在内部拆成四次 8,192 个查询。vLLM 的 block_size 是 128，C8 私有缓存的打包页长是 512。图配置沿用 C8 的 `FULL_DECODE_ONLY`，即 Decode 重放图。Prefill 沿用该引擎的原有运行方式，单算子的图回放另测。推理路径从冻结的 `arg_cache` 版本进入，保持两边的 `pipe8` SwiGLU、MoE 和 Decode 不变。

| 位置 | 冻结 C8 | 研究版 |
|---|---|---|
| 8K | CANN | 同左 |
| 16K | INT8 QK，FP16 分数，BF16 PV | 保留 QK 和分数格式，改为分页面混合 PV |
| 24K、32K | INT8 QK，INT8 分数，BF16 PV | 保留 QK 和分数格式，改为分页面混合 PV |
| Decode | 原 C8 KV 和参数缓存 | 同左 |

各块用总 KV 长度命名。两边都在全部 48 层工作。每个 rank 有 16 个查询头、2 个 KV 头，维度 128。输出为 BF16 `[8192,16,128]`。KV 原码按有符号 INT8 每值一字节保留，分页缓存的有效部分为 `[64,2,4,512,32]`。两个 KV 头各使用 128 个通道尺度。K 尺度折入 Q，Q 逐 token、逐头定标。QK 在 Cube 用 INT8×INT8 累加到 INT32，16K 的 Fixpipe 写出 FP16 分数码，24K、32K 写出 INT8 分数码。详见 [contract.py](contract.py) 的 `score_reference` 和 `affine_input`。

## 两种芯片可以共用的公式

对一个查询行，令 $s_j$ 为与冻结版相同的 QK 分数，$V_{jc}=u_j v_{jc} t_c$。其中 $v$ 是有符号 INT8 码，$u$ 表示 token 尺度，$t$ 表示通道尺度。每个头单独计算。天垓将 $u_j$ 计入 P 的定标，910C 的 $u_j=1$。将 Softmax 的归一化推迟到所有页算完，每页可以选择自己的倍率 $a_g$。

$$
D=\sum_j \exp(s_j),\qquad
P_{gj}=a_g\exp(s_j)u_j,\qquad
O_c\approx\frac{t_c}{D}\sum_g a_g^{-1}\sum_{j\in g}\widehat P_{gj}v_{jc}.
$$

$D$ 从浮点权重独立计算，不含 V 尺度。$a_g$ 让本页最大权重接近可用码值上界。受保护页用浮点权重。其余页将带交错阈值的权重转为整数 `U`，计算 `(U − 128) × V8` 时用偏置 `128 × sum(V8)` 抵消零点。这里的 `V8` 仍是原缓存码。天垓的额外舍入补偿沿用其本地实现。

以 910C 为例，若两个页的最大分数相差 10，整行共用倍率会让较小那一页的最大重量化值也只有 `255 × exp(−10) ≈ 0.012`。最近舍入会将这一页全部清零。按页定标可以保住这些权重。保护首页和当前页还能保留局部尖峰及相邻小权重的相对大小。最后用各自的倍率恢复部分和，再除以浮点分母。

## 910C 如何实现

1. 按模型层号从零计数，八层版在第 0、1、42–47 层使用新流水的全 FP16 PV。其余 40 层中，每个查询行保护序列首页和包含当前查询的因果页，这两页使用 FP16 PV，其余可见历史页使用 INT8 PV。天垓物理页长 128，按层选取窗口。910C 物理页长 512，先采用每层固定首尾各一页。末页越过因果边界的位置权重为零。每个 64-token 查询块都在一页之内。
2. 每个查询行在每个 512-key 页单独取峰值 `m`，在 Vector 上算 `e = exp(score - m + 5.53125)`。FP16 峰值通常约 252.46。分母使用未取整的 `e`，FP16 页内归约时先减半以防溢出，恢复后在 FP32 中按 `exp(m)` 合并分母。分子和分母共用同一增益，输出时抵消。
3. 内页每 16 个键使用一组打散的舍入阈值。早期版本按列取 `phase = (5 × column mod 16) / 16`，遇到重复行时可能有累积偏差。`--thresholds orbit` 还按 512 键的逻辑页号和页内位置轮换这组阈值，见[阈值定义](PHASES.md#把周期拉长到多个-kv-页)。用 FP16 做 `e + phase - 128`，向下取整并饱和到有符号 INT8。Cube 每页首个条带以 `128 × sum(V8)` 初始化 INT32 累加器，抵消 P 的零点。P 和 V 都来自 INT8。保留完整 FP16 权重的两页使用 `V8 / 512` 的 FP16 布局和 FP32 累加。两路结果以相同的 1/512 单位写出 FP16 部分和。
4. Vector 跨页按 FP32 合并部分和，乘回通道 V 尺度并归一化，再转 BF16。原 C8 的整块异常检测和重算保留。保护页同样读原 V 码，避免额外引入另一套 KV 量化。V 的通道尺度可以移到最终归并。天垓的逐 token 尺度需要更早并入 P。
5. Cube 合并新一页 QK 和三页前的 PV。保护页的 L1 与 L0B 做双缓冲。16K 的宽分数缓冲还会交叠预取。每个 KV 头的 384 元素打包表中的常量与尺度由 [center_runtime.py](center_runtime.py) 准备，候选不做 V 中心化。`--no-expand` 关闭旧 BF16 展开，仍会复制 8 MiB V 码、预留 0.125 MiB 偏置空间并准备 16 MiB FP16 保护页布局，每份 `Center.storage` 为 24.125 MiB。并未压缩常驻 KV。整模这次准备由同层的三个长块共用。

性能同时计入量化、准备、页读写、计算、保护和输出。单算子写页口径只更新当块新 token。`panel.py` 逐层计时时每次重建整份 V 暂存，输入来自冻结图回放，不能把三种长度的时延直接相加推算整模。

## 在独立 worktree 复跑

本实验依赖 910C 归档环境。`run.py` 检查冻结目录 `/data/flagos-qwen3-int8-2507/reports/quant-attention-resume-Jt8gkS`、镜像和校验值，`live.py` 默认从同机 `source/triton-tle-lowbit-ops` 加载原 C8 启动器。所有新增文件写入新建的私有运行目录。脚本在宿主机运行，使用镜像 `local/flagos-qwen3-int8:ascend-flagtree-2507`。Ascend C 内核通过冻结 FlagTree 产物的 ABI、Bisheng 和 BiShengIR 构建。这是 910C 特化实现。

先确定当前空闲板，整组复跑使用同一块板。下面给出本轮板号。`--private` 用于本组独立实验串行排队，仍检查设备空闲。去掉此参数沿用交接队列。请勿并发跑大规模 CPU 对拍和正式计时。以下命令均在本目录执行，保留 Python 断言。

复跑已有记录时，请保持 `center_runtime.py` 的原始字节。`live.py` 会核对它的 SHA-256。自动格式化或更换行尾会触发检查失败。改动该文件的实验需要重新生成对应的单算子记录。

### 从交接版本导入研究分支

在已经包含 `ec7c39f` 的项目仓库中，可以从增量包创建自己的开发分支。保留冻结分支和研究分支的现有工作目录。下方示例在有 Git 的开发机运行，将 `bundle` 指向实际收到的文件。

```bash
bundle=/path/to/910c-pv-protected-pages.bundle
git bundle verify "$bundle"
git fetch "$bundle" refs/heads/research/910c-pv-protected-pages
git worktree add -b research/910c-pv-local ../910c-pv-local FETCH_HEAD
cd ../910c-pv-local/research/pv_quant/protected910c
```

切到对应的 910C 主机后，先按[最终版整模复跑](VALIDATION.md#直接用本轮的内核跑整模)执行。下文命令供复核较早的各版实验。增量包只有仓库的研究提交，不能替代模型、冻结运行目录或同机编译环境。为了查阅旧版天垓对照，可在原开发机另读 `git show 4e3b8b9:research/pv_quant/WINDOWS.md`，910C 的构建和对拍无需该提交。

### 复测上一版的浮点和混合 PV

这组命令复跑前一版 `batch_tide8 / batch_plus8` 的[同调度对照](SCHEDULING.md#固定调度后再切换-pv-数据类型)。冻结 C8 用 `frozen`，新流水的全 FP16 PV 用 `inner16`，八层浮点保护、其余 40 层首尾页保护的候选用 `guard`。`int8` 表示 48 层均启用内页量化，用于估计保护层代价。下面三个目录分别含 16K、24K 和 32K 的单算子原始记录。若换机器或换板，按[完整命令](SCHEDULING.md#复跑)重建并替换三个目录。

```bash
set -euo pipefail
repo=$(cd ../../.. && pwd)
reports=/data/flagos-qwen3-int8-2507/reports
root="$reports/quant-attention-resume-pv"
study=$(mktemp -d "$reports/verify-peer-XXXXXXXX")
board=3
python3 live.py "$root-lvy2fsrb" --mid "$root-vfe2vf2i" \
  --source "$repo" --private --board "$board" --no-expand --four-way \
  --outer-eight --thresholds orbit --rounds 24 | tee "$study/paired.log"
job=$(awk '$1=="PAIRED"{print $2}' "$study/paired.log")
test -s "$job/c8-result.json"
ordered=()
for id in vfe2vf2i q1l8ucu8 lvy2fsrb; do
  ordered+=("$root-$id/c8-paged-int8-pv-replay-v11/report.json")
done
python3 compare_speed.py "$job/c8-result.json" --ordered "${ordered[@]}"
```

上面只重跑整模。`compare_speed.py` 核对已有单算子记录对应的板号、内核摘要、长度和逐层调度，分别给出相对冻结版和同调度浮点版的整模比值。与下节的区别在于 8 个保护层也用新调度，单独测量浮点流水本身能带来的收益。

### 在原机快速复测只修改混合层的版本

本机的实验产物保存完好时，直接用下面的命令从已测二进制启动同一个 vLLM 引擎。`--source` 使用当前研究工作树里的 C8 启动器。计时包含模型派发，解码轨迹固定。重新编译、重新测量单算子和自由生成请看[完整命令](SCHEDULING.md#复跑)。

```bash
set -euo pipefail
repo=$(cd ../../.. && pwd)
reports=/data/flagos-qwen3-int8-2507/reports
root="$reports/quant-attention-resume-pv"
study=$(mktemp -d "$reports/verify-scheduled-XXXXXXXX")
board=3
python3 live.py "$root-rqrnphgw" --mid "$root-vgyw67ix" \
  --source "$repo" --private --board "$board" --no-expand --four-way \
  --outer-eight --thresholds orbit --rounds 24 \
  --vector-trial "$root-u_ai973v" "$root-y5r9t6_t" batch_plus8 batch_tide8 \
  | tee "$study/paired.log"
job=$(awk '$1=="PAIRED"{print $2}' "$study/paired.log")
test -s "$job/c8-result.json"
ordered=()
for id in y5r9t6_t t0qzlpxa u_ai973v; do
  ordered+=("$root-$id/c8-paged-int8-pv-replay-v11/report.json")
done
python3 compare_speed.py "$job/c8-result.json" --ordered "${ordered[@]}"
```

上面只重跑整模。末行读取的是原机已有的 16K、24K、32K 三份层顺序基准。每个长度包含两份 TP 输入，各项都要通过二进制、轮换次序和同场对照检查。本组 `trial` 是候选，`frozen` 是 C8。这里的 `guard` 为调整调度前的跨页版，与上一组内涵不同。

### 在原机复测调度优化前的跨页版

如果保留了以下 `REPLAY` 目录，可以在原板空闲时复用构建好的内核。用 `guard` 作为八层保护的候选，`frozen` 是冻结 C8，`inner16` 是新流水全 FP16 PV，`int8` 给全部 48 层采用首尾保护与内页 INT8。一次计时有 24 组、每组四种实现，重复顺序按脚本轮换。`--thresholds orbit` 和两份特化二进制必须配套。需要在其它板重建或验证源码改动时，直接按 [PHASES 的复跑流程](PHASES.md#复跑)生成新的单算子记录。

```bash
set -euo pipefail
board=3
repo=$(cd ../../.. && pwd)
reports=/data/flagos-qwen3-int8-2507/reports
tail="$reports/quant-attention-resume-pv-rqrnphgw"
mid="$reports/quant-attention-resume-pv-vgyw67ix"
orbit=("$tail" --mid "$mid" --no-expand --board "$board" --private --four-way
       --outer-eight --source "$repo" --thresholds orbit)
python3 live.py "${orbit[@]}" --rounds 24
```

### 复跑早期八层版本的整模对照

如果本机仍保留本次记录，可以先复用已核验的 v3 编译结果。此方法不会包含当前工作目录里新改的内核。修改源码后应跳到下一节重新构建。在仓库的 `research/pv_quant/protected910c` 中执行以下命令，`board` 须与两份算子验证记录一致。

```bash
set -euo pipefail
repo=$(cd ../../.. && pwd)
board=3
reports=/data/flagos-qwen3-int8-2507/reports
tail="$reports/quant-attention-resume-pv-1uw6yc36"
mid="$reports/quant-attention-resume-pv-uxhxywi3"
model=("$tail" --mid "$mid" --no-expand --board "$board" --private --four-way --source "$repo")
python3 live.py "${model[@]}" --outer-eight --rounds 24
```

`PAIRED` 后打印的目录中，`worker.log` 记录引擎和运行进度，`c8-result.json` 含逐次结果。核对 `pv.outer_eight`、`pv.float_layers` 和 `samples`，正式比较 `guard` 与 `frozen`。用 `inner16` 和 `guard` 拆出内页量化单独带来的收益。`int8` 对全部层使用混合页，只用作消融。若输出中只看到影子检查，或前置校验未过，不能作为速度数据。

### 提前启动下一块 QK

`--advance-tiles` 是独立的调度开关。本文称初始保护版为 v2，打开该开关的版本为 v3。两版都能用 `--four-way` 比较冻结 C8、新流水全浮点 PV、全部层做内页量化、四层保护。两个版本的组合不能混用。

1. Vector 写出本块最后一页 P 后就给 Cube 发出释放信号。Cube 仍在完成本块全部 PV 写回之后等待此信号。下一块的 QK 可以在 Vector 归并上一块末三页的同时开始。
2. 共享环形缓冲中的分数、P 和 PV 结果有独立偏移。信号发出时本块的全部分数已经读完。下一块要覆盖上一块的结果，必须先拿到下一块的 P。Vector 产生它之前已完成上一块的结果读取。每块保留一对释放和等待，未取消同步。
3. 因果页以 128 个键为一条带。仅跳过对所有查询都不可见的整条带，同时停止发出没有后继等待者的双缓冲事件。向量仿射指令改为每组处理 32 行，保持每个元素的运算顺序。

下面的脚本以当前目录 `research/pv_quant/protected910c` 为起点。用 `REPLAY` 取主目录，同次运行中的另三个 `WORK` 分别保存浮点对照和旧版两个二进制，不能当作主目录。先读板卡状态，再设置 `board`。

```bash
set -euo pipefail
board=3
reports=/data/flagos-qwen3-int8-2507/reports
repo=$(cd ../../.. && pwd)
study=$(mktemp -d "$reports/pv-advance-XXXXXXXX")
flags=(--board "$board" --private --advance-tiles --float-control)
for context in 32768 24576 16384; do
  extra=()
  if [ "$context" = 16384 ]; then extra=(--overlap); fi
  python3 run.py "${flags[@]}" --context "$context" "${extra[@]}" \
    --rounds 48 --profile | tee "$study/$context.log"
done
tail=$(awk '$1=="REPLAY" {print $2}' "$study/32768.log")
mid=$(awk '$1=="REPLAY" {print $2}' "$study/16384.log")
test -d "$tail" && test -d "$mid"
model=("$tail" --mid "$mid" --no-expand --board "$board" --private --four-way --source "$repo")
python3 live.py "${model[@]}" --outer-eight --rounds 24
# 下一条用相同续写轨迹测独立 BF16 进程，不能混入四路配对统计。
python3 bf16_recall.py --board "$board" --private --timing
# 可选，独立复核第 0 层和第 47 层的 SwiGLU 全部路由行。此命令不计时。
python3 live.py "${model[@]}" --gate-check
```

`prior8`、`prior16` 要和 v2 的两份已验证二进制摘要一致。单算子检查正常、压力和边界数据，比较全部输出字节和异常重算掩码。下方再针对四组完整输入比较两个版本。`--extra-panels` 使用同一批二进制逐组运行，后面的结果保存在 `extra-1.json` 至 `extra-3.json`。

```bash
pair() { printf '%s/quant-attention-resume-attn-%s/c8-decode-host-compat-v2/w8a8/paired' "$reports" "$1"; }
panels=(--panel "$(pair a2o0graz)" --extra-panels "$(pair cj282mak)" "$(pair ach78_i2)" "$(pair 6thvbh4i)")
python3 run.py "${flags[@]}" "${panels[@]}"
python3 run.py "${flags[@]}" "${panels[@]}" --context 16384 --overlap
```

如需在 v3 上另做独立 PyTorch 对拍，使用下文 `check` 的两条 `run.py` 命令加上 `--advance-tiles`，将各自的 `REPLAY` 目录传给 `verify.py --guard`。注意这会额外导出整份 BF16 张量。独立对拍不和正式测速同时执行。

### 可选的八层保护对照

前两层和最后六层使用全 FP16 PV，剩余 40 层仅保护首页和当前页。`--outer-eight` 只影响四路实验中的 `guard`。计时和自然生成分别运行，另外三路并未改动。该开关无需重编译，重放时核对每层的二进制和第 47 层的实际出口。每个 rank 共有 144 次候选调用，应看到 24 次全 FP16 PV。四层版本应看到 12 次。

```bash
python3 live.py "${model[@]}" --outer-eight --rounds 24
python3 live.py "${model[@]}" --outer-eight --longbench "$prepared" --document-check --all-documents --route-audit
# 对照各自在下文打开。这里使用 v3 独立导出的同一组真实张量。
python3 verify.py "$real_tail" --guard --outer-eight --threads 5 --workers 8 --cpu-step 2 --cpu-offset 1
python3 verify.py "$real_mid" --guard --outer-eight --threads 5 --workers 8 --cpu-step 2 --cpu-offset 0
```

### 单独测 PV 量化产生的误差

下面两次只读取已导出的张量，采用 CPU，不占用 NPU。`real_mid_work` 和 `real_tail_work` 分别使用本页后文 16K、24K/32K 真实长文完整导出的 `WORK`，要求启用 `--float-control --advance-tiles --export-all`。

```bash
python3 verify.py "$real_mid_work" --threads 3 --workers 1 --pv-delta
python3 verify.py "$real_tail_work" --threads 3 --workers 1 --pv-delta
```

`paired.json` 按层、rank、KV 长度记录三组输出的误差能量。`pv_delta.py` 对齐原始 C8、同流水全 FP16 PV 和内页 INT8 的实机输出，要求重算掩码、输入索引和两份原始误差相符。在同一份输入上直接计算两种新流水结果之差。全流程 L2 的差值无法代替这项测量，因为两份残差在同一个元素上可能方向相反。

### 单独量出层保护和回退的成本

`--guard-grid --rounds 24` 固定 32K 输入、128 输出和校准轨迹。在一个引擎内对下表四种方案各执行 24 次，覆盖全部 24 种顺序，逐 rank 和逐层核对二进制。这里不执行问答。第 2 层的编号从 0 开始。

| 模式 | 新流水全浮点 PV 层 | 完全复用旧 C8 的层 | 每个 rank 单次 V 展开层数 |
|---|---|---|---:|
| `frozen` | 无 | 全部 | 48 |
| `guard4` | 0、1、42、43 | 无 | 0 |
| `guard` | 0、1、42–47 | 无 | 0 |
| `keep2` | 0、1、42–47 | 2 | 1 |

`keep2` 在第 2 层只展开一次 V，16K 使用冻结 `shared-f16.o`，24K、32K 使用 `shared-s8.o`。其余候选层用新内核。新流水全浮点 PV 仍使用新分母和归并逻辑，所以还要测这一条完全复用旧代码的路径。它只能保证相同上游输入时第 2 层使用完全相同的计算，无法保证上游发生变化后两边的重算决策仍一致。

```bash
python3 live.py "${model[@]}" --outer-eight --guard-grid --rounds 24
```

### 复查 Decode 波动

```bash
python3 live.py "${model[@]}" --outer-eight --observe-decode --rounds 24
```

只用于诊断。复用原有的图参数更新回调，逐次记录线程 CPU 时间、墙钟、主动与被动切换次数，检查两个 rank 的调用次数和 127 次重放。第一和最后一次解码回调起点之间有 126 段间隔。这个区间的非运行时间包含等待设备和同步，不能直接解释为 CPU 争抢。诊断结果不计入正式速度表。正式复跑去掉 `--observe-decode`。

### 在整模里分段复核节时

```bash
python3 live.py "${model[@]}" --outer-eight --observe-segments --rounds 24
```

这个诊断只在私有覆盖目录中插入 [NPU 事件](segment_probe.py)。两颗 die 分别记录各 48 层的 10 个边界。第一个事件在融合 Q/K Norm 和 RoPE 的入口，后续事件在四次 8K 分块的前后以及 16K 的 V 准备之后。同一层必须恰好经过十个点，全部位于同一条设备流。事件预先创建和预热。每次请求结束之后统一取数，计算层内相邻事件间隔之和并与首尾事件核对。

* `front` 从融合入口至首块，包括 QK 处理、写页和开始派发前的流间隔。`cann8` 为首块。
* `value` 是第二块从派发到 V 准备完毕的时间，含该段的调度成本。`main16` 从该点直到 16K 输出完成。`kv16` 已含二者。`kv24` 和 `kv32` 复用准备好的 V。
* `long` 仅合计 16K、24K、32K。`span` 还包括 `front`、`cann8` 和块间间隔。按同一个 rank 和请求分别汇总，再做配对统计。两个 rank 不相加。
* `saved_ms` 是 C8 减八层方案，`pv_only_ms` 是新流水全 FP16 PV 减八层方案。流上间隔可能包含主机供给不及时造成的等待。带插桩的整请求时间不用于正式加速比。

### 复核固定八层保护的下游结果

`prepared` 和 `doc` 取自下文两项数据准备。`--route-audit` 记录标志变化并对相关输出复核，不要求每个标志相等。最后三个命令独立运行，自由生成或对齐原文后计算质量，均不代替同轨迹计时。

```bash
outer=("${model[@]}" --outer-eight)
check_docs=(--document-check --all-documents --route-audit)
python3 live.py "${outer[@]}" "${check_docs[@]}" --recall 0 216
python3 live.py "${outer[@]}" "${check_docs[@]}" --continuation "$doc"
python3 live.py "${outer[@]}" --longbench "$prepared"
python3 live.py "${outer[@]}" --recall 0 216
python3 live.py "${outer[@]}" --continuation "$doc"
```

对照额外复用第 2 层 C8 的方案时，运行下列三条命令。按题号轮换四条路径的顺序。每个 rank 需通过 127 次图重放检查和每层的二进制核验。`floating_calls` 记录新流水全 FP16 PV 次数，`frozen_calls` 记录候选中明确走原内核的次数，`keep2` 两项分别为 24 和 3。整条采用冻结引擎的 `frozen` 没有注入的候选命中，两项都为零。

```bash
python3 live.py "${outer[@]}" --guard-grid --longbench "$prepared"
python3 live.py "${outer[@]}" --guard-grid --recall 0 216
python3 live.py "${outer[@]}" --guard-grid --continuation "$doc"
```

检索影子检查覆盖 216 个合成的 32K 输入，原文影子检查覆盖 344 个未套用问答提示词的 32K 前缀。后者只消费前缀，没用 128 个参考续文 token 干预生成。两项都要求逐输入摘要与各自的参考评测对齐。长文问答与原文可能来自相同文档，不能把它们当作独立抽样的两个语料库。

### 区分答题格式与选项判断

用相同的 `prepared`，保留全部 387 个长文提示词。该诊断不计时，结果不并入自由生成的正确率。

```bash
python3 bf16_recall.py --board "$board" --private --longbench "$prepared" --choice-probe
python3 live.py "${orbit[@]}" --longbench "$prepared" --choice-probe
```

在采样回调中只替换前五个 token 为固定的 `The correct answer is (`，第六步记录 A、B、C、D 的 logits。RPC 不接收标准答案或题号。第六步及后面所有步均用原采样器，合计仍是 128 个输出 token。两颗 die 各自检查只替换了五次，并在主进程验证实际前缀。所有版本依次使用同一份选项顺序和分词。`choice_probe.py` 在全词表中另记下一个 token，自由选择可能产生其它符号。四选一指标取四个指定 logit 的最大值，条件损失只在这四个选项上重新归一化。这项诊断不会把未解析回答补记为正确。

### 同一次前向内复核保护层的因果作用

```bash
python3 live.py "${outer[@]}" "${check_docs[@]}" --longbench "$prepared" --pair-protection
```

该诊断额外对第 0、1、42 至 47 层各执行一次内页 INT8。先让冻结 C8 写出下游所用的张量，再用相同的 Q、KV 页、尺度和布局依次计算内页 INT8、全浮点 PV。两次候选计算共用临时空间，不传播到下一层。在同一个请求内重建不保护、四层保护和八层保护三组逐层误差。每个候选都核对实际二进制、回退和冻结参考能量，24K 第 45 层两版都回 CPU 核验。运行 `layer_spread.py` 后，`intervention` 保存汇总，`sample206` 指向第 206 条 rank 1、第 45 层、24K。编号从零开始。该实验不提供吞吐量或下游得分。

### 用候选自己的隐状态逐层核对

```bash
python3 live.py "${outer[@]}" "${check_docs[@]}" --longbench "$prepared" --candidate-states
```

只在未计时的逐篇核对中启用。每层以候选产生的上游隐状态计算 Q、K、V，在完全相同的输入下运行冻结 C8 和八层方案并统计局部 L2。随后把候选写回本层实际输出，核对值和二进制，再交给下游。引擎启动时的预检不受影响。每篇必须有 288 次写回证明，整模最后一层也须确认三个长块报告的都是保护层内核。去掉 `--candidate-states` 可复跑同样输入下冻结 C8 传播的对照，两次验证都不计算问答得分。

### 将 910C 的旧固定倍率快版放回同一轮

`--fixed-control` 只用于 8K 新查询、32K 总 KV，同时加载旧 `deep.o` 和 v3。脚本核对 `../throughput_results.json` 中 `deep` 与 `repeat` 使用的同一份二进制摘要。旧版直接使用原始 V 码和逐通道尺度。不为它增加新内核的暂存，也不替它省去本来要做的工作。以下两种边界独立计时。

```bash
old=$reports/quant-attention-resume-pv-u8r9fe4q/c8-paged-int8-pv-replay-v11/input/deep.o
compare=(--board "$board" --private --advance-tiles --float-control --fixed-control "$old")
# 含当块定标、写页、计算、异常检测及输出。另测输入就绪。
python3 run.py "${compare[@]}" --rounds 48 --profile
# 使用下文导出的真实长文。每个图都从冻结的整数码、尺度和查询开始。
python3 run.py "${compare[@]}" --panel "$fixture" --panel-rounds 6
```

第一项取交接第 2 层两份 rank 输入。旧版的设备归约、CPU FP32 归约与 CPU FP64 归约都读取同一张量，全部在计时结束后计算。第二项在 48 层两份输入上逐项重放，会分别计入各自实际需要的整段 V 准备，不再计 QKV 定标、写页和 Q 准备。它用于同一张量下的误差和相对代价比较，不直接相加推算整模收益。

### 复现 v2 和消融

以下代码保留此前分步实验的参数。开一次新的 Bash 会话或重新设置数组，避免混用版本。

```bash
board=3
reports=/data/flagos-qwen3-int8-2507/reports
python3 run.py --board "$board" --private --rounds 48 --profile
python3 run.py --board "$board" --private --rounds 48 --profile --context 16384 --overlap
# tail、mid 分别指上面两条命令打印的 WORK 目录。
python3 live.py "$tail" --mid "$mid" --board "$board" --private --no-expand --rounds 16
python3 bf16_recall.py --board "$board" --private --timing
```

两边固定同一 128-token 续写，仅用于测速。检查 `full_tail_reference`、`pv_shadow`、每个 rank 的 `hits`、实际二进制摘要、每次 127 次图重放及零图回退。`--float-control` 用同一分块、QK、指数、分母、V 暂存和三槽流水增加内页 FP16 对照。FP16 的 P/V 条带各占 32 KiB，L0 可驻留的副本数相应减少。该对照衡量整条内页路径，不能解释为裸乘法加速比。

```bash
python3 run.py --board "$board" --private --rounds 32 --profile --float-control
python3 run.py --board "$board" --private --rounds 32 --profile --float-control --context 16384 --overlap
# 两轮的第一个 WORK 是实际重放目录，ALT 所指目录仅编译额外对照。
python3 verify.py "$control_tail" --threads 8
python3 verify.py "$control_mid" --threads 8
python3 live.py "$control_tail" --mid "$control_mid" --board "$board" --private \
  --no-expand --three-way --rounds 12 --source "$(git rev-parse --show-toplevel)"
```

`--three-way` 在同一引擎里执行冻结 C8、全 FP16 PV 新流水和内页 INT8 PV 新流水。12 轮包含三种实现的全部六种排列各两次。逐次检查实际派发、SwiGLU 和 127 次 Decode 图回放。`--source` 允许使用独立 worktree 中经 SHA256SUMS 校验的 C8 版本。

四层保护实验复用同样两组编译结果。第 0、1、42、43 层固定采用新流水全 FP16 PV，不随输入切换，其他层采用混合 PV。在上述三路之外开启第四路，测速时用完 24 种顺序各一次。下方的文档检查只对冻结 C8 和保护候选做同输入张量对照。自由生成相同题目时按题号轮换四种模式的先后顺序。

```bash
# 在有本项目 Git 仓库的环境设置 repo，若主机没有 git 直接填入 worktree 根目录。
repo=$(git rev-parse --show-toplevel)
flags=("$control_tail" --mid "$control_mid" --board "$board" --private --no-expand --source "$repo")
python3 live.py "${flags[@]}" --four-way --gate-check
python3 live.py "${flags[@]}" --four-way --rounds 24
python3 live.py "${flags[@]}" --four-way --recall 0 216
python3 live.py "${flags[@]}" --four-way --longbench "$prepared" --document-check
python3 live.py "${flags[@]}" --four-way --longbench "$prepared"
```

`--gate-check` 另外单独启动引擎，保留冻结的 SwiGLU 预检，并对第 0、47 层每个 rank 的全部 262,144 行按 Fixpipe 实际舍入顺序复算。每种路径检查 4 份实际张量。它不产生计时，失败的启动不能用于性能比较。用 `--recall 0 216` 时使用同一组长序列检索输入并检查各臂的派发。

### 四路同场对照

下列测试让 CANN FP16、冻结 C8、新流水全 FP16 PV 和新流水内页 INT8 PV 各自在相同原始输入上重放。每次统计单个 8K 新块。16K、24K 使用原始页表和槽映射，只有 C8 的内部缓存按 32K 容量分配。`--context 24576` 只用于第 2 层的独立回放。多层回放仍用 `--context 32768` 一次覆盖 24K、32K。正式计时结束后另行采集计数器。

```bash
opts=(--board "$board" --private --rounds 48 --profile --float-control)
python3 run.py "${opts[@]}" --context 24576
python3 run.py "${opts[@]}" --context 16384 --overlap
python3 run.py "${opts[@]}" --context 32768
```

CANN 使用 FP16 输入、FP16 分页缓存和对应输出。C8 和两条研究路径统一从模型的 BF16 Q、K、V 生成量化输入，最终返回 BF16。计时包括当块 KV 写页和必需的准备过程。模型本身的对照精度仍为 BF16。

### 分离分数格式与 PV 精度

`--score-pair` 以相同的两份 32K 尾块输入，在同一趟重放中比较冻结的两种 QK 写回和混合 PV 的两种 QK 写回。两种都做 INT8 × INT8 → INT32。窄分数用 Fixpipe 把累加值除以 1,024 再取整饱和到 INT8，宽分数将其除以 64 写为 FP16。两种分数在 Vector 按各自系数恢复后继续计算。宽分数版本同时启用交叠预取，时延体现写回格式和配套调度的合计变化。

```bash
python3 run.py --board "$board" --private --rounds 48 --profile --wide --overlap --score-pair
```

宽分数路径的 PV 误差应与同为宽分数的浮点 PV 配对，另外报告与冻结窄分数输出的差异。这是独立诊断。主实验保留冻结 C8 的 QK 写回约定。

在整模里，`--score-grid` 用上面命令产出的 `REPLAY` 目录确认 4 个二进制与同卡输入，复用 16K 的宽分数内核处理 24K 和 32K。运行前会验证两种混合 PV 分别对同分数格式的冻结 PV，在正常、压力和临界输入下均满足 1% 并走相同回退。测速和自然问答分开执行。以下命令里的 `flags` 仍引用前面的两组 `--float-control` 目录。

```bash
python3 live.py "${flags[@]}" --score-grid "$score_pair" --rounds 24
python3 live.py "${flags[@]}" --score-grid "$score_pair" --longbench "$prepared"
```

| 整模模式 | 16K 分数 | 24K / 32K 分数 | 16K、24K、32K 的 PV |
|---|---|---|---|
| `frozen` | FP16 | INT8 | 冻结 BF16 |
| `matched` | FP16 | FP16 | 冻结 BF16 |
| `int8` | FP16 | INT8 | 首尾 FP16，内页 INT8 |
| `wide` | FP16 | FP16 | 首尾 FP16，内页 INT8 |

这里没有四层保护。每一组四路对照的首块仍是相同的 CANN，Decode 配置不变。影子校验期间给两个宽分数内核相同的输入，不将额外的输出送入下一层。测量阶段和实际作答阶段才各自传播完整状态。

### 全张量校验

```bash
pair() { printf '%s/quant-attention-resume-attn-%s/c8-decode-host-compat-v2/w8a8/paired' "$reports" "$1"; }
inputs=(--panel "$(pair a2o0graz)" --export-all --panel-rounds 3
        --extra-panels "$(pair cj282mak)" "$(pair ach78_i2)" "$(pair 6thvbh4i)")
python3 run.py --board "$board" --private "${inputs[@]}"
python3 run.py --board "$board" --private "${inputs[@]}" --context 16384 --overlap
# 以下单独做宽分数诊断，可跳过。
python3 run.py --board "$board" --private "${inputs[@]}" --wide --overlap --float-control
python3 verify.py "$wide_panel" --threads 5 --workers 8 --cpu-step 2 --cpu-offset 1
# 输入路径仅供可访问相应冻结样本的组员使用。
python3 verify.py "$panel_tail" --threads 4 --workers 8 --cpu-step 2 --cpu-offset 1
python3 verify.py "$panel_mid" --threads 6 --workers 12 --cpu-step 2

# 保持相同的冻结输入，逐项改动保护窗口和舍入。三轮图回放只计在第一套输入上。
abl=(--board "$board" --private --ablate --float-control --panel "$(pair a2o0graz)"
     --panel-rounds 3 --extra-panels "$(pair cj282mak)" "$(pair ach78_i2)" "$(pair 6thvbh4i)")
python3 run.py "${abl[@]}"
python3 run.py "${abl[@]}" --context 16384 --overlap
```

四层保护的完整对拍须同时导出两种新内核的输出。`verify.py --guard` 对第 0、1、42、43 层使用全浮点 P 的 PyTorch 参考，其余层以同样的首尾保护、内页量化规则重新计算。验证时要求两种候选和冻结版的回退标志完全一致。

```bash
check=(--board "$board" --private --float-control --panel "$(pair a2o0graz)" --export-all)
python3 run.py "${check[@]}"
python3 run.py "${check[@]}" --context 16384 --overlap
# 使用各自 REPLAY 所指的目录，不要使用同次运行的 ALT 目录。
python3 verify.py "$guard_tail" --guard --threads 5 --workers 8 --cpu-step 2 --cpu-offset 1
python3 verify.py "$guard_mid" --guard --threads 5 --workers 8 --cpu-step 2 --cpu-offset 1
```

`--panel` 对齐 48 层、两个 rank 和所有 8192 个查询，先逐位重现冻结输出，再对比候选。`--extra-panels` 的三组数据同样做全张量比较。只有第一组导出实际张量供独立 CPU PyTorch 对拍。CPU 资源不足时减少工作进程和线程。流程拒绝不一致的回退记录。`audit.py` 分开报告同合同实现误差、对冻结输出差异和相同 QK 下的浮点 PV 误差。

### 自然生成与计分

```bash
python3 bf16_recall.py --board "$board" --private
python3 live.py "$tail" --mid "$mid" --board "$board" --private --no-expand --recall 0 216
python3 bf16_recall.py --board "$board" --private --longbench "$prepared"
python3 live.py "$tail" --mid "$mid" --board "$board" --private --no-expand --longbench "$prepared"
python3 live.py "$tail" --mid "$mid" --board "$board" --private --no-expand \
  --longbench "$prepared" --document-check
```

`--document-check` 另选 17 个文本输入。每个文档领域与原长度分组保留输入 token 摘要最小的一条，不读取作答结果来选题。保持冻结版逐层计算的状态，逐次额外调用混合 PV，留下两 rank 的层号、块位置、二进制、异常重算和完整输出误差。只做张量检查，不混入测速与答题计分。

`prepared` 是 [longbench.py](longbench.py) 准备的私有目录，包含 `inputs.bin` 和 `manifest.json`。从 [LongBench v2 数据](https://huggingface.co/datasets/zai-org/LongBench-v2) 取得 `data.json`，将[官方零样本模板](https://github.com/THUDM/LongBench/blob/main/prompts/0shot.txt) 保存为同目录的 `prompt.txt`。在镜像内将模型只读挂载到 `/models/float`，执行 `python3 longbench.py <目录>` 即可重建。运行前确认原始数据与模板摘要通过脚本检查。题目文本和生成的 token 文件只留在服务器。计分规则参见[官方脚本](https://github.com/THUDM/LongBench/blob/main/pred.py)。

三种配置均自然贪心生成 128 个 token，按首个 EOS 截断后计分，不注入固定答案。检索按 216 个不同请求做配对统计，每条有八个按顺序查找的六位数。长文问答选择全部套用 Qwen 模板后达到 32K 的题，保留首尾各 16,384 个 token，使用零样本提示。截掉中间内容会改变题目难度，只用于本项目同输入比较。固定续写的速度结果不能用来证明下游精度。

### 比较下一个 token 的概率

另用文档原文测试连续预测，不按问答成绩挑输入。使用 `data.json` 各条记录的 `context`，去掉首尾空白，保留互不重复且足够长的正文。每篇取最初的 32,768 个 token，再以实际的后续 128 个 token 作目标。取样、去重和分词的顺序见 [continuation.py](continuation.py)。这项测试与自由生成问答分开，不能用来报告吞吐或问答正确率。

```bash
# 在与上文一致的容器中，用 /models/float 离线分词。
# raw 和 out 应是容器内可见的路径。out 的末级目录名应为 continuations。
python3 continuation.py "$raw" "$out"
# 回到宿主机。这里的 doc 指向刚才创建的宿主机目录，位于 reports 下。
python3 bf16_recall.py --board "$board" --private --continuation "$doc"
python3 live.py "${flags[@]}" --four-way --continuation "$doc"
# 上述 flags 对应 v2。只替换 24K 和 32K 的 QK 分数写出格式时使用以下命令。
python3 live.py "${flags[@]}" --score-grid "$score_pair" --continuation "$doc"
# 复核 v3 的四层保护配置时切回前文的 model 数组。
python3 live.py "${model[@]}" --continuation "$doc"
```

在实际采样器处理 logits 之前，保留 rank 0 的 128 份分数。在采样器之后，两颗 die 都按同一份原文替换采样结果。这样下一步读到的前文始终相同。按 CPU FP64 的 `logsumexp` 计算实际 token 的负对数概率和第一候选命中率。只保存逐篇统计和摘要，包含分数的张量在当次请求结束后释放。配对不确定性按整篇文档重采样。

### 在原始长文上复核

`--all-documents` 将逐领域抽样扩到全部 387 条长文输入。每步的输出仍由冻结 C8 送至下一层。相同的输入再交给候选，逐层计算误差。每个 worker 将各行 128 个通道的误差平方和与参考能量用 FP32 归约，CPU 汇总。每层的回退标记、调用数和实际二进制都要一致。第 0 层、有回退、完整张量误差接近 0.8% 或单头误差接近 0.9% 的输出会额外回到 CPU 核对。此模式的额外计算不计入任何时延。

```bash
# model 数组使用本页“提前启动下一块 QK”一节的脚本。
# 默认严格检查要求所有内部标志与 C8 完全一致，发现任何差异会中止。
# 下行是本次全样本诊断。若要运行严格检查，去掉 --route-audit。
python3 live.py "${model[@]}" --longbench "$prepared" --document-check --all-documents --route-audit
# 以下路径以 PAIRED 打印的目录为准，保留 document-evidence 文件夹。
python3 document_proof.py "$paired/c8-result.json"
# 复核所有逐层记录，分别统计 44 个混合 PV 层和 4 个全浮点 PV 层。
# 采用独立的新目录，清单里的 advance_layers 指向这里产生的 layers.json。
spread=$(mktemp -d "/data/flagos-qwen3-int8-2507/reports/pages-spread-XXXXXXXX")
python3 layer_spread.py "$paired/c8-result.json" > "$spread/layers.json"
# 放开隐藏状态，另测自由生成质量。
python3 live.py "${model[@]}" --longbench "$prepared"
python3 live.py "${model[@]}" --recall 0 216
```

另做同合同验证。`--real-panel` 在确定静态尺度后切换到输入 SHA-256 最小的长文，只读取输入 token，不按答案或试验成绩选例。`fixture` 取实际的 `PAIRED` 路径。下面的 `control_tail`、`control_mid` 使用 v2 的 `--float-control` 运行目录。其作用是从交接整模导出冻结输入，单独重放中会重新比对每份冻结输出。对拍时检查的是 v3 二进制及四层保护实际选择的结果。

```bash
python3 live.py "$control_tail" --mid "$control_mid" --board "$board" --private \
  --no-expand --source "$repo" --real-panel "$prepared"
real_opts=(--board "$board" --private --float-control --advance-tiles --panel "$fixture" --export-all)
python3 run.py "${real_opts[@]}"
python3 run.py "${real_opts[@]}" --context 16384 --overlap
# real_tail 与 real_mid 用此次导出的 REPLAY 目录。
python3 verify.py "$real_tail" --guard --threads 5 --workers 8 --cpu-step 2 --cpu-offset 1
python3 verify.py "$real_mid" --guard --threads 5 --workers 8 --cpu-step 2 --cpu-offset 0
```

### 如何复查回退的边界情况

`--route-audit` 只改变独立影子实验的记录和核对方式。启用后保留两组原始标志的差异位置，并根据 64 个查询、2 个头的完整块核对派发。同一块都走重算时要求输出逐位一致。分歧块记录各自的标志、误差能量、参考能量和最差行。发生分歧时额外回 CPU 对完整输出重算误差。所有行均计入整张量的 1% 判断，不能剔除分歧块。标准模式原有标志检查不变。

另一次运行可以按长文编号重新导出输入，单独分析上、下界附近的 Softmax 分母。这里使用 0 起始的 76 号输入。重新运行的上游计算可能产生不同的 QKV。该命令不会恢复首次实验的逐位输入。

```bash
python3 live.py "$tail" --mid "$mid" --no-expand --private --board "$board" \
  --real-panel "$prepared" --real-case 76 --source "$repo"
# export_dir 是上一条命令新打印的 PAIRED 目录，以下仅使用 CPU。
docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus=4 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=4 \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v "$PWD:/src:ro" -v "$export_dir:/case:ro" \
  -w /src --entrypoint python3 local/flagos-qwen3-int8:ascend-flagtree-2507 \
  -u boundary_mass.py /case
```

### 结果核对

```bash
python3 -m unittest -v test_protected
python3 verify_counters.py runs.json --include-final
check=$(mktemp -d /data/flagos-qwen3-int8-2507/reports/pv-replay-check-XXXXXXXX)
python3 evidence.py runs.json --out "$check/summary.json"
cmp "$check/summary.json" evidence.json
```

在有 PyTorch 的 CPU 镜像内运行算术测试。`evidence.py` 只用标准库，在服务器上读取相对于 `reports` 的运行记录和计时日志，核对路径、同卡、输入摘要、冻结回放、实际二进制、配对顺序、图重放、数值和得分。新一轮应复制清单并替换为自己的结果文件。清单包含多个版本的独立历史实验。最终二进制对应的完整张量 CPU 对拍见 `edge_reference`，五组实机输入见 `edge_coverage`。调试时可用 `audit.py --help` 单独检查一项。

清单里 `abort_<编号>` 对应计时前被拦截的实验。核对最后一次发起的请求、抽样张量、触发 1% 阈值的误差与对应断言，另存为 `failed_prechecks`。摘要只覆盖请求标签、相关样本和断言。这些失败没有计时结果，不参加任何速度或成功轮次的汇总。

自然生成的时间只作外部对照。最终版见 `actual_quality` 和 `repeat_quality` 下的 `request_latency`，早期数据另见 `natural_prompt_latency`。每个 `*_events` 指向该轮结果旁的 `worker.log`。只读取带 `recall-<编号>` 的请求和样本行，按实际出现顺序逐一匹配输入、版本、两颗 die 的调用记录和 127 次 Decode 重放。日志摘要仅覆盖所选事件并统一换行。自然生成使用模型各自的输出，不能替代固定 token 轨迹的速度验收。
