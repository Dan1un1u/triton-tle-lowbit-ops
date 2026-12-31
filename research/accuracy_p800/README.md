# 昆仑芯 P800 整模精度归因

**结论见[路线决策与精度归因](REPORT.md)。** 新 576 题同卡配对建议保留正式混合 PV，每次请求平均省 12.41 ms。关闭后未显示精度收益。研究基于 main 的独立分支，生产默认策略和正式交接保持原样。

[独立验证与时延](CONFIRMATION.md) · [384 题历史诊断](DIAGNOSIS.md) · [48 题补充对照](AUXILIARY.md) · [逐题计时](evidence/confirmation/requests.csv)

实验基点为 [54aa4872](https://github.com/Dan1un1u/triton-tle-lowbit-ops/commit/54aa487248797be5b281862ea83fb8459fafc0c9)，仅新增研究目录。沿用[正式交接手册](../../docs/p800-owner-quickstart.md)选择一张空闲卡、核对设备文件与物理卡、配置环境并复跑三套固定轨迹。以新目录保存 `bf16`、`w8a8`、`custom` 的结果。同一组始终固定一张物理卡。辅助纯精度组另选空闲卡并重复各自的对照。[诊断设计](PROTOCOL.md)列出预先约定的指标和排除规则。

[固定轨迹与成对消融](VALIDATION.md) · [真实激活、路由与页布局](MECHANISMS.md) · [实验记录](PROTOCOL.md)

研究基点与正式标签 `qwen3-30b-p800-handoff-20261229` 对应的 `78ed4639` 之间只有 [仓库基线索引](../../baselines/qwen3_30b_w8a8.json) 里的昆仑交接提交号不同。模型适配、驱动脚本、内核、标定和评分代码相同。审计时先确认下面这条命令没有输出。

~~~bash
git diff --exit-code qwen3-30b-p800-handoff-20261229 54aa487248797be5b281862ea83fb8459fafc0c9 -- src benchmarks/kunlun_p800 baselines/kunlun_p800
~~~

两条专家与投影的切换顺序分别保存在 [BNMC 先换投影](evidence/diagnosis/cases/BNMC-projection-first.csv)和 [BNmC 先换专家](evidence/diagnosis/cases/BNmC-experts-first.csv)。早期导出在 Windows 上曾因文件名只差大小写而只保留前者的内容。这两张明细已从同一批 384 题的逐次记录重新生成。原始记录、分组统计和独立验证均未改变。

## 先用 48 题看趋势

开发时默认抽取旧诊断集里的 48 题。HotpotQA、SQuAD、检索各 16 题，每个任务在四种物理页位置上各放 4 题。选题算法只看题号、任务、既有分片和页位置。[开发名单](dev48.json)和[复核脚本](dev_panel.py)固定在本目录内。每改变一道题，等权平均就变化 2.08 个百分点。这里只适合发现明显退化、确认实现接入以及选择有必要深入验证的候选。

| 目的 | 使用的题 | 新候选的默认开销 | 复核已有结果 |
|---|---|---|---|
| 确认能启动 | 旧诊断组前 4 题 | 每个配置 4 次生成 | `--n 4`，不判断趋势 |
| 筛选开发方案 | 固定 48 题 | 每个配置 48 次生成 | [开发组](evidence/quick/screen.json)，[换页对照](evidence/phase_sweep/paired.json) |
| 解释历史失分 | 原 384 题 | 优先离线复用，无需重新推理 | [完整诊断](DIAGNOSIS.md) |
| 决定是否关闭 P127 | 另取 576 题 | 仅锁定后一次，四个配置 | A、B 两个基准，E、F 一次同进程对照 |

表中只计正式生成，不含预热。目录 `evidence/diagnostic` 是最早那次 E/F 的单独导出。它的 896 条逐次记录和 640 条分叉记录已包含在 `evidence/diagnosis` 的完整矩阵中，离线审计会逐条核对。48 题也来自原 384 题。样本量按不同题目统计，前述记录和轮换复测均不额外计入。

下面假设已按交接文档准备好生产版本 `$run/custom`、官方对照和诊断题组 `$run/diag`。快速验证只需运行一组配对，对照纯 FP16 PV 和混合 PV。48 道题对应 96 次生成，另有不计分的预热。研究目录下的 `run.sh` 不指定名单时默认选这 48 道题。若尚未生成开发题库，先执行一次 `bash benchmarks/kunlun_p800/quality.sh prepare "$inputs/qa" "$run/diag"`。这一步只准备数据，不调用模型。

~~~bash
u=research/accuracy_p800
python3 -B "$u/dev_panel.py"
bash "$u/run.sh" "$run/custom" "$run/quickEF" "$run/diag" EF --preheat "$run/diag" >"$run/quickEF.log" 2>&1
python3 -B "$u/export.py" "$run/quick" "$run/custom" "$run/quickEF"
python3 -B "$u/screen.py" "$run/quick"
~~~

同一批 48 题的历史参考如下。答案数取自[诊断组的原始逐题记录](evidence/diagnosis/requests.csv)，没有新增整模运行。

| 方案 | HotpotQA /16 | SQuAD /16 | 检索 /16 | 开发 48 题 EM | 原 384 题 EM |
|---|---:|---:|---:|---:|---:|
| A 官方 BF16 | 8 | 14 | 9 | 64.58% | 56.25% |
| B 原生 W8A8 | 8 | 14 | 9 | 64.58% | 54.51% |
| E 全 FP16 PV | 8 | 15 | 7 | 62.50% | 53.30% |
| F 混合 PV | 8 | 14 | 8 | 62.50% | 53.82% |

E 和 F 总分相等，但交换了一道 SQuAD 和一道检索题。U 的归一化改动在这 48 题比 F 多对一题，历史 384 题反而低 0.52 个百分点。单题浮动不足以启动整轮验收。新候选先查同合同数值、调用和首次分叉，再看同一批开发题的成对变化。只有需要作出交付决策时，才锁定候选并运行独立组。

只需要检查程序能否启动时，用 `--n 4`。仅在需要复原历史诊断时显式指定 `--full-diagnostics` 或历史分片。新的 576 题验证集由 `--dataset unseen` 和 `lock.json` 单独控制，只在方案锁定后验收。不要在新题上筛选候选、调阈值或反复取最好一次。

### 先估算本轮用卡时间

32K 输入、128 步生成固定，首个 token 计入 Prefill。把每题的整请求时间乘题数即可估计生成时间，另外要给每个引擎留出加载、图捕获和预热时间。按本次固定轨迹的单请求中位数估算，48 题的自研单臂约 3 分 29 秒，原生 W8A8 约 4 分 10 秒，官方 BF16 约 5 分 42 秒。E 和 F 在同一进程交替，常见的开发对照约 7 分钟加一次引擎启动。不要为观察一项局部变化重复启动两个官方基准。

- 已有结果先离线读表。若只改一个候选，固定同一张卡、页序、题号、模型和评分规则，复用同一开发集上已完成的对照。只有跨配置新时延比较才需要另做成对计时。
- 只看精度时，在空闲卡上按题切分。每一题需要比较的全部配置在同一张卡上跑齐，核对桥接组结果再合并分项，不能把不同卡的时钟混进正式加速比。
- 正式计时时在一张物理卡上完成锁定的 A、B、E、F。共 576 × 4 次生成，四组只做一次。跑完的验证题可用于复核，以后若用它们选参，须另留新的独立验收样本。

## 处理组

| 代号 | 权重与前向路径 | Attention 与用途 |
|---|---|---|
| A | 厂商整模，BF16 | 厂商 BF16 |
| X | 厂商 W8A8 投影及配套输入 Norm，路由专家和算子恢复 BF16 | 厂商 BF16 |
| Y | 厂商 W8A8 路由专家，投影、输入 Norm 和相应算子恢复 BF16 | 厂商 BF16 |
| H / O | 厂商仅保留 W8A8 的 QKV 与配套输入 Norm，或仅保留 W8A8 的 O 投影 | 厂商 BF16 |
| J / K | 在 H / O 基础上把专家也换成厂商 W8A8 | 厂商 BF16 |
| B | 厂商原生 W8A8 | 厂商 BF16 |
| h / k | 在 A / K 上将 QKV 换为量化权重码乘逐通道尺度再舍入到 BF16，配套 W8A8 的输入增益。保持 BF16 投影，O 和专家分别用 A / K 原配置 | 厂商 BF16，用于拆开权重表示和运行期激活量化 |
| N | 自研 Norm、RoPE、路由和运行框架，官方 W8A8 投影及专家 | 厂商 BF16，Prefill 和 Decode |
| n（N′） | N 的基础上只启用 U 的带残差归一化 | 厂商 BF16，Prefill 和 Decode |
| M | 相对 N 恢复自研 W8A8 投影 | 厂商 BF16，Prefill 和 Decode |
| m（M′） | 相对 N 仅恢复自研专家 | 厂商 BF16，Prefill 和 Decode |
| C | 自研专家、Norm、投影与派发 | 厂商 BF16，Prefill 和 Decode |
| P | 同 C | 厂商 BF16 Prefill，自研 Decode |
| I / L / G | 同 P | 分别将 Q、K、Q 和 K 替换为量化后再恢复的值，仍走厂商浮点 Attention |
| S / W | 同 P | 分别替换 Q 和 V、K 和 V，仍走厂商浮点 Attention |
| V | 同 P | 仅 Prefill V 换为自研实际 KV 缓存展开值，保留厂商浮点矩阵乘 |
| Q | 同 P | 在 V 的基础上，使用 Q/K 量化再恢复的值，仍为厂商浮点矩阵乘。仅测输入表示误差 |
| D | 同 P | 自研实际 INT8 QK，分段稳定浮点 Softmax，FP16 PV |
| E | 同 P | 生产指数实现、保护和归并，P127 面板数清零 |
| F | 同 P | 原样 prefix-live-local 和混合 PV |
| R | 同 F，独立重编 | 反向查表并改变坐标，首块对拍失败，已排除 |
| r | 同 R，独立重编 | 收紧反向表上界，局部对拍通过，整模预热触发 EW 异常，已排除 |
| T | 同 F，独立重编 | 正向查表，起点从 −20.8125 改为 −17.34375 |
| Z | 同 E，同时采用 U 的残差与 Norm 规则 | 全部 FP16 PV，配合 U 复核是否存在交互 |
| U | 同 F，调整 Prefill 的残差和 RMSNorm 写回 | QK 与 PV 完全保留 F，尝试减少路由翻转 |

C、M、m、N、n 必须额外验证 Decode 的消费端。生产版合并后直接交给 O 投影激活码和尺度，简单覆盖旁边的 BF16 张量不会替换这份输入。研究脚本从官方输出重新走同一个编码器，在图中观测实际送给 GEMM 的操作数，未通过检查的旧结果禁止导出。N、n、m 的输出投影由厂商算子直接读取 BF16 输入，重新编码的自研调用只参与影子检查。

N、n、M、m、C、P、I、L、G、S、W、V、Q、D 是数值干预。它们保留生产路径作为影子计算以保留图、路由与缓存，然后用对照输出覆盖 Attention。它们的运行时间包含双重计算，不能作为候选时延。Q 到 D 还改变 QK 的矩阵计算、分段和 PV 精度。D 到 E 包含分段、归一化、保护和矩阵写回变化。须结合相同激活的数值回放解释，不能直接把差值都记到 exp 或 QK 头上。X、Y 是替换一组权重与该组官方算子后的反事实。配对估计可以看条件效应及交互。

## 复原历史归因实验（按需执行）

这里的全量命令用于复现此前已经完成的因子实验。日常开发采用上面的 48 题。请在项目根目录运行。使用 Python 3.10 及以上，实验结果仅写入个人目录。将 `run` 设为已过正式验证的目录。下面的路径名同时是检查日志时的约定。已存在的目录不会被覆盖。

~~~bash
set -euo pipefail
umask 077
b=benchmarks/kunlun_p800
u=research/accuracy_p800
bash "$b/quality.sh" prepare "$inputs/qa" "$run/diag"
bash "$u/assembly.sh" "$run/custom" "$run/asm"
# export.py 用与试验目录同名的 .log 核验 48 层尺度
trial() {
    local name=$1 src=$2 arm=$3
    shift 3
    bash "$u/run.sh" "$run/$src" "$run/$name" "$run/diag" "$arm" "$@" >"$run/$name.log" 2>&1
}
trial ef custom EF --full-diagnostics --repeat 8 --rotate 8
trial B w8a8 B --full-diagnostics --preheat "$run/diag" --repeat 8 --rotate 8
trial A bf16 A --full-diagnostics --preheat "$run/diag" --repeat 8 --rotate 8
for arm in X Y H O J K; do
    trial "$arm" w8a8 "$arm" --full-diagnostics --preheat "$run/diag"
done
for arm in N M C P V Q; do
    trial "$arm" custom "$arm" --full-diagnostics --preheat "$run/diag"
done
trial normN custom n --full-diagnostics --preheat "$run/diag"
trial swapM custom m --full-diagnostics --preheat "$run/diag"
trial D1 custom D --ids "$u/subset1.json"
trial D2 custom D --ids "$u/subset2.json"
python3 -B "$u/pages.py" "$run/ef" "$run/sel"
trial pages custom EF --ids "$run/sel/ids.json" --repeat 8 --rotate 8 --all-pages --preheat "$run/diag"
trial efPages custom EF --rotate 12 --preheat "$run/diag"
python3 -B "$u/export.py" "$run/phase" "$run/custom" "$run/efPages"
python3 -B "$u/pages.py" "$run/ef" "$run/sel" --check "$run/pages" "$run/pages.json"
bash "$u/zero_tail.sh" "$run/custom" "$run/zero"
python3 -B "$u/export.py" "$run/diagnostic" "$run/custom" "$run"/{ef,A,B,X,Y,H,O,J,K,N,M,normN,swapM,C,P,V,Q,D1,D2}
for script in analyse decompose decision resolution; do
    python3 -B "$u/$script.py" "$run/diagnostic"
done
~~~

`--n 4` 用于快速联通检查。`--ids 路径` 指定诊断索引列表，四个一组，顺序必须保留物理页位置。日常检查还可运行 `python3 -B "$u/stats.py"` 查看 20261229 逐题翻转。分析脚本需要 NumPy，可在本机对脱敏后的结果运行。原始权重、题目、token、激活、硬件 UUID 和 Docker 日志保留在服务器私有目录。发布 CSV 仅含匿名序号、摘要、低维评分与计时。


需要复原历史整数 PV 消融时执行 ef、B、A、zero 以及导出和统计，导出参数只列 ef、A、B。复现诊断时保留 ef 的原始预热次序，后续专门测速时给 ef 额外指定 `--preheat "$run/diag"`。传给 export.py 的每个试验具有独立的目录和日志。若只完成 D1，删去导出命令的 D2，所有涉及 D 的模型差值自动限制到共同子集。每个试验都使用绝对路径和私有临时容器。避免在同卡并行。按 Ctrl+C 终止的试验保留原始文件，重试另起目录。

## 仅做精度的附加组

正式计时与独立验收均使用原卡。以下对照只测数值。选择额外空闲卡时可同时启用三张，每个进程只见一张。三个参数对应 xpu-smi 的显示序号，脚本按 PCI 查找节点，检查设备 UUID，启动前再次检查占用。若无法保留三张空闲卡，先等待资源。每次从新的目录启动，避免覆盖已有结果。以下示例依次启动三个独立进程，分别保留自己的日志。权重组先用下节的 materialized.py 验证还原摘要。轻量开发组在两张辅助卡之间的分配固定在 dev24a.json 与 dev24b.json。

~~~bash
bash "$u/accuracy_only.sh" "$run" a1 "$card_for_first" > "$run/a1.log" 2>&1 & pid1=$!
bash "$u/accuracy_only.sh" "$run" a2 "$card_for_second" > "$run/a2.log" 2>&1 & pid2=$!
bash "$u/accuracy_only.sh" "$run" aw "$card_for_weights" > "$run/aw.log" 2>&1 & pid3=$!
wait "$pid1"
wait "$pid2"
wait "$pid3"
python3 -B "$u/auxiliary_cards.py" "$run/light" "$run/custom"
~~~

若因空闲卡余量不足在两组实验间退出，等同一张卡空闲后给原命令加第四个参数 `--resume`，另存一份调度日志。例如 `bash "$u/accuracy_only.sh" "$run" a1 "$card_for_first" --resume > "$run/a1-resume.log" 2>&1`。它会核对已完成配置的卡、输入摘要、运行状态和题号，只执行尚未创建目录的配置。若有一组中途失败，脚本会拒绝把残缺记录当成完整结果。

a1 与 a2 各包含 24 题。任意一道题的八种输入表示组合都在同一张卡上测完。aw 的六组原生消融另用一张卡，使用相同的 48 题。历史数据里如有已经完整跑过的控制组，可在第四个参数传入其根目录。脚本先检查物理卡和数据摘要，再仅选择相同的 48 题。若 h 和 H 的旧 384 题结果均存在，另列这一对早前已完成的结果。两组有重叠，不能相加。主表诊断集导出后执行下列命令。仅带出三个子目录下的 export 和根目录的 auxiliary_cards.json 即可在 CPU 上复核。

~~~bash
python3 -B "$u/auxiliary.py" "$run/light" "$export_dir/diagnosis" "$export_dir/auxiliary"
~~~

## 定标和舍入对照

反向查表试验从当前提交复制一个临时检出，修改本地副本中的短核、长核、指数表和 PyTorch 参考。生产目录保持原样。构建前后对照 [变体摘要](evidence/interpolation_builds.json)。命令在同一个已导出环境变量的 shell 运行。

~~~bash
python3 -B "$u/variant.py" "$run/mirror" reverse
(
    cd "$run/mirror"
    bash "$b/replay.sh" prepare "$run/r0base"
    bash "$u/assembly.sh" "$run/r0base" "$run/r0asm"
    bash "$b/tail.sh" timing "$run/r0base"
    # 这一步在 8K 失败。保留退出状态，不进入整模
    bash "$b/tail.sh" boundary "$run/r0base"
)
~~~

[反向查表 R](evidence/reverse_gate.json) 未通过首块的全量 PyTorch 同合同门槛。此项实验在此停止。后续在全新目录用下列命令读取该变体的输出和未归一化分母。取数和分析不计入正式时延。

~~~bash
bash "$u/capture_early.sh" "$run/mirror" "$run/r0base" "$run/earlyR"
bash "$u/capture_early.sh" "$PWD" "$run/custom" "$run/earlyF"
# 用下节 cpu 函数运行
cpu early_rows.py /trial/earlyR /trial/rowsR.json --reverse
cpu early_rows.py /trial/earlyF /trial/rowsF.json
~~~

平移 T 的复跑使用另一份副本。任意一项对拍失败都应停止，不进入整模。

~~~bash
python3 -B "$u/variant.py" "$run/shift" shift
(
    cd "$run/shift"
    bash "$b/replay.sh" prepare "$run/t0base"
    bash "$u/assembly.sh" "$run/t0base" "$run/t0asm"
    bash "$b/tail.sh" timing "$run/t0base"
    bash "$b/tail.sh" boundary "$run/t0base"
    trial T t0base T --preheat "$run/diag"
)
~~~

反向表保护 r 用 reverse_guard 代替 shift，新目录使用 guarded、r1base 和 r1asm，保留 R 的参考。它只适合定位短核数值问题，已在自然生成预热中触发设备异常。请勿将其作为整模入口。下面只给出局部验收通过后所用的离线取证步骤。

~~~bash
bash "$u/capture_early.sh" "$run/guarded" "$run/r1base" "$run/earlySafe"
cpu endpoint.py /trial/earlyR /trial/earlySafe /trial/endpoint.json
bash "$u/capture_early.sh" "$PWD" "$run/custom" "$run/stableProbe" "$run/D1"
cpu stable_oracle.py /trial/stableProbe /trial/stable-check.json
~~~

T 通过单算子后使用 48 题轻量开发组，和同批次的 E/F 比较。只在需要进一步测试时，等辅助精度任务全部结束后，在原卡上从相同的候选检出目录准备一个全新目录。下面的脚本先核对自然生成实际加载的三份程序和四个源文件摘要，再重新做两份尾块、五份算子全量对拍和九对固定轨迹。此时浮点和原生 W8A8 使用同张卡上此前固定轨迹的九次复跑。

~~~bash
python3 -B "$u/export.py" "$run/quickT" "$run/custom" "$run/efPages" "$run/T"
python3 -B "$u/screen.py" "$run/quickT"
# 可选的固定轨迹复查
bash "$u/measure_lookup.sh" T "$run/shift" "$run/T" "$run/measure-T" "$run/bf16" "$run/w8a8"
~~~

固定轨迹如需比较两个 Attention 版本，应读取两个独立目录的 device-route-verified-summary.json 中的 medians_s.candidate。同目录的 stock 是专家路由对照。

## 强制轨迹与逐层回放

下列命令接续诊断集试验。teacher 使用同一批自然生成里的真实 token，并按原始输出次序强制喂入。采样器仍记录每步 logits 和实际会采的 token。仅用于解释数值差异。每题 4 个分块、48 层各抽 15 个位置。4 题额外保存 5 层真实激活，作为回填锚点。详细快照、模型输出和原始日志始终留在个人服务器目录。给诊断预留足够空间。

~~~bash
details=(--detail 4 37 34 123 --layers 0 23 35 45 47)
printf '%s\n' '[4,37,34,123]' > "$run/deta.json"
trial trB w8a8 B --teacher "$run/B" B --ids "$u/cases.json" "${details[@]}"
trial trA bf16 A --teacher "$run/B" B --ids "$u/cases.json"
trial trF custom F --teacher "$run/B" B --ids "$u/cases.json"
for arm in E F; do
    trial "tr${arm}e" custom "$arm" --teacher "$run/ef" E --ids "$run/sel/ids.json"
    for group in m c; do
        opts=(--teacher "$run/B" B --ids "$run/deta.json" "${details[@]}" --match "$run/trB")
        if [[ "$group" == c ]]; then opts+=(--cascade); fi
        trial "tr$arm$group" custom "$arm" "${opts[@]}"
    done
done
page_args=(--teacher "$run/ef" F --preheat "$run/diag" --page-probe --ids "$u/page_trace.json")
trial trFp0 custom F "${page_args[@]}"
trial trFp1 custom F "${page_args[@]}" --rotated-trace
~~~

下面用相同镜像在 CPU 上读取快照。注意主机试验目录与容器内的 /trial 对应。局部比较中 m 分支在 MLP 前再次对齐，c 分支保留 Attention 误差对专家的影响。不得将回填后的下一词当作自然生成统计。

~~~bash
source "$b/runtime.sh"
cpu() {
    docker run --rm --pull=never --network none -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
        -v "$PWD:/study:ro" -v "$run:/trial:rw" -v "$P800_MODEL_DIR:/models:ro" \
        -v "$P800_TAIL_FIXTURES:/input:ro" -v "$inputs/qa:/qa:ro" \
        --entrypoint /root/miniconda/envs/python310_torch29_cuda/bin/python "$P800_IMAGE" \
        -B "/study/$u/$1" "${@:2}"
}
cpu materialized.py /models /trial/materialized.json
cpu trajectory.py /trial/traj /trial/{B,trB,trA,trF}
cpu trajectory.py /trial/etraj /trial/{ef,trEe,trFe}
cpu trajectory.py /trial/mtraj /trial/{B,trB,trEm,trFm}
cpu local_attention.py /trial/local /trial/{trB,trEm,trFm}
cpu local_attention.py /trial/cascade /trial/{trB,trEc,trFc}
cpu local_attention.py /trial/oracle /trial/{trB,trEm,trFm} --cases 4 --layers 0 47 --oracle
cpu projections.py /trial/proj /models /trial/{trB,trFm}
cpu experts.py /trial/expert /models /trial/{trB,trFm}
cpu page_metrics.py /trial/pgdiff.json /trial/{ef,trFp0,trFp1}
cpu retrieval.py /trial/slots.json /models /trial/diag /trial/{A,B,X,Y,ef}
python3 -B "$u/lookup_effect.py" "$run/slots.json" "$run/slots-stats.json"
~~~

上游机制组是单独的有目的抽样。先导出包含 B、C、E、F 的诊断目录，并用下列命令重建 64 题列表。若新运行确有分歧，报告新的名单和原因。固定组的历史名单见 [ups.json](ups.json)。

~~~bash
python3 -B "$u/upstream_cases.py" "$run/diagnostic" "$run/ups.json"
# 复用上面 384 题 N、M 的结果，严格抽取预先选定的 64 题。
python3 -B "$u/upstream_cases.py" "$run/diagnostic" "$run/ups.json" --replay "$run/diagnostic" "$run/upstream.json"
python3 -B "$u/check_zero.py" "$run/custom" "$run/zero" > "$run/zero-audit.json"
python3 -B "$u/casebook.py" "$run/diagnostic" "$run/patterns"
python3 -B "$u/trace_summary.py" "$run/diagnostic" "$run/traj" "$run/ts"
python3 -B "$u/trace_summary.py" "$run/diagnostic" "$run/etraj" "$run/ets"
python3 -B "$u/trace_summary.py" "$run/diagnostic" "$run/mtraj" "$run/mts"
cpu head_replay.py /trial/head.json /models /trial/{ef,trEe,trFe}
~~~

最后一项使用相同的末层输入和发布权重，在 CPU 上将词表投影改用 FP32 做反事实计算。只统计自然生成的共同前缀和第一次分叉。按需计算，不把强制轨迹的后续结果计入自然生成得分。

## 路由边界与激活误差传播

接续前面的同轨迹试验，保留已有的自然生成、`trB` 和 `trEc`、`trFc`。全量同合同回放很慢，可在同镜像、没有设备挂载的 CPU 容器中执行。要在启动前为个人试验留足磁盘空间。诊断重放只用于精度归因。

~~~bash
matched=(--teacher "$run/B" B --ids "$run/deta.json" "${details[@]}" --match "$run/trB")
cpu local_attention.py /trial/full /trial/{trB,trEm,trFm} --oracle
cpu capture_parity.py /trial/parity.json /trial/{trEm,trEc,trFm,trFc}
cpu route_boundary.py /trial/routeF.json /models /trial/{trB,trFm}
cpu propagation.py /trial/propagation.json /models /trial/{trB,trEc,trFc}
trial idsE custom E "${matched[@]}" --cascade --record-members
trial fixF custom F "${matched[@]}" --cascade --restore-members "$run/idsE"
cpu compare_members.py /trial/members.json /trial/{trEc,trFc,idsE,fixF}
trial trUm custom U "${matched[@]}"
cpu route_boundary.py /trial/routeU.json /models /trial/{trB,trUm}
cpu trajectory.py /trial/utraj /trial/{B,trB,trUm}
python3 -B "$u/trace_summary.py" "$run/diagnostic" "$run/utraj" "$run/uts"
cpu norm_check.py /trial/norm.json /models /trial/{trB,trUm}
trial ZU custom ZU --full-diagnostics --preheat "$run/diag"
python3 -B "$u/replay_evidence.py" "$run"
~~~

`trEc` 和 `trFc` 都在各个观测层用相同的模型激活作为输入。两者的区别为专家输入前是否经过生产整数 PV 区域。`propagation.py` 在 CPU 根据实际残差和投影输出重建 Top8，抽样与真机比对。另在 `idsE` 保存 E 全量专家编号，`fixF` 运行 F 的 Attention、O 投影、Norm 和 Router，只在进入专家内核前把 F 集合中多出的专家换成 E 集合中缺失的专家。保留 F 每个槽位的原始权重和两边共有的专家。若有多个替换项，按各自的路由槽位顺序配对。该反事实用来量出专家选择对局部输出的影响。它依赖 E 的答案，不能作为线上实现，也不用于速度和题目得分。

`U` 只改独立运行目录的三个 RMSNorm 文件并改用单独的入口符号。带残差的 Prefill RMSNorm 每个分块 95 次，包含 47 次投影前和 48 次专家前的处理。第一层不带残差的输入 Norm、单头 Norm、Decode 和所有 Attention 内核沿用 F。保留加法的 FP32 平方和，残差先按最近值写 BF16，中点远离零。把这份残差作为归一化的分子，乘完逆均方根和通道权重再写 BF16。沿用之前的逐行 INT8 编码。实验文件通过 [aligned_norm.py](aligned_norm.py) 按需生成。运行时校验原文件、改动后的摘要和 380 次实际派发。CPU 侧 [norm_check.py](norm_check.py) 覆盖所取的真实尾块完整 8,192 行，验证残差、Norm、码、尺度和恢复值。算子同合同误差与相对原生的差异分开。

重新导出全部诊断记录时，在第一次导出列表中添加 `"$run/ZU"`，选用新目录。R 首块失败，不进入自然生成。不要将 `tr*`、`fixF` 和 `idsE` 作为自然生成导出。明细的 `case` 是题组内序号，`seq` 是该进程内的运行顺序。包含题目、token、完整张量及容器元数据的文件不应提交。

## 最终验证和离线重算

验收只比较 A、B、E、F。Z、U、T 仅用于开发诊断。诊断与独立验收复用同一卡、同一模型版本、同套引擎和同样的图策略。复跑前先核对仓库里的 `lock.json` 和实际输入摘要。最后一组在每个进程中做 8 条不计分的自然预热，输入只来自原 384 题。主样本按固定次序每四条交替。同一次试验中的不同臂按设备页表摘要、输入摘要、单卡和阶段逐一对齐。

~~~bash
bash "$u/panel.sh" "$inputs/qa" "$run/diag" "$run/unseen"
python3 -B - "$u/lock.json" "$run/unseen/manifest.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
lock=json.loads(Path(sys.argv[1]).read_bytes())
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()==lock["manifest"]
assert lock["runs"]==["EF","B","A"]
PY
for arm in EF B A; do
    src=custom
    if [[ "$arm" == A ]]; then src=bf16; fi
    if [[ "$arm" == B ]]; then src=w8a8; fi
    bash "$u/run.sh" "$run/$src" "$run/fresh$arm" "$run/unseen" "$arm" \
        --preheat "$run/diag" --dataset unseen > "$run/fresh$arm.log" 2>&1
done
python3 -B "$u/export.py" "$run/confirm" "$run/custom" "$run"/{freshEF,freshB,freshA}
cpu retrieval.py /trial/fresh-slots.json /models /trial/unseen /trial/{freshEF,freshB,freshA}
cpu hotpot_positions.py /trial/fresh-pos.json /models /trial/unseen /qa
~~~

整套诊断完成后再输出汇总。下例中各目录都是接收者在自己的机器上重建的名称。容器路径与 CPU 函数见上文。若遇到中断，保留未完成目录，改用新目录完整重跑，并在下面的列表中只采用完整的那个目录。程序拒收没有完成标记的请求。新机器的二进制若与发布指纹不一致，先核对交接环境，不要把另一份编译产物当成本组复现。

~~~bash
series=(A B X Y H O J K C N M normN swapM P V Q D1 D2 ef ZU)
python3 -B "$u/export.py" "$run/all" "$run/custom" "${series[@]/#/$run/}"
cpu retrieval.py /trial/all-slots.json /models /trial/diag "${series[@]/#/\/trial\/}"
cpu hotpot_positions.py /trial/all-pos.json /models /trial/diag /qa
export_dir="$run/exported/evidence"
python3 -B "$u/package_results.py" "$run/all" "$run/all-slots.json" "$export_dir" --support "$run/all-pos.json"
python3 -B "$u/phase_effect.py" "$run/phase" "$export_dir/diagnosis" "$export_dir/phase_sweep"
python3 -B "$u/screen.py" "$run/quickT" --archive "$export_dir/quick"
python3 -B "$u/package_results.py" "$run/confirm" "$run/fresh-slots.json" "$export_dir" \
    --support "$run/fresh-pos.json" --diagnosis "$export_dir/diagnosis"
~~~

仓库内记录可在装有 NumPy 的普通 CPU 上复核，无需私有权重。在仓库根目录执行以下命令。最后一条生成离线逐题报告，输出路径可改成任意现有个人目录下的文件名。

~~~bash
python3 -B -m unittest discover -s research/accuracy_p800 -p 'test*.py'
python3 -B research/accuracy_p800/audit.py
python3 -B research/accuracy_p800/explore.py "$run/accuracy-p800.html"
~~~

报告默认展示 F → E，即关闭整数 PV。相反方向的结果见明细。报告里的首处分叉按第一个 token 为 1 编号，CSV 的 first 列从 0 开始。诊断组可同时查看换页后得失和原页重跑。换页与跨卡复核均不提供正式速度。

离线脚本重算逐题翻转、分层置信区间、各组等权贡献、成对时钟差、任务分项和完整表格。它能发现归档内部矛盾，不能替代真实设备复跑。试验会用到的输入与生成输出只保存在个人目录。受控重放产生的中间张量不应放入 Git。
