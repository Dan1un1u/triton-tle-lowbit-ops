# 在 BW1000 上复跑 M260 或开始下一个 MoE 实验

[S296 正式底座](../bw1000_pv/S296_HANDOFF.md) · [选型与留出规则](M260_PROTOCOL.md) · [整层数据流](DATAFLOW.md) · [实验台账](EXPERIMENTS.md)

**默认用 16 道开发题。** 性能先看固定轨迹，粗看精度用 `screen`，分析同题变化。只为确认机器或验证工具，无需跑全量。锁定有稳定收益的候选、准备正式验收时才做 384 题验证。第五组已经用于 M260 验收，不能拿它筛选参数或作为新候选的独立留出。

## 1　建立隔离的两份源码

从完整仓库检出研究提交 `857035f842b27018fa41a98dc591e60a0f6a47df`，作为下方的 `study`。S296 推理源码取 `bb1be271`，与 S296 发布标签中的脚本相互区分。宿主机用项目已有的直连方式，凭据留在个人电脑。查看利用率、进程和空闲显存后选一张空闲卡，把同一组 A/B 固定在同一张物理卡上。无需指定固定卡号。原始请求、权重、编译缓存和完整日志不进 Git。

先在 [RUNBOOK](RUNBOOK.md) 依次完成「选卡和运行目录」与「无修改的整模对照」，保留同一 Bash 会话。用原有镜像和模型。下面每次运行均要求新工作区。已经完成的结果不要覆盖。不要同时启动两个占卡过程。

~~~bash
test "$(git -C "$study" rev-parse HEAD)" = 857035f842b27018fa41a98dc591e60a0f6a47df
python3 -B "$study/$p/checkout_receipt.py" "$study" 857035f842b27018fa41a98dc591e60a0f6a47df
base=(--workspace "$root" --gpu "$gpu" --cases "$cases"
      --ref-src "$src" --reference "$job"
      --candidate p_duet --tail 164 --external-restore direct_four
      --gate-schedule write_s --down-schedule write_s --encode-schedule guarded --wave-budget norm4-code3)
capture_args=()
moe() {
    python3 -B "$study/$m/moe_runs.py" --prefix m260 "${base[@]}" "${capture_args[@]}" "$@"
}
collect() {
    # 857035f842b2 的汇总器另读平铺副本。缺失时只复制一次，随后逐字节核对。
    # 当前研究分支的汇总器可以直接读取子目录。无需重跑已经完成的模型。
    local folder
    for folder in "$root/m260d-aggregate" "$root/m260x-aggregate"; do
        if test -f "$folder/aggregate.json"; then
            if ! test -e "$folder.json"; then
                cp -n -- "$folder/aggregate.json" "$folder.json"
            fi
            cmp -- "$folder/aggregate.json" "$folder.json"
        fi
    done
    python3 -B "$study/$m/collect_report.py" "$root" m260 \
        "$root/m260-results-$1" --through "$1"
}
moe --print-only fixed
~~~

检查输出。应有 `--issue-serving`、`--decode-pair rgt`、`--packed-decode 164`、`p_duet+cross`。生产路径不能带 `--schedule-control` 或其它用来分解作用的交叉测量标志。单次转换对齐时应核对输出目录里真正加载的产物，不能只看命令名字。

## 2　只跑开发验证

~~~bash
moe capture
moe proof
moe counters
moe fixed
moe screen
moe witness
moe single
~~~

- `capture` 从 S296 重抓输入。Prefill 的四处真实路由位置为 0、60、120、191。已有同源的完整抓取时可以省略这一步，在第二步运行前设置 `capture_args=(--inputs "$CAPTURE/moe-input")`。保留来源证据。
- `proof` 单测两次专家投影、激活编码、归并和跨算子区间。外部 FP16 SwiGLU 的 `direct_four` 只在独立测量出现。整模里 Gate/Up 直接产生 BF16 乘积，按整行定标传给 INT8 Down。两种结果不能混用。
- `counters` 取第 191 处和 Decode 上的实机计数器。计数器重放会扰动时长，不能把带计数器的时间当作交付速度。
- `fixed` 为 16 对交替请求。固定输入轨迹用于比较速度及检查中间值。独立的设备跟踪用于归因。`screen` 在原题前 16 条上做自然生成，另取三类请求各一条，在计时之外逐层复核。`witness` 额外记录观察用的 Decode 中间值，不能拿它的时延充当候选。
- `single` 逐层打包 Down，不保留对照所需的另一份 9 GiB 行主序权重。它有自己的 12 轮固定轨迹和 16 题自然生成预检。

对照组应保留 S296 的 `pack4_kn`、Gate 87、`flip8`、`dpp16`、`guard43`、hidden、router、tail。Attention 每请求四段各 48 层。Decode 127 次图重放。候选 Gate 13、Tail 164 各 6096 次。只看 S296 外层的 Gate 87 标签会漏掉真实覆盖情况。核对 `decode_capture.overrides` 和时间线。

## 3　精确复现已锁定的评测

以下使用私有目录的原题组和第五组 `PANEL5`。缺少后者时按 [RUNBOOK 的题包生成方法](RUNBOOK.md) 设置 `SOURCE`、`TOKENIZER`、`FIRST`、`PANEL`，在新的题包目录生成第三到第五组。已存在验封的第三、四组时只生成第五组。

~~~bash
# 只在从头重建三组时运行此段
mkdir -m 700 "$root/panels"
python3 -B "$study/$m/panels.py" --source "$SOURCE" --cases "$cases" \
    --tokenizer "$TOKENIZER" --old1 "$FIRST" --old2 "$PANEL" \
    --out "$root/panels" --series 3 4 5
PANEL5="$root/panels/panel5"
~~~

~~~bash
moe lock
collect fixed
moe primary
collect primary
moe independent --panel "$PANEL5"
collect independent
~~~

`lock` 每次研究只写一次。不要在结果出来后重新选型、改题或改注册文件。收集器只接受新的输出目录。原题顺序为 AITER BF16、成对 S296 和候选、原生 W8A8。第五组顺序相反。两组各 192 条 HotpotQA、96 条 SQuAD、96 条长文检索。题目独立但 SQuAD 有文章复用。开发阶段的 16 道原题已经包含在原题 384 条中。

## 4　另做干净检出与单份部署

单份部署不新开另一个 S296 模型。保留第三步的主测，重新检出同一提交、抓取输入和编译，确认两份候选同源后只跑原题组。部署过程的时间和显存另报。

~~~bash
clean="$root/src/clean260"
git -C "$study" worktree add --detach "$clean" 857035f842b27018fa41a98dc591e60a0f6a47df
moec() {
    python3 -B "$clean/$m/moe_runs.py" --prefix m260c "${base[@]}" "$@"
}
moec capture
moec proof
python3 -B "$clean/$m/rebuild_check.py" "$root/jobs/m260" "$root/jobs/m260c" \
    "$root/jobs/m260capture/moe-input" "$root/jobs/m260ccapture/moe-input" \
    "$root/m260rebuild.json" --name p_duet --mode 164
python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["verified"]' "$root/m260rebuild.json"
python3 -B "$clean/$p/checkout_receipt.py" "$clean" 857035f842b27018fa41a98dc591e60a0f6a47df
python3 -B "$clean/$m/launch.py" --ref-src "$src" --root "$job" \
    --gpu "$gpu" --cases "$cases" --out "$root/jobs/m260deploy" \
    --telemetry --issue-serving --arms p_duet+cross --solo-decode rgt \
    --pack-per-layer --release-row-control --packed-decode 164 --audit-dev \
    --op-proof "$root/jobs/m260cop" --decode-proof "$root/jobs/m260cdec" \
    --compact-proof "$root/jobs/m260cco" --primary-replica "$root/jobs/m260dpair" \
    "$root/m260selection.json" "$clean" natural
python3 -B "$clean/$m/devpanel.py" "$root/jobs/m260dpair" "$root/m260deploy.json" \
    --single-copy "$root/jobs/m260deploy" --registration "$root/m260selection.json"
collect rebuild
~~~

若第二步复用了旧输入，把第一处 `m260capture/moe-input` 换成当时实际使用的目录。脚本会检查抓取来源、数值与二进制身份。干净检出按 Git 工作树隔离，仍复用原官方镜像、驱动和检查点。历史源码有混合换行。检出检查逐项比对 Git 树内的实际字节、暂存区和额外文件，避免仅按换行过滤后的状态判断。

## 5　继续开发

从上述研究提交另建个人分支，先只改变一个参数或实现，使用新的私有工作目录和新的运行前缀。改动放在 `ffn_*` 研究文件，通过 `launch.py` 装载。先用 `proof` 在同一组实机路由上验值，随后用 `fixed` 查看派发和完整子图。开发命令可用 `--print-only` 检查。若要切换 `--wave-budget`，即使二进制完全相同也要检查实际动态 LDS 和调用次数。改变调度、布局或整行量化规则都应先建立新的预期身份和独立数值参考，不能取消原有断言。

正式验收前需要另选未参与调参的题目并预先登记。复跑本报告的原题和第五组适合回归检查。两份旧题均不能再给后续新方法充当全新的留出集。

## 6　开发题集和验证题集

日常开发固定使用原题第 0 片的 16 道题，含 6 道 HotpotQA、6 道 SQuAD、4 道检索。自然生成、输入长度和评分规则与正式验证相同。每多答对一题改变 6.25 个百分点，只能判断粗略趋势。先复用同源的原生 W8A8 对照，与 S296 及候选逐题配对。全量验证的入口见第 3 节，不能把这 16 题的成绩当作独立结果。

**优先复用已有对照。** `tools` 指向包含本节工具的研究分支检出目录。已有 `screen` 记录时，第一段只读本地记录，不占卡。没有原生对照时，直接使用第 1 节的变量执行注释中的一次性命令，只生成 16 条。不要重复启动全量评测来填充缓存。

~~~bash
native="$root/jobs/m260dnative"
# 若无同源历史记录，改用新的目录并先运行以下两行
# native="$root/jobs/native16"
# python3 -B "$tools/$m/launch.py" --ref-src "$src" --root "$job" --gpu "$gpu" --cases "$cases" --out "$native" --limit 16 native
python3 -B "$tools/$m/dev_trend.py" --native "$native" --pair "$root/jobs/m260nat"
~~~

对新候选，在含有本节工具的个人分支上完成 `capture` 和 `proof`，并把第 1 节的 `moe` 函数指向自己的提交和新前缀，随后执行 `moe screen --native-control "$native"`。只加载一次候选与 S296 的同卡配对引擎，跳过重新加载 BF16。看 `-trend.json` 中相对原生 W8A8 及相对 S296 的答对数、转对、转错、输出序列变化数和各任务部分分。这里没有正式的速度或精度结论。老版本 `857035f8` 复跑仍用原来的 `moe screen`，可在跑完后调用上面的离线工具。

**只有需要检查跨卡一致性时才执行下面的命令。** `--reference` 指向已有 16 题对照，也可从历史原题记录中只取这 16 道。准备步骤里的 `src` 仍指向干净的 S296。确保没有同场计时正在进行。检查器默认单卡，例子显式选择了两张。第一次双卡实测每卡加载权重约 143 秒，历史单卡约 83 秒，未发现 16 题冷启动能从分卡中获得明确收益。见 [M265](EXPERIMENTS.md#m265只在开发题上检查评分与分卡)。

~~~bash
args=(--cases "$cases" --ref-src "$src" --reference "$native"
      --out "$root/jobs/quality-native" --cards 2)
python3 -B "$tools/$m/quality_only.py" "${args[@]}" --preview
python3 -B "$tools/$m/quality_only.py" "${args[@]}"
~~~

预览不会占卡。正式启动重新检查，开发验证至多使用两张空闲卡，至少保留两张空闲。可用 `--devices` 限定允许使用的 render 节点。每卡一个单卡 TP=1 实例，沿用设备锁和忙碌检查。双卡时每卡 8 题，各含 3/3/2 题，单卡时 16 题。合并要求题号和输入哈希一一匹配，不重不漏，检查自然生成、四次 8K 调度和每题 127 次图重放，按任务记录答案和评分的变化。跨卡汇总不提供模型时延。只有显式指定 `--full-regression` 才能做必要的原题全量回归。

M260 的算子、Attention、图捕获证明绑定实际卡，不能把其记录复制成其它卡的证明。这里不打开任何留出集，也不允许将跨卡结果送入正式验收。正式 A/B、单份部署及 profiler 实验继续独占同轮所选的一张卡。

若两个进程都跑完了各 8 题的原生 W8A8 检查，可在原始工作目录用下列命令核对分卡开销。时区参数按容器实际日志填写。示例的日志使用 UTC+8。单卡为历史大题组时按第 16 道答案前后两条日志的时间戳给出区间，单卡只有 16 题时使用答案文件落盘时间。计算依赖初始文件时间。

~~~bash
python3 -B "$tools/$m/quality_cost.py" "$native" "$root/jobs/quality-native" --log-utc-offset 8
~~~

## 7　单独复核并发与 Decode 归因

下列均为开发期诊断。先完成本次 M260 的开发及正式锁定，勿把诊断加入锁定流程。用宿主机变量 `clock_src`、`probe`、`factor` 分别指向 `47bbd5d43e7f`、`58b58b9346da`、`5c03fc8e94fd` 的干净检出。首次采样的抓取目录在 `cap` 中指定。若取用同源的存档抓取则替换第一行。

~~~bash
cap="$root/jobs/m260capture/moe-input"
study_cli() {
    local source=$1 name=$2
    shift 2
    python3 -B "$source/$m/launch.py" --ref-src "$src" --root "$job" \
        --gpu "$gpu" --cases "$cases" --out "$root/jobs/$name" "$@"
}
clock_record="$root/m247d-op.json"
study_cli "$clock_src" m247d --inputs "$cap" \
    --arms s296 tier61 pd16 p_u1 p_top8 p_issue p_duet --rounds 23 lab \
    --wave-area --gate-schedule write_s --down-schedule write_s --burst 3
python3 -B "$clock_src/$m/wave_area_review.py" "$root/jobs/m247d" \
    "$root/jobs/m260op" "$clock_record"
for i in 0 60 120; do
    q=m263loc$i
    if test "$i" = 120; then q=m263; fi
    study_cli "$probe" "$q" --inputs "$cap" \
        --arms s296 tier61 pd16 p_u1 p_top8 p_issue p_duet --rounds 23 lab \
        --pmc --wave-pmc "$i" --gate-schedule write_s --down-schedule write_s --burst 3
    python3 -B "$probe/$m/reduction_counters.py" "$root/jobs/$q/ffn-pmc.json" \
        "$clock_record" "$root/$q-op.json"
done
~~~

该诊断用同一份程序和相同输入下的无插桩时间，不用计数器回放时间。仅在 `clock_record` 为同板、同次采集、相同二进制的 M247d 结果时执行后处理。原时钟实验在 M260 锁定之前用 M258 的同一份程序验证。额外用 M260 的产物在实机核过，除被核对版本的提交编号外，全部字段相同。

~~~bash
args264=(--telemetry --arms s296 p_duet+cross --decode-pair rgt
         --op-proof "$root/jobs/m260op" --decode-proof "$root/jobs/m260dec"
         --packed-decode 164 --compact-proof "$root/jobs/m260co"
         --dev-crossover "$root/jobs/m260nat" "$study" --audit-dev --limit 16)
for i in a b c d; do
    order=()
    if [[ "$i" == b || "$i" == c ]]; then order+=(--candidate-first); fi
    study_cli "$factor" "m264$i" "${args264[@]}" "${order[@]}" natural
    python3 -B "$factor/$m/stage_attribution.py" \
        "$root/jobs/m264$i" "$root/jobs/m260nat" "$root/m260selection.json" \
        "$root/m264$i-stages.json"
done
~~~

此入口限定原题前 16 个开发输入，先核对同题的正常执行，再用固定的两套 Prefill 和两张 Decode 图做四种组合。只替换观测驱动，加载的计算源文件和算子库与锁定检查一致。在请求循环外单独采集三类问题的设备时间线。

全部取回后可以在含有证据的研究分支上离线复核。以下命令只读脱敏摘要，不会调用 GPU。

~~~bash
python3 -B research/moe_bw1000/residency_audit.py
python3 -B research/moe_bw1000/stage_attribution.py --review research/moe_bw1000/evidence
~~~

`conditional_decode_ms` 保存各组合的实测均值。`sensitivity` 为对两份已发布测量的算术估计，仅从 S296 整请求中扣除同组的 Prefill 减时，其余环节按原耗时保留。
