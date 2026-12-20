# 910C 混合 INT8 PV 复跑手册

## 先确认要测的版本

- 模型固定为 Qwen3-30B-A3B-Instruct-2507。A 为冻结 W8A8 C8，B 只切换 C8 的 16K、24K、32K Prefill PV 路径。8K 首块保留原生路径，Decode 继续用相同的 `arg_cache`，两边都用 `pipe8` SwiGLU。
- 32,768 个输入 token、128 个输出 token、并发 1、单板双 die、TP=2。vLLM 的外层批预算为 32,768，Attention 在内部以 8,192 个新查询推进。vLLM 用 `FULL_DECODE_ONLY`。单算子另行捕获并重放 NPU 图。
- 依赖已有的 910C 交接环境。基线源码在服务器 `/data/flagos-qwen3-int8-2507/source/triton-tle-lowbit-ops`，对应交接提交 `ec7c39f`。运行前由脚本校验相关源码、镜像 ID 和 C8 二进制。主机上还需要 `reports/quant-attention-resume-Jt8gkS` 的捕获、构建和回放输入，以及 `reports/quant-attention-resume-migration-bpGYpi` 的整模交接目录。Git 只存研究源码和汇总证据，权重、捕获张量、原始题目与容器留在受控服务器上。
- 先在服务器执行 `npu-smi info -m` 和 `npu-smi info`，选一块两个 die 都空闲的板。本文举例用板 6。脚本会检查映射、等待交接环境的锁并检查设备占用。若另有人在用，另选空闲板并在该板从头建两份单算子结果。不要停止别人的容器。
- 在研究分支的独立副本中进入 `research/pv_quant/pv8_910c`。用同一个 Bash 会话执行下面的命令。无需改动正在使用的交接目录。保留 Python 的断言检查。完整重放和 PyTorch 对拍需要几十 GiB 磁盘和较多 CPU，避免和正式计时并发。

```bash
set -euo pipefail
umask 077
board=6
project=/data/flagos-qwen3-int8-2507
out=$(mktemp -d "$project/reports/pv8-notes-XXXXXX")
printf '日志目录 %s\n' "$out"
R=c8-paged-int8-pv-replay-v11
run_case() {
    local tag=$1
    shift
    test ! -e "$out/$tag.log"
    python3 -B -u "$@" 2>&1 | tee "$out/$tag.log"
}
field() {
    awk -v prefix="$1" '$1==prefix {v=$2; n++} END{if(n!=1)exit 1; print v}' "$out/$2.log"
}
```

## 单算子和同合同 PyTorch

```bash
run_case tail run.py --board "$board" --rounds 60 --profile --future-test
run_case mid run.py --board "$board" --context 16384 --rounds 60 --future-test
tail_work=$(field REPLAY tail)
mid_work=$(field REPLAY mid)
python3 -B summarize.py "$tail_work/$R/report.json"
python3 -B summarize.py "$mid_work/$R/report.json"
run_case tail_cpu verify.py "$tail_work" --threads 6
run_case mid_cpu verify.py "$mid_work" --threads 6
```

- 两份 TP 输入逐一在同一 die 测。32K 对比冻结 `shared-s8.o`、新核和 CANN FP16，16K 对比冻结 `shared-f16.o` 与新核。两种冻结核的 PV 都是 BF16，文件名指 QK 写回精度。
- 主表取 `times` 的 60 次完整图时延中位数。它从新 K/V 写页开始，包括 Q 处理、需要的 V 准备、主核及回退。历史已写页沿用相应布局。另列 `ready`，从输入就绪开始。编译、捕图、调试输出和计数器采集在计时之外。不要把单个 CCE kernel 的时间当成完整 Attention。
- `--future-test` 在计时后主动改变不可见的 V 后缀。逐截点核对可见输出、后续输出、定标变化和恢复情况。还用正常、压力、边界输入核对拒绝标记与回退结果。此测试固定 Q、K 和原始缓存尺度，覆盖 PV 内部分块的因果性。
- `verify.py` 在禁网 CPU 容器中独立重算，读实机的 Q/K/V 码、尺度、真实 BF16 输入和结果。核对 K/V 码和中心，在 CPU 上从 BF16 的 Q 重新量化，用复算码计算 QK。另报与实机 Q 码不同的元素数，每个差值最多一个码位。保留原始 Fixpipe、掩码、舍入、P 高位码和余量码、分母和恢复规则。误差为每份输出张量的整体相对 L2。

## 接入冻结 C8，并采集同一次推理的对照

```bash
pair=(live.py "$tail_work" --mid "$mid_work" --board "$board" --no-expand)
run_case timing "${pair[@]}" --rounds 16
timing=$(field PAIRED timing)
python3 -B summarize.py "$timing/c8-result.json"

run_case natural "${pair[@]}" --rounds 0 --natural --capture --raw --float-qk --all-q --teacher
natural=$(field PAIRED natural)
python3 -B summarize.py "$natural/c8-result.json"
```

- `--no-expand` 跳过候选的整份 BF16 V 展开。冻结对照仍做原有展开。影子检查时，给候选的旧 BF16 暂存区写入 NaN，验证候选不依赖它。候选的 KV 视图只在 Prefill 用，原 C8 缓存保持不变。
- 正式计时每个版本预热两次，随后做 16 对，按 AB、BA 交替。用归档输出轨迹固定 Decode 工作量。验证两个 rank 各 48 层 × 3 次派发、各 127 次解码图重放，另查回退、库版本和二进制指纹。Prefill 从调度到首 token，Decode 从首 token 到末 token。全请求直接取墙钟，包含两段之外的框架开销。
- `--natural` 自由生成和 `--teacher` 同前缀分布检查不计入性能。影子模式在每层用同一份 C8 输入同时算两次，后续层消费冻结输出，便于把单层 PV 误差与跨层传播分开。成对任务评测另用独立自由生成。固定轨迹相同不能证明生成一致。

## 逐层对拍和消融

```bash
run_case panel_mid run.py --board "$board" --panel "$natural" --export-all \
    --panel-rounds 6 --context 16384
run_case panel_tail run.py --board "$board" --panel "$natural" --export-all \
    --panel-rounds 8
panel_mid=$(field REPLAY panel_mid)
panel_tail=$(field REPLAY panel_tail)
run_case link check_link.py "$natural" "$panel_mid" "$panel_tail"
tail -n 1 "$out/link.log" > "$out/link.json"

run_case ref_mid verify.py "$panel_mid" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 24
run_case ref_tail verify.py "$panel_tail" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 8
run_case ablation ablate.py "$panel_tail" --workers 8 --threads 4
```

- `check_link.py` 核对两个分支各 288 个完整输出的字节指纹。必须使用同一次 `natural` 采集回放。即便提示完全一致，不同推理进程中的上游舍入也可能影响后层张量。
- 每个上下文有 48 层 × 2 rank，每份包含全部 8,192 个新 query、16 个头、每头 128 维。层回放已给 Q 码、K/V 页和尺度，两边分别准备完整 V 后运行。这个辅助边界不同于前面的新 KV 写入计时。24K 与 32K 在整模里共享一轮 V 准备。
- 整模逐层回放直接使用实际 Q 码，可隔离 Q 在不同设备上的舍入差异。`verify.py` 可根据空闲 CPU 资源减少 worker 数量和每个 worker 的线程，或改为 `--cpu-offset 0 --cpu-step 1`。全量对拍分别记录同合同 PyTorch、冻结 C8、固定量化 QK 与 V 的浮点 PV，以及由原始 BF16 QKV 计算的 FP32 参考。最后一项包含上游量化误差。
- `ablate.py` 在 32K 尾块每份输入等距选取 192 行，覆盖全部层、rank 和本地头，逐项切换开头两项的分离计算、最近页的第二个 INT8 码和历史 V 的中心化。另用同一份浮点 P 对照旧版只保护起始位置与新版同时保护前两个位置的 V 误差。该表只比较数值，不用于推断设备时延。脚本会拒绝带回退行的采集。

## 下游任务

使用 [LongBench v2](https://longbench2.github.io/) 的[数据](https://huggingface.co/datasets/zai-org/LongBench-v2/blob/main/data.json)、[官方直接回答模板](https://github.com/THUDM/LongBench/blob/main/prompts/0shot.txt)和[答案提取规则](https://github.com/THUDM/LongBench/blob/main/pred.py)。这是固定 32K 的内部回归。把模板包在 Qwen 单轮对话中，用模型分词后保留长度至少 32,768 的全部样本。每道题保留首尾各 16,384 个 token，贪心生成 128 步，评分只取第一个消息结束符之前的内容。未解析出选项计错。所有题使用相同的归档 K/V 校准，评测期间固定。分批只为控制单次作业大小。

下载二者到服务器的私有目录，文件名按下例放好。脚本只读取准备好的文件，另外校验原始文件和分词器的 SHA-256。若上游内容已变，先核对数据版本。镜像内运行时禁网，权重和数据无需经本地中转。

```bash
assets=${PV8_ASSETS:?请指向含 data.json 和 0shot.txt 的私有目录}
assets=$(realpath "$assets")
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --runtime=runc --network none --pull=never --ipc=private \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$project/models/int8/tokenizer.json:/tok.json:ro" \
  -v "$PWD:/src:ro" -v "$assets:/assets:ro" -v "$out:/out:rw" \
  -w /src --entrypoint /usr/bin/nice "$image" \
  -n 15 python3 -u prepare_longbench.py /assets/data.json /assets/0shot.txt \
  /tok.json /out/lb32 --batch 64 --workers 6
manifest="$out/lb32/manifest.json"
extra=()
again=()
tasks=()
for block in "$out"/lb32/block*.json; do
    tag=$(basename "$block" .json)
    run_case "$tag" "${pair[@]}" --rounds 0 --natural --longbench "$block"
    tasks+=("$(field PAIRED "$tag")/c8-result.json")
done
run_case bf16 float_control.py "$manifest" --board "$board"
bf16=$(field PAIRED bf16)
```

- 每组内，新旧 W8A8 在一个引擎中逐题交替先后顺序。正式任务不使用固定输出，逐题核验两个 rank 的 Decode 图重放与 C8/PV 二进制派发。答案生成结束后，每道题另跑一次影子检查，每层把同一份输入交给两个 Attention 实现，保留冻结输出供下一层使用。对每份输出全部元素计算 L2。题目正确率来自前两次独立生成，影子请求不计分也不计时。
- `float_control.py` 按相同输入运行原始 BF16 权重和归档浮点入口。先在同一输出轨迹上计时，随后放开生成，逐题记录图重放次数。该控制组在另一个进程运行，适合报告整体部署效果。PV 的净贡献以进程内 W8A8 A/B 为准。
- 不对比不同版本各自生成的中间状态来隔离 PV 误差。任务正确率、题目得失和张量误差分别统计。协议与官方榜单的采样、长度及题目覆盖均有差异。

## 反转每题的新旧版本顺序

初次对照已逐题采集整层误差。为区分模型自由生成的自身波动与 PV 变化，再使用同一批输入复测。第二轮每题仍做两次独立生成，先后顺序与第一轮相反，继续核对权重、候选二进制和图重放，省略已经做过的逐题第三次影子请求。原始 BF16 同样独立跑两次。两轮结果按同一题的两次正确率取平均，置信区间按题重采样，样本量仍为 387。

```bash
repeated=()
for block in "$out"/lb32/block*.json; do
    tag="again_$(basename "$block" .json)"
    run_case "$tag" score_repeat.py "$tail_work" --mid "$mid_work" --board "$board" \
        --no-expand --rounds 0 --natural --longbench "$block"
    repeated+=("$(field PAIRED "$tag")/c8-result.json")
done
run_case bf16_repeat float_control.py "$manifest" --board "$board"
bf16_repeat=$(field PAIRED bf16_repeat)
again=(--repeat-bf16 "$bf16_repeat/bf16.json" --repeat-tasks "${repeated[@]}")
```

## 用额外的长文检查误差

性能归档用的是固定的随机 token 序列。开发时再从未计分的短样本中取两个文档拼成长输入，校准仍用归档请求。不要把开发用例算入 387 题的得分。以下命令复跑多文档用例，另可将 `articles` 换成 `mixed` 等预设。运行前先完成上节的数据准备。

```bash
run_case prose development.py "$manifest" "$assets" articles "$tail_work" \
    --mid "$mid_work" --board "$board" --no-expand --rounds 0 --transfer \
    --capture --raw --float-qk --all-q
prose=$(field PAIRED prose)
run_case prose_mid run.py --board "$board" --panel "$prose" --export-all \
    --panel-rounds 6 --context 16384
run_case prose_tail run.py --board "$board" --panel "$prose" --export-all --panel-rounds 8
run_case prose_link check_link.py "$prose" "$(field REPLAY prose_mid)" "$(field REPLAY prose_tail)"
tail -n 1 "$out/prose_link.log" > "$out/prose_link.json"
run_case prose_ref_mid verify.py "$(field REPLAY prose_mid)" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 24
run_case prose_ref_tail verify.py "$(field REPLAY prose_tail)" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 8
run_case prose_ab ablate.py "$(field REPLAY prose_tail)" --workers 8 --threads 4
extra=(--prose "$prose/c8-result.json" "$(field REPLAY prose_mid)/$R/report.json" \
    "$(field REPLAY prose_tail)/$R/report.json" "$(field CHECKS prose_ref_mid)" \
    "$(field CHECKS prose_ref_tail)" "$out/prose_link.json" "$(field CHECKS prose_ab)")
```

提交的结果包含 `articles` 全量对拍。跳过这一节时保留 `extra=()`，汇总不会包含长文开发样本。换其他预设时独立记录，勿把其他预设以 `articles` 名义打包。如果改了开发用例的编译版本，须用新的整模采集重新核对字节指纹。带回退的用例可以运行 `verify.py` 做同合同检查，`ablate.py` 仅支持无回退的用例。

## 导出可复核的证据

```bash
python3 -B pack_results.py --tail "$tail_work/$R/report.json" --mid "$mid_work/$R/report.json" \
    --tail-check "$(field CHECKS tail_cpu)" --mid-check "$(field CHECKS mid_cpu)" \
    --timing "$timing/c8-result.json" --natural "$natural/c8-result.json" \
    --panel-mid "$panel_mid/$R/report.json" --panel-tail "$panel_tail/$R/report.json" \
    --ref-mid "$(field CHECKS ref_mid)" --ref-tail "$(field CHECKS ref_tail)" \
    --link "$out/link.json" --ablation "$(field CHECKS ablation)" \
    --bf16 "$bf16/bf16.json" --manifest "$manifest" --tasks "${tasks[@]}" \
    --previous ../throughput_results.json "${again[@]}" "${extra[@]}" --out "$out/evidence"
python3 -B audit.py "$out/evidence"
```

`pack_results.py` 输出到新目录，校验同板、原始输入、二进制、回退、全层覆盖和题目集合。只保留统计、配对样本和指纹。复核已提交表格只需在本目录执行 `python3 -B audit.py`，无需加载权重或安装 PyTorch。配对置信区间用固定种子的 5,000 次重采样计算。模型时延按一对请求抽样，任务得分按题抽样。

可选的 `--pilot` 接收先导三题上旧候选的 `c8-result.json`。本次归档使用该选项记录了失败案例。它只用于检查题目、上游配置和误差，并不参与新版本的计时、得分或误差汇总。复跑时无须取回旧候选。

`--previous` 是历史固定倍率性能探针的独立记录。导出时会核对测试输入与 C8 二进制，不能把历史数据当成本轮同场测量。

如需从保存的表格重建离线报告，可在本目录运行 `python3 -B report.py "$out/910C-PV.html" --data "$out/evidence"`。省略 `--data` 时使用已入库的 `evidence` 目录。浏览器在本地直接打开即可。

## 常见问题

- 入口、镜像或冻结输入的指纹不一致时，先找回当前版本依赖的交接件。只开启独立的 `low_bit_paged_attention` 参数不能复现 C8。
- `PAIRED` 指向整模输出，`REPLAY` 指向单算子运行根目录，`CHECKS` 指向 CPU 结果文件。进程正常退出后再读取结果。运行中间的 JSON 可能还未写全。
- 如果日志中的 `PV_SHADOW` 有输出，说明正在无计时核验。不能取这段墙钟当正式 Prefill。若 `check_link.py` 报两边同时不匹配，先检查层回放是否来自同一次整模采集。
- 临时目录包含指向归档内容的符号链接。保持临时目录和交接原件分离。禁止跟随链接修改或清理交接文件。

## 针对两个异常单独复跑

三页版在一份真实长文张量上超线。另一份输入出现安全阈值分歧。下列操作不计入吞吐或任务正确率。需要前文生成的任务清单、同一板上的中段和尾段结果。两个输入都通过请求摘要选定，不使用答案。若要对比旧版，在单独的副本中检出三页版研究提交 `e776c750ab`，并将 `PV8_D3` 指向其中的 `research/pv_quant/pv8_910c`。

```bash
d3=${PV8_D3:?请提供三页版源码的绝对路径}
d3=$(realpath "$d3")
case_sha=c644d657adf4c9125bea30af1c74ad7b862fe09478924176eb5cdbf95b269906
guard_sha=ea69459e7c7502824c63468f877aa4f443727fa5a18c3569830a9f88a5a9c054
for name in incident guard; do
    h=$case_sha
    if [[ $name == guard ]]; then h=$guard_sha; fi
    run_case "grab_$name" recheck.py "$manifest" "$h" "$tail_work" \
        --mid "$mid_work" --board "$board" --no-expand --rounds 0 --transfer \
        --capture --raw --float-qk --all-q
done
src=$(field PAIRED grab_incident)
guard=$(field PAIRED grab_guard)
run_case compare3 "$d3/run.py" --board "$board" --panel "$src" --export-all --panel-rounds 8
run_case compare6 run.py --board "$board" --panel "$src" --export-all --panel-rounds 8
python3 -B shared_capture.py "$out/incident" --build "$src/c8-result.json" \
    "$(field REPLAY compare3)/$R/report.json" "$(field REPLAY compare6)/$R/report.json"
run_case verify_incident verify.py "$(field REPLAY compare6)" --workers 16 --threads 6 --cpu-step 2 --cpu-offset 8
run_case mask6 guard_panel.py 1 2 --board "$board" --panel "$guard" --export-all
run_case mask3 "$d3/guard_panel.py" 1 2 --board "$board" --panel "$guard" --export-all
diag=$(field REPLAY mask6)
cpu_args=(--rm --runtime=runc --network none --pull=never --ipc=private
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1
    -v "$PWD:/src:ro" -v "$guard:/cap:ro" -v "$diag/$R:/results:ro"
    -w /src --entrypoint python3 "$image" -B)
docker run "${cpu_args[@]}" guard_distance.py /cap > "$out/guard-distance.json"
docker run "${cpu_args[@]}" guard_tile.py /cap /results > "$out/guard-tile.json"
```

每次重新从模型提取输入可能受上游 MoE 归约误差影响。先检查 `mask6` 的 `report.json` 中是否出现不同的整块判定，再运行最后一个命令。若两边恰好同判，则本次没有分歧块，`guard_tile.py` 会拒绝生成对照。用已保存的同一次捕获做独立重放可消除上游运行差异。`guard_distance.py` 在 CPU 上模拟 FP32 与两种半精度舍入次序，只用来确认距阈值的量级。真正的回退标记和逐位检查必须读取实机记录。

## 只改变调度的两组实验

`WF` 延后等待上一批写出，利用乘加生成余量码。`WFU` 再把六个工作槽循环体展开，使用固定事件号。两个实验均在独立目录运行，未用于正式整模。

```bash
for trial in WF WFU; do
    python3 -B schedule_variant.py "$trial" "$out/$trial"
    run_case "test_$trial" "$out/$trial/run.py" --board "$board" --rounds 36 --profile
done
```

## 原固定倍率快版和两个新版本的同场对照

这组测试使用三份已保存的二进制。脚本按摘要核对历史探针、三页版和六页版，也核对两份工作区布局和冻结 C8。若使用其他版本，不能沿用该组对照的身份。交接环境中原有的三个目录如下。

```bash
run_case five matched_fast.py --board "$board" --rounds 60 \
    --probe "$project/reports/quant-attention-resume-pv-cmaa0er2" \
    --three "$project/reports/quant-attention-resume-pv-ussmqpoi" \
    --six "$project/reports/quant-attention-resume-pv-1w3l7cou"
```

脚本单独建一个工作目录，使用每个实现各自的 V 准备、KV 写页和回退。在同一 die、同一输入上轮换 C8、固定倍率探针、三页、六页、CANN FP16 的运行顺序。每条路径占每种次序 12 次。先计完整图，再计输入就绪图。QKV 摘要及每种自研核在观测、完整图、就绪图的输出一致性都要核对。相对 L2 以冻结 C8 的全部 8,192 × 16 × 128 个输出为分母。CANN 使用 FP16 输入，只用作性能对照。固定倍率版的误差很大，只在单算子对照中运行。

在保存的研究提交上，离线运行以下命令。需要 Python 3.10 或更高版本，不使用 `-O`，无需连接服务器。

```bash
python3 -B audit.py
python3 -B audit.py evidence_3
python3 -B diagnostics.py
python3 -B compare_depth.py
```

前三项分别核对六页、三页和同输入的额外对照。最后一项按请求比较两次独立实验的误差分布，并单列在确定六页参数时保留的两批长文。两次独立启动模型的上游激活可能变化，单看两次任务的 L2 差值无法把全部影响归到保护范围。严格的同一份 QKV 对照见 `diagnostics/incident` 和 `diagnostics/articles`。

## 分析输出长度和回答格式的影响

以下两组是在看过首轮任务得分之后增加的诊断。只按相同题目配对，不能替换 128 输出的主结果。两组都沿用同一份实际 32K 输入和两份 PV 二进制，重用原先的 128 输出校准。之后分别改变生成上限或回答开头。每个任务在独立临时目录中启动，脚本会检查原始文件的摘要。

- `length_study.py` 对各模型单独放开生成到 512 个 token。在同一条输出上分别截到 128、256、512，仍在首个 `<|im_end|>` 处结束评分。`max_model_len` 增至 33,280。冻结 C8 的 128 步写页使用槽号对 128 取余，延长后会覆盖之前的位置。本实验的两种 W8A8 在私有副本里使用同一条改写，从捕获的 RoPE 读取绝对位置并保持量化公式不变。每次核对每个 rank 的 48 层、每层 8 组通道、各 511 个位置、原生页内偏移以及 FIA 收到的 511 个有效长度。末尾保留一个未写入位置。BF16 使用原有分页机制。三者均实际重放 511 次图。这里的前 128 个 token 属于另一次独立推理，不与主实验拼接。
- `choice_study.py` 在 32K 输入之后，先按统一格式回填 `The correct answer is (` 这 5 个 token。第六个位置读取正常采样前的输出，按选项 A、B、C、D 的 logit 选择最大者。并列取固定顺序的第一个，报告并列次数。输出概率只在这四个 token 上归一化，另报它们在完整词表中占的质量。正确选项在推理结束后才用于评分。每个请求重放 5 次 Decode 图。这个实验检验给定回答开头后的选项偏好，无法替代自然生成或模型的完整指令遵循能力。

先按上文得到 `evidence`，再运行下列命令。时间较长，两组均不得纳入验收计时。

```bash
for probe in length choice; do
    wlist=()
    flist=()
    for block in "$out"/lb32/block*.json; do
        tag="${probe}_$(basename "$block" .json)"
        run_case "$tag" "${probe}_study.py" "$tail_work" --mid "$mid_work" \
          --board "$board" --no-expand --rounds 0 --natural --longbench "$block"
        wlist+=("$(field PAIRED "$tag")/c8-result.json")
        run_case "bf_$tag" "${probe}_study.py" --float "$manifest" --board "$board" --only "$(basename "$block")"
        flist+=("$(field PAIRED "bf_$tag")/bf16.json")
    done
    python3 -B response_audit.py "$probe" --evidence "$out/evidence" --out "$out/$probe" \
      --manifest "$manifest" --timing "$timing/c8-result.json" --native "$bf16/bf16.json" \
      --w8 "${wlist[@]}" --bf16 "${flist[@]}"
done
```

离线查看附带结果时运行 `python3 -B response_audit.py length` 和 `python3 -B response_audit.py choice`。导出时核对每道题的输入指纹和派发，表格不保留题面、文本、选项答案或原始 logits。
