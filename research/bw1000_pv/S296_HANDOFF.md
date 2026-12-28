# 海光 BW1000 正式交接 · S296

正式版本为 `bw1000-s296-qualified-20261228`，回退点为 `bw1000-s241-qualified-20261228`。发布标签包含验收工具、结果与手册。**实机推理源码**分别固定在 `bb1be271` 和 `652887c4`，两者都在仓库历史中。请完整克隆，避免浅克隆。旧分支 `handoff/bw1000-kernels` 保留 1119。

## 先看对照

Qwen3-30B-A3B-Instruct-2507，BW1000 单卡 TP=1、并发 1、32,768 输入、8,192 分块、128 输出，关闭前缀缓存，FULL_DECODE_ONLY。第二套预留题共 384 条。每条自然贪心生成，预热不计时，127 次 Decode 图重放，无强制 token。下列时延为同一块卡上的算术均值。

| 实现 | Prefill | Decode | 整请求 | 对 BF16 | 答对 |
|---|---:|---:|---:|---:|---:|
| AITER BF16 | 4.2799 s | 1.8392 s | 6.1230 s | 1.0000× | 199 |
| 原生 W8A8 | 4.1328 s | 1.5796 s | 5.7161 s | 1.0712× | 195 |
| S241 | 2.1293 s | 0.9798 s | 3.1129 s | 1.9670× | 202 |
| **S296** | **2.1191 s** | **0.9283 s** | **3.0512 s** | **2.0068×** | **201** |

对 S241 净省 61.70 ms，配对 95% 区间 60.87 至 62.52 ms。Decode 省 51.50 ms，Prefill 省 10.14 ms，整请求独立计时。两版的第 47 层 32K 尾块完整时延为 10.9634 和 10.9782 ms，差异很小。请勿把整模增益归到 PV 主核上。

- S296 和 S241 的 384 对输出中有 329 对 token 序列相同，383 对精确评分一致。S296 少答对一道检索题，较原生 W8A8 多答对 6 题。对原生差值 +1.56 个百分点，配对 95% 区间为 −0.26 至 +3.65。满足[事先登记的工程条件](S296_PROMOTION.md)，未证明统计等效。
- 这批题已用于验收，不再作为下一次选型的独立题组。历史原题上的 2.0250× 仅作开发记录。[本次六组数据](S296_RESULTS.md)含逐任务得分、分片检查和排除 12 题的敏感性分析。[逐题脱敏记录](promotion_evidence/panel)与[判定结果](promotion_evidence/result.json)可离线复算。
- 2× 的余量约 10.3 ms。配对区间只反映题目差异。不同板卡、温度、模型加载顺序和其他任务可能改变结果，移机后需同场重新测量。

## 1　离线核验

在开发机运行，需要 Git、Python 3.10 以上和 NumPy。不要上传凭据、原始激活、模型或题面。

~~~bash
git clone --branch handoff/bw1000-pv-next https://github.com/Dan1un1u/triton-tle-lowbit-ops.git bw1000-s296
cd bw1000-s296
git switch --detach bw1000-s296-qualified-20261228
p=research/bw1000_pv
python3 -B "$p/test_promotion.py"
python3 -B "$p/promotion.py" check "$p/promotion_evidence"
python3 -B "$p/promotion.py" tables "$p/promotion_evidence"
~~~

期望输出 S296，六项检查全部为 True。离线工具检查归档构建、图、全轨迹、六组逐题请求和配对统计。离线复算不能替代新板实测。

## 2　同卡复跑

按[环境说明](../../docs/bw1000-fp16-pv-reference.md)准备已有镜像、权重和编译器，按[输入说明](HANDOFF.md#2准备同一组输入)准备带 heldout.json 的原始评测包。SSH 直连堡垒机，凭据仅留本地。查看显存、进程和负载，自选空闲 render 节点，使用私有输出和独立容器。单次 A/B 固定一张卡。

**正式复现**用[六组脚本](S296_PROMOTION.md#从干净检出复核)，设定 `RUN_ROOT`、`GPU`、`CASES`、`FIRST`、`PANEL`。原题与两套预留题均不进 Git。用 [unseen.py](unseen.py) 的 `verify 目录` 验证预留包，第二套为 `9d610d04…`。第一次在本机对照的准备阶段约 2 小时，六组自然推理约 3 小时 14 分钟。按实际 I/O 留余量，两个工作区和大量激活至少预留约 100 GiB 临时空间。

**日常只复跑 S296** 时使用原开发题。下列命令先跑实际构建、单算子、固定轨迹和逐层校验。正式题组与开发题成绩分开记录。

~~~bash
set -euo pipefail
umask 077
: "${RUN_ROOT:?private scratch}" "${CASES:?development inputs}" "${GPU:?idle render node}"
base=$(mktemp -d "$(realpath "$RUN_ROOT")/s296-XXXXXXXX")
cases=$(realpath "$CASES")
p=research/bw1000_pv
rev=bb1be271d6321ded5dea8f1c070b77fc6a4bc05d
git worktree add --detach "$base/src" "$rev"
python3 -B "$p/checkout_receipt.py" "$base/src" "$rev" > "$base/checkout.json"
src=$base/src
job=$base/run
common=(--gpu "$GPU" --root "$job" --cases "$cases" --arm panel --page flip8
        --policy guard43 --gate pack4_kn --matched-controls --rank-gate 87
        --qkv-layout dpp16 --o-rows)
run296() { python3 -B "$src/$p/next_run.py" "${common[@]}" "$@"; }
run296 --steps prepare tail-probe fixed
run296 --epilogues hidden router tail --steps bridge-shadow bridge-fixed bridge-live
python3 -B "$p/panel_report.py" "$job" "$base/audit" --tag s296 --include activity bridge live
python3 -B "$p/next_tables.py" "$base/audit/s296" --operator
python3 -B "$p/next_tables.py" "$base/audit/s296live" --live
~~~

要追加原题自然生成，在同一 Bash 会话运行以下命令。单个目录仅运行一次。对照用本次同卡成绩。

~~~bash
run296 --epilogues hidden router tail --steps bridge-natural
run296 --steps v1119 native bf16
python3 -B "$p/next_stage.py" "$base/dev-summary" \
  bf16="$job/bf16/requests.json" native="$job/native/requests.json" \
  v1119="$job/v1119/requests.json" s296="$job/bridge-natural/requests.json"
~~~

## 3　如何确认跑对了

- [构建回执](promotion_evidence/preflight.json)中 S296 的 Attention 摘要以 `741bee7b8aff` 开头。检查本轮 `build.json`、`op/op.json`、`bridge-fixed/requests.json`、`bridge-natural/requests.json` 的实际加载摘要相同。不同软件栈须重新审查生成代码。单独的 `fixed` 是未融合对照，不能拿来报 S296。
- Prefill 使用 dpp16、guard43，四个分块各 48 层。1153、1184、1213、1215、1246 分别命中 32、6、8、6、140 次。物理 K/V 仍为动态逐 token、逐 KV 头 INT8。INT8 QK、浮点分母、未归一化 P127 与保护配置、INT8 PV、中心补偿及浮点回退保持原合同。Decode 的 PV 仍为浮点。
- Decode 使用 flip8、Gate 87，开启 hidden、router、tail 三项融合，保留常规 O 编码与 GEMV。不要添加 `--bridge-o` 或 `--bridge-mix`。固定轨迹图由 579 降至 436 个节点，影子验证覆盖 6,096 步层。核实 `bridge-shadow` 的 mv-audit、page-audit 及 `tail-probe` 的 wave-tail，避免只核对开关。
- 单算子按同卡厂商 FP16 完整边界验收。32K 尾块 26.9971 → 10.9782 ms，2.4592×。单条真实轨迹同合同最大层块 L2 0.08745%，最坏头 0.14943%，仅 PV 最坏头 0.82521%。完整轨迹含 1 个补算 wave。384 条自然生成共 25 个，均计入计时。

## 4　开发和回退

从发布标签开个人分支，保留上面干净的 `src` 作为对照。新提交在个人分支根目录设置 `src=$(git rev-parse --show-toplevel)`、新建空输出目录并重新构造 `common` 的 `--root`。重复同样的构建、影子、真实轨迹与自然生成步骤，核对候选 commit 和派发。[开发注意事项](NEXT_HANDOFF.md#4如何接续)列出保护约束。需要回退时从 `bw1000-s241-qualified-20261228` 另建工作树，按 [S241 复跑步骤](NEXT_HANDOFF.md#2在空目录重建)操作。保留现有工作树和标签。
