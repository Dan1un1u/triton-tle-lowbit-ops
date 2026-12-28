# BW1000 量化 Attention 联合优化复跑与开发

**当前正式交接见 [S296](S296_HANDOFF.md)**。本文保留 S241 冻结配方与早期开发对照。S241 归档标签为 `bw1000-s241-qualified-20261228`，1119 仍见 [历史交接](HANDOFF.md)。仅使用单卡 32K 输入、8K 分块、128 输出、并发 1 的 vLLM 图模式。主要结果和证据索引见 [STATUS.md](STATUS.md)。可用无卡电脑先检查已归档证据。

~~~bash
p=research/bw1000_pv
python3 -B "$p/test_protocol.py"
python3 -B "$p/next_check.py"
~~~

## 1　分清模型用到的实现

**Prefill** 从 QKV 投影恢复后的 BF16 输入开始。Q/K 先做归一化和 RoPE，V 保留投影值。Q 定标，K/V 以每 token、每 KV 头的 INT8 码与 FP32 步长写物理页。Q32 路径令 32 个 Q 头共享旋转信息，保留原归约顺序，倒数估计后修正舍入。KV 写页、Q 与尺度须逐字节一致。分页读取保留原缓存，在预填内部按可见前缀建立 V 中心与逐通道步长。

主核 1246 每 CTA 四个 wave，128 个查询行，128 键一组。INT8 QK 在 INT32 中累加，内部指数用有界近似，四路 FP32 分母跨组累加。P 在归一化前按行、按组编码成 P127，量化 V 做整数点积，部分和以组尺度恢复，最后除分母并补偿中心。首尾保护和异常重算保留浮点。先在寄存器里准备下一次使用的 P 字节，再重用同一块 16 KiB LDS。具体时序以 [S241](next_evidence/s241/linked.json) 为准。Attention 输出为 BF16。详见 [pv_wave.hip](pv_wave.hip)、[pv_stage.py](pv_stage.py) 与 [pv_ref.py](pv_ref.py)。

S241 的 192 个调用中有 140 个用 1246，其余为 1153 × 32、1184 × 6、1213 × 8 和 1215 × 6。相对 S233 的 `--policy guarded`，只在第 43 层 24K、32K 两个位置改用 1215。1215 以有符号 INT8 乘加和 V 列和补偿实现 P255，1184 使用更细的 V 尺度。当前开发代码可用 `--policy guard43`，以下复跑命令对固定提交传入完全等价的显式列表。启动命令基参数仍为 1153，必须检查 `refinement.counts` 和真实的 `effective`。全层强制 1246 会漏掉保护。

**专家路径** 采用 16×64 的 INT8 Gate/Up 权重面板。Prefill 由 `pack4_kn` 读面板，Gate/Up 与 SwiGLU 在一个 kernel 中计算，写回 BF16 [65536,768]。独立内核按完整 768 通道取行峰、求步长、重编码 INT8，再送入 INT8 Down，按路由权重归并。Decode 的 87 模式在选择路由的同时消耗同一面板。保留逐行动态尺度、舍入点和路由权重。面板排布是自研实现细节，不能用官方 MoE 跑候选。

**Decode** 共 127 次重放。物理 KV 的量化格式和 BF16 层输出不变，Decode 的 PV 仍为浮点。交错只是调整每对页内的加载顺序，不能改变逻辑槽位或因果顺序。检查 `mv-audit.json`、`page-audit.json`、`joint.json` 及 `fixed/requests.json`。逐请求计时使用无影子检查的图。不要从单算子中推断模型的层级派发。

## 2　在空目录重建

使用 [环境说明](../../docs/bw1000-fp16-pv-reference.md) 中已有的镜像和模型，SSH 直连堡垒机。只在本机读取登录凭据。查看板卡负载、显存和进程，选择空闲板。用独立工作树、私有输出目录和脚本启动的个人容器。脚本检查对应的 render 节点并加锁，同组保留同一个 `gpu`。准备好[原评测包](HANDOFF.md#2准备同一组输入)和独立题组目录，勿将任何私有输入放进仓库。

在检出研究分支的仓库顶层设置以下环境变量。输出目录位于仓库外。新采样、编译、逐层验证和自然生成需要留出足够的可用空间。

~~~bash
set -euo pipefail
umask 077
p=research/bw1000_pv
check=$(realpath "$p")
rev=652887c44721f42bae6c3a1a6519ffb09a879b01
: "${RUN_ROOT:?private output parent}" "${CASES:?original panel}" "${GPU:?idle render node}"
base=$(mktemp -d "$RUN_ROOT/bw-repro-XXXXXXXX")
base=$(realpath "$base")
cases=$(realpath "$CASES")
if [[ -n ${HOLDOUT:-} ]]; then
    HOLDOUT=$(realpath "$HOLDOUT")
fi
gpu="$GPU"
git worktree add --detach "$base/src" "$rev"
python3 -B "$check/checkout_receipt.py" "$base/src" "$rev" > "$base/checkout.json"
cd "$base/src"
run="$base/run"
bw_run() {
    python3 -B "$p/next_run.py" --root "$run" --cases "$cases" --gpu "$gpu" \
        --arm panel --gate pack4_kn --matched-controls \
        --sites 1215/all/0 1213/all/1,42 \
               1246/all/2,4,6-7,9-15,17-19,21,24-27,29-31,34-39,41,44-47 \
               1184/8192/22 1246/16384,24576,32768/22 \
               1184/8192,16384/23,33 1246/24576,32768/23,33 \
               1184/16384/43 1246/8192/43 1215/24576,32768/43 \
        --rank-gate 87 --qkv-layout q32_vec2_rcp --page flip8 --o-rows "$@"
}
bw_run --steps prepare fixed live --plan
bw_run --steps prepare fixed live
~~~

`prepare` 从同卡 1119 重新取样，构建与回放 Attention、专家、分页、投影和路由，并验证运行时影子结果。实际单算子会比较第 47 层四种长度的 FP16 与 BF16 接口。单算子正式列只取 FP16 入口的 `vendor_full` 和 `pv1246_full`，输入就绪的 `*_ready` 另列。完整模型以 BF16 为性能参照。固定轨迹用于开发与定位，不能算下游得分。

按以下命令核对 `run/op/op.json` 和实测加载计数。尾块的 1246 仅代表本次选用它的层。不能将它乘以 192 作为整模时延。

~~~bash
python3 -B - "$run" <<'PY'
from pathlib import Path
import sys, json
root=Path(sys.argv[1])
def read(f):
    return json.loads((root/f).read_bytes())
op=read('op/op.json')
live=read('fixed/requests.json')
assert op['verified'] and op['binary']==live['binary']==read('build.json')['binary']
assert live['graph_mode']=='FULL_DECODE_ONLY'
t=next(t for t in op['tests'] if t['layer']==47 and t['keys']==32768 and t['dtype']=='fp16')
s=t['time']['median_us']
assert t['time']['graph_replay_verified']
for bound in ('ready','full'):
    v,x,y=[s[k+'_'+bound]/1000 for k in ('vendor','pv1119','pv1246')]
    print(bound,v,x,y,v/y)
counts={'1153':32,'1184':6,'1213':8,'1215':6,'1246':140}
assert live['refinement']['counts']==counts
for sample in live['samples']:
    audit=sample['audit']
    assert audit['graph_replays']==127 and audit['pv']['effective']==counts
    assert audit['pv']['calls']==192
print('binary',op['binary'],'counts',counts)
PY
~~~

`live` 会采集真实 48 层 × 4 个分块并以 PyTorch 全量核对。大约 20 GiB 的原始张量只保留在私有目录。另行检查敏感头时使用原组第 0 分片的 12 条开发样本。单层约 5 GiB，八层约 40 GiB。首次复跑可先完成完整真实轨迹，再决定是否增加这一组。

~~~bash
# S241 仅补查第 43 层。复做跨层筛查可将其扩至 0 1 22 23 33 42 43 45
bw_run --cohort-layers 43 \
       --cohort-cases 2 5 9 17 23 29 34 40 45 50 56 62 --steps cohort
~~~

## 3　正式自然生成与审核

先按 [评测计划](QUALIFICATION.md) 固定候选。两次启动复用同一份构建，原组与独立组的结果分别写入根目录和 `holdout/`。各组 384 题，五个系统各生成一次，顺序相反。运行中保留固定提交和所有中间证据。中断后检查未完成的步骤，指向同一根目录，仅补跑未产生目录的后续步骤。保留失败目录，不能覆盖原始结果。更换实现后启用新的工作树和输出目录。

~~~bash
: "${HOLDOUT:?extra panel}"
sealed=$(realpath "$HOLDOUT")
python3 -B "$p/unseen.py" verify "$sealed"
bw_run --steps bf16 native frozen v1119 candidate score
bw_run --panel "$sealed" --holdout-subdir --steps candidate v1119 frozen native bf16 score
python3 -B "$check/panel_report.py" "$run" "$base/audit" --tag repeat \
        --include activity live natural holdout
python3 -B "$check/qualification.py" "$base/audit/repeatsuite" "$base/audit/repeatholdoutsuite"
~~~

已跑 `cohort` 时将 `cohort` 加入 `--include`。查看 `repeatsuite/summary.json` 与 `repeatholdoutsuite/summary.json` 中的 `arms`、`pairs.candidate_vs_bf16`、`pairs.candidate_vs_v1119` 和 `pairs.candidate_vs_native`。第一项内按域拆分实际得分和阶段时延。计分在容器内完成，置信区间在脱敏记录上独立复算。核对 BF16 的 AITER 捕获、候选 192 次真实调用、每题 127 次重放和无固定 token。

## 4　如何接续

1. 以研究分支最新提交为起点另建个人开发分支。正式复跑固定 `rev`，新开发使用包含验证工具的研究分支，组内冻结分支、当前研究快照和证据目录都保持只读。调整 HIP 实现时在 [risk.py](risk.py) 登记独立候选，绑定数值合同、可用长度、保护与 PyTorch 参考。诊断核只进单测，禁止挂到推理路径。
2. 同一份库放入旧版和候选，先用实际输入测完整区间和压力输入。检查 `build.json` 中内区的 MMAC 类型与数量、VGPR、私有段和延迟发射。实测时间优先于单个计数器。
3. 检查 [prefill_rules.py](prefill_rules.py) 和 [next_run.py](next_run.py) 的派发表、输入准备与构建族。主核、生产派发、图捕获和旧版对照都要在当前工作树内验明。改实验参数后重跑固定图 A/B，再做自然生成。
4. 区分可验收结果和诊断记录。维护 `STATUS.md`、`EXPERIMENTS.md`、`CHALLENGES.md`，提交代码与脱敏证据。保留未通过的关键原因，避免在独立评测数据上重新选参数。

## 从导出的数据重建汇报表

下面的脚本先校验对应目录，再按原口径输出 Markdown。将 `SUITE` 指向 `panel_report.py` 导出的完整题组目录，`OPS` 指向同批的算子目录，`LIVE` 指向完整 48 层 × 4 块回放目录。不要将下游多条请求的统计与单条实机回放的最差头合并为一个精度数字。

~~~bash
python3 -B "$p/next_tables.py" "$SUITE" --target candidate --name S241
python3 -B "$p/next_tables.py" "$OPS" --operator
python3 -B "$p/next_tables.py" "$LIVE" --live
~~~

两个题组的加速比均用本组官方 AITER BF16 的整请求均值除以候选均值。`next_tables.py` 默认对 1246 的第 47 层输出 Attention 入口就绪与完整边界。其余层块的实际派发由各自题组和回放核实。

### 核对时间稳定性与图内结构

`--order-check` 输出六个连续分片的净收益范围。若收益接近不同批次的 Decode 漂移，先查图内相同工作减少了多少，再看整请求。相同输出的子集仅用于诊断，不能用它替代整个题组。使用研究分支最新汇总工具，原实验仍由已登记的源码构建。

~~~bash
python3 -B "$p/next_tables.py" "$SUITE" --target candidate --order-check
python3 -B "$p/phase_budget.py" "$CONTROL" "$COMBINED" \
  --labels 对照 候选 --svg "$RUN_ROOT/phase-comparison.svg"
~~~

`CONTROL` 和 `COMBINED` 分别为同一次导出的固定轨迹对照、组合版对应的证据目录，例如仓库中的 `$p/next_evidence/s266fixed` 和 `$p/next_evidence/s266bridge`。SVG 输出必须是新文件。脚本验证同板、相同构建、同一派发、重放次数与设备区间的重叠。图内是额外一次带跟踪的请求。两条正规计时记录用同输入轨迹、各自 16 次关闭跟踪的中位数。大规模速度和精度始终以自然生成结果为准。

## 历史原题补测

S241 的第一轮验收沿用上文配方，见[验证计划](QUALIFICATION.md)。下方为 S296 的原题三项融合对照，保持原来的 O 编码与 GEMV。独立组另见[第二轮验收](S296_RESULTS.md)。需另开空输出目录，检出 `bb1be271d6321ded5dea8f1c070b77fc6a4bc05d` 复现，仍使用上文的 GPU、路径变量和 384 题目录。下列代码中的 `job` 是本次研究专用目录。

```bash
p=research/bw1000_pv
common=(--gpu "$gpu" --root "$job" --cases "$cases" --arm panel --page flip8
        --policy guard43 --gate pack4_kn --matched-controls --rank-gate 87
        --qkv-layout dpp16 --o-rows)
python3 -B "$p/next_run.py" "${common[@]}" --steps prepare tail-probe fixed
python3 -B "$p/next_run.py" "${common[@]}" --epilogues hidden router tail \
  --steps bridge-shadow bridge-fixed bridge-natural
python3 -B "$p/next_run.py" "${common[@]}" --steps v1119 bf16
```

先核对图内 436 个节点、每请求 127 次重放、三项影子证据与 192 个 Prefill 位置。O 直算是另一个实验开关，不能只在计时阶段添加。若需复核该对照，新建另一个任务目录，准备阶段保持一致，在第二条命令的 `--epilogues` 之前添加 `--bridge-o`，覆盖两个验证步骤与生成步骤。仅复跑最快版可顺序执行上面三条命令。若要复跑完整的 O 对照，原测共享只读前置证据，顺序为直算、常规 O、1119 和 BF16。第三条命令仅执行一次，使用直算目录作为 job。分析脚本须从最新研究分支运行，`o_pair.py` 的位置参数依次为直算目录、常规目录和空的输出路径。首个目录需能访问同次的 v1119 与 bf16 结果目录。原始日志、权重和实机输入不进 Git。
