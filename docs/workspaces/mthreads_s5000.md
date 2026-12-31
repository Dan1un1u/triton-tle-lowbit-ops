# S5000 · R44 Attention 与可选的 FP8 精度保护

在主仓个人分支的 `src/lowbit_ops/backends/mthreads_s5000/r44/` 修改源码。提交后从仓库根目录导出两个全新目录。服务器运行导出目录里的 `run.py`。只按 `ARCHIVE.md` 准备镜像、模型、评测输入和原生源码包，不用其中的旧检出步骤覆盖导出目录。

```bash
git fetch origin refs/heads/research/pv-quant-s5000
python3 -B benchmarks/pipeline.py stage mthreads_s5000 attention ../A --baseline
python3 -B benchmarks/pipeline.py stage mthreads_s5000 attention ../B --develop --variant crestfront
```

A 固定在 `ed05bdd3`。B 省略 `--variant` 时仍为 R44 的派发策略。切换方案须重新导出、构建和验收。短名在芯片配方的 `workspace.variants` 中展开，完整名称记入 `receipt.json`。自定义调度仍可用完整的 `e4-…-vendor-…-epi-g1x0` 名称。join 调度要求 K/V 级数一致。导出时只替换主臂和对应的显式同步对照，保留原双缓冲、FP16 和旧对照。

| 方案 | P 重定标 | 16K 额外保护 | 四段各自使用 FP8 的层数 |
| --- | --- | --- | --- |
| R44 | 二次幂 | 无 | 0 / 45 / 45 / 45 |
| `front` | 二次幂 | 层 0–12 | 0 / 33 / 45 / 45 |
| `crest` | 峰值对齐到 32 | 无 | 0 / 45 / 45 / 45 |
| `crestfront` | 峰值对齐到 32 | 层 0–12 | 0 / 33 / 45 / 45 |

## 数值约定

Qwen3-30B-A3B-Instruct-2507，单卡 TP=1，并发 1，32K 输入、128 输出、8K chunk、页长 64。四段均有 8,192 个新查询，16K 表示第 2 段结束时的总 KV 长度。页表、逐 token 逐头 INT8 物理 KV、INT8 QK、FP32 在线 Softmax 和 Decode 均沿用 R44。

- `crest` 保持原来的溢出保护判据。每行每页按 8 项一组求和，最大组和超过 448 时，取本页该行的最大**单项**指数权重 `m`。在 E4M3 最近舍入之前将权重乘 `32/m`。同一倍率缩放已有分子和更新后的浮点分母，基 2 指数锚点加上 `log2(m)-5`。分母不使用量化权重。未触发的行保持原尺度。
- `front` 按从零起算的层号派发。常驻保护层为 4、14、45，第 2 段再保护 0–12，其中第 4 层不重复计数。新增的 12 层在第 2 段只做一次 FP16 PV，同时从首个 8K 前缀保留 V 标定参数，供第 3、4 段使用。第 0 层仍用零中心。其他层沿用 R44 的逐通道中心与尺度，第 22–25 层保留扩大 16 倍的尺度。
- 混合层的历史内部页使用 E4M3 P 与 E4M3 V，FP32 累加。首页和因果边缘保留 FP16 PV，归并恢复后写 BF16。判据只依赖已到达的输入和层号。两条轴分别看 `pv_accuracy.py`、`serving.py`，同合同参考见 `reference.py`，完整 192 层块的选择见 `contract_suite.py`。

## 在同一块空闲卡依次运行 A、B

按 `ARCHIVE.md` 设置绝对路径 `FLAGOS_S5000_ROOT` 和 `PV_INPUTS`，通过 `mthreads-gmi -cf` 选择空闲的 `GPU`。设置 `J` 为 A 的绝对路径，换 B 时重新执行以下命令并使用新的 `PV_RUN` 与 `PV_SCRATCH`。新一轮 A/B 可以另选物理卡。导出目录可以不传 `src/.git`，其余文件必须按原字节保留。

```bash
set -euo pipefail
: "${J:?}" "${FLAGOS_S5000_ROOT:?}" "${PV_INPUTS:?}" "${GPU:?}"
export FLAGOS_S5000_ROOT GPU PV_INPUTS
PV_SCRATCH=$(mktemp -d "$FLAGOS_S5000_ROOT/developers/pv.XXXXXXXX")
PV_RUN="pv$(date +%s)-$$"
export PV_SCRATCH PV_RUN
printf '%s %s\n' "$PV_RUN" "$PV_SCRATCH"
run() { python3 -B "$J/run.py" "$@"; }
run --check
python3 -B "$J/src/research/s5000_pv/check_inputs44.py" "$PV_INPUTS" --out "$PV_SCRATCH/input-check.json"
run build
run --check-build
for step in ir test-old test-old-fp seal-old; do run "$step"; done
if [ -z "${PV_FIXTURES:-}" ]; then
  for step in capture capture-guard capture-qa; do run "$step"; done
else
  : "${PV_GUARD_FIXTURES:?}" "${PV_QA_FIXTURES:?}"
  export PV_FIXTURES PV_GUARD_FIXTURES PV_QA_FIXTURES
fi
for step in writer-main writer-guard writer-qa writer-seal test-pv test-fp test-double seal op reference routes smoke; do
  run "$step"
done
run dev64
```

- A 完成采集后，可将同一组 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-capture/projected`、`…-capture-guard/projected`、`…-capture-qa/projected` 依次作为 B 的三个 `PV_*FIXTURES`。复用的是输入。每个构建都需重新生成证明。
- `--check` 只验目录，`--check-build` 再生成主核源码并核对编译库。`op.json` 的第一个测量取层 47、8K 新查询、32K 总 KV。`from_projection` 单独测生产写页器和计算核，在 `op-output.json` 核对全量输出与写页器。这里的 `matched` 是本项目的浮点 PV 对照。
- 厂商 FP16 对照取 `routes-summary.json` 中的 `reuse.fp16_gather`，另列 `fp16_paged` 和 `fp16_paged_no_meta`。从 RoPE 后的 QKV 开始，计入写页、所需的收集或定标、暂存、归并和输出。候选取 `pv_reuse`，沿用 16K 段生成的 V 标定。此处用 `post_writer68.py` 验证写页，生产整模用 `writer.so`。两条计时各自比较，不混作同一轮。
- `smoke` 只做固定输入的三路接线检查，`previous` 是早期对照。比较本次 A、B 应分别读取两个目录下的 `verified-smoke.json` 和 `verified-dev64.json`。核对 FP8、FP16、写页器、图重放和实际层号。`front` 和 R44 可以使用同一份机器码，`crest` 和 `crestfront` 也可以，必须再查逐块派发。
- `dev64` 以独立引擎跑原开发集前 64 题，32 道 HotpotQA、16 道 SQuAD、16 道检索。只检查趋势。原始记录留在 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-dev64/requests.jsonl`。每题自然生成，关闭前缀复用与 profiler，首 token 归入 Prefill，Decode 重放 127 次图。性能和质量晋级须另锁候选与独立验证题，避免用开发题反复选参后直接报正式成绩。

## 全层对拍与回退

首次更改量化或分层策略后，在 A 运行 `run capture-all` 取得 192 份输入。两个目录分别导出同一个 `PV_ALL_FIXTURES`，指向 A 的 `$FLAGOS_S5000_ROOT/reports/$PV_RUN-capture-all/projected`。然后在各自的环境执行以下步骤。

```bash
: "${PV_ALL_FIXTURES:?}"
export PV_ALL_FIXTURES
run suite-all
run suite-all-cpu
```

本次实机对拍将 `run suite-all-cpu` 拆成四组。等价做法是在 `run suite-all` 完成后，分别运行 `run suite-stripe 0` 至 `run suite-stripe 3`。四组均成功后在同一个工作目录执行 `run suite-merge`，无需再跑 `suite-all-cpu`。

检查 `$PV_SCRATCH/suite-all/reference-suite.json` 的每个层块。相对同合同 PyTorch 的 L2 必须低于 1%，与匹配 FP16 PV 的算法偏差另报。旧版额外实验如 R51 不与前段保护组合使用。需要回退时，重用已验证的 A 目录和它自己的环境。纯浮点 PV 的独立引擎入口为 `run fp16-pv`，会跑完整 384 道旧题，日常无需执行。发现非有限值或驱动告警，先停个人实验并保留日志，不复位共享设备。

### 检查前段保护的扫描统计

如需检查 `front` 或 `crestfront` 的扫描统计，使用已完成 `op` 的该候选环境运行一次 `run capture-all`。如已执行该步，直接复用本次输出。此步额外保存 192 份投影输入，日常开发不必重复采集。

```bash
python3 -B - "$J/src/research/s5000_pv" "$FLAGOS_S5000_ROOT/reports/$PV_RUN-capture-all/requests.jsonl" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from audit import read
from adaptive_analysis import points
header, rows = read(Path(sys.argv[2]))
assert len(rows) == 1 and rows[0]['mode'] == 'compare'
stats = points([(rows[0]['index'], rows[0]['worker']['pv'])], header['protected'])
print({k: stats[k]['n'] for k in ('full', 'floating', 'active')})
PY
```

开启前段保护应得到 192 / 69 / 123，原版和 `crest` 为 192 / 57 / 135。以上按整层整块的调用路径计数。扫描保留了原始隐藏状态，和 `suite-all-cpu` 的同合同 PyTorch 对拍分别验证。

## 复核本次迁移

主仓库的 `docs/validation/s5000-pv-accuracy.json` 给出原版、研究版和迁移版的代码来源、导出回执摘要和实机结果。此处的两个工作目录是原版与待评审版，对应记录中的 A 和 C。研究版 B 只用于迁移对照，复跑不依赖该工作树。

- 在 `full_layer_replay` 的 A 和 C 下分别查看 `by_kv_tokens`。每个长度列出 48 个同合同相对 L2，数组下标即从 0 起算的层号。示例中 `C → by_kv_tokens → 16384` 有 15 个 `fp16_layers`。这里和 `merged_algorithm_l2` 都使用比值，1% 对应 0.01。
- 在 `dev64` 核对三组的 `board_pci_sha256` 和 `ordered_input_hashes_sha256`。前者用于确认同组测试用同一张板，复跑时可换空闲板。后者按 64 题的输入摘要列表计算，JSON 编码同下方清单。B 的 `ResearchWorker` 与迁移后的 `NaturalWorker` 使用同一套候选库和派发规则。

在仓库根目录用本次 PR 的 `--baseline` 和 `--develop --variant crestfront` 导出结果验证两份清单。每次导出都会产生带时间戳的临时 Git 提交，比较归档内容和运行版本。下面的检查也适用于此后仅修改文档的提交。

```bash
python3 -B - ../A ../B <<'PY'
from pathlib import Path
import hashlib, json, sys
proof = json.loads(Path('docs/validation/s5000-pv-accuracy.json').read_bytes())
for key, folder in zip(('A', 'C'), sys.argv[1:]):
    receipt = json.loads((Path(folder) / 'receipt.json').read_bytes())
    ref = proof['receipts'][key]
    for field in ('mode', 'runtime', 'snapshot', 'variant'):
        assert receipt.get(field) == ref.get(field), field
    for name in ('archive', 'files'):
        raw = json.dumps(receipt[name], sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(raw).hexdigest() == ref[name + '_map_sha256'], name
    print(key, 'ok')
PY
```
