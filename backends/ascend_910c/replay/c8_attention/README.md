# 昇腾 910C 生产 C8 Prefill Attention 开发手册

接手目标是 Qwen3-30B-A3B-Instruct-2507 W8A8 在 24K、32K 总 KV 上使用的 `shared-s8.o`。**第一次上机先复现 32K 尾块的 9.5 ms，再改源码。** 一个尾块有 8,192 个新 query。输入就绪和计入本块写页的历史中位数分别约 9.51 ms、9.75 ms，厂商同卡 FP16 约 12.3 ms。它们是定位入口的参考值，正式对照取当轮同卡实测。[真机验证与候选示例](../../../../docs/validation/910c-c8-attention-20261215.md)

## 1. 建立个人分支

通过堡垒机直连已部署的 910C 宿主机，用已有的 Docker 镜像做 Git 操作。下面的例子从服务器上同步好的交接仓库克隆，先改自己的 `dev`。已有包含本手册的个人分支时直接到第 2 步。

```bash
project=/data/flagos-qwen3-int8-2507
dev=your-id
home_dir="$project/developers/$dev/c8-attention"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
mkdir -p "$home_dir"
docker run --rm --pull=never --network none --runtime=runc \
  -v "$project/source/triton-tle-lowbit-ops:/seed:ro" \
  -v "$home_dir:/personal" --entrypoint git "$image" \
  clone --no-hardlinks --single-branch --branch handoff/910c-kernels /seed /personal/repo
cd "$home_dir/repo"
docker run --rm --pull=never --network none --runtime=runc \
  -v "$PWD:/workspace" -w /workspace --entrypoint git "$image" \
  switch -c "backend/910c-$dev-attention"
```

已有早期开发目录的成员请保留个人改动，另选新目录克隆，按需将个人提交移植到新分支。

在 GitHub 侧也可从 `handoff/910c-kernels` 开个人分支。旧的 20261202 标签用于查历史基线。宿主机运行下面三条命令，脚本自动启动临时容器。模型、CANN 镜像、实机输入、缓存及历史回放环境沿用本机部署。算子与整模的候选目标文件都来自本轮 `work`。

## 2. 从源码到整模

在仓库根目录运行。先用 `npu-smi info` 和 `npu-smi info -m` 查看空闲卡和映射。例子选择物理卡 3。单算子在 die 6 依次回放两份 rank 输入，整模用同板 die 6、7 做 TP=2。换卡只需修改 `board`。每个阶段内的封存和候选必须同卡。

```bash
board=3
work="$home_dir/runs/$(date +%Y%m%d-%H%M%S)"
bench=benchmarks/ascend_910c/attention.py
python3 "$bench" build --work "$work"
python3 "$bench" operator --work "$work" --board "$board" --vector-counters
python3 "$bench" e2e --work "$work" --board "$board"
```

1. **构建**。首次使用原样源码，预期出现 `identical to frozen`，SHA-256 以 `828a642e8f52` 开头。检查 `$work/build.json`、`source/`、`build.log` 和 `objects/shared-s8.o`。改动后换一个新 `work`，从构建重跑。源码变了但目标文件完全相同，先检查改动的函数是否被调用、是否被编译器消除。
2. **单算子**。脚本将真实第 2 层 rank 0、1 的输入分别跑 32K 和 24K 对照。两种边界均做 24 轮图回放。正常输入和强制回退都对拍全量 PyTorch 同合同参考，要求输出有限、相对 L2 严格小于 1%、回退标记与封存一致。记录逐位一致性。通过后 `$work/operator.json` 指向实测报告。测试失败时，先看终端输出的 `Run directory` 下的 `c8-tail-score-replay-v1/worker.log`。
3. **整模**。启动前校验本轮主核和单算子报告。按封存、候选顺序各启动一次 vLLM，固定输入轨迹、32,768 输入、128 输出、`arg_cache` 和 `FULL_DECODE_ONLY`。vLLM 的 Prefill 预算是 32K，Attention 内部分为四个 8K 子块。每次启动沿用封存的两轮预热和十二轮正式采样，比较两次的 `pipe8` 列。每个 rank 在 24K、32K 各需加载指定二进制并执行 48 层，每次 Decode 重放 127 次。核对实机抽样参考和 `$work/e2e.json`，分别看 Prefill、Decode、整请求。小幅差异需做反序复测。

## 3. 具体改哪里

[整模派发](../c8-decode-host-compat-v2/w8a8-input/c8_live_joint.py)按总 KV 长度选择实现。8K 走原生，16K 走 `shared-f16.o`，24K 和 32K 走 `shared-s8.o`。本入口只替换最后两段的 S8 主核。独立实验的 `low_bit_paged_attention → token_prefill` 约 27 ms，`probability_rows` 属于该实验入口。[SwiGLU 流水复跑](../c8-prefill-swiglu-pipeline-v1/README.md) 使用封存的 Attention，无法加载这里的候选。

[shared-s8.mlir](kernels/shared-s8.mlir) 是已完成特化的可编辑 MLIR。构建从这份 IR 和 CCE 源码开始。编译命令、目标架构、宏和链接次序见 [build.sh](build.sh)。用下表的函数名搜索源码，修改调度时同时核对循环开头、稳态和收尾。每个 rank 的 Q 和输出均为 BF16 [8192, 16, 128]，单块 K、V 各为 BF16 [8192, 2, 128]。K、V 按通道量化，分别写入 INT8 缓存 [物理页, 2, 4, 512, 32]。整模在 16K 一次性展开 V，后两块复用。单算子 complete 用增量展开来计入当前块的准备开销，不能把这个时间乘 48 当作整模贡献。

| 数据流 | 修改位置 | 合同与定位 |
|---|---|---|
| Q、K 读入及 QK | `token_prefill_carried_mix_aic`、[load_query.cce](kernels/load_query.cce)、[load_shared_c8_key.cce](kernels/load_shared_c8_key.cce) | 逐通道 K 尺度已折入 Q，Q 和 K 为 INT8，Cube 用 INT32 累加。C8 物理页 512，循环成对处理两个 K128。 |
| Cube → Vector | [shared_fixpipe_scalar.cce](kernels/shared_fixpipe_scalar.cce)、[score_vector.cce](kernels/score_vector.cce) | `flagos_qk_shared_scalar_s8` 以 1/1024 写有符号 INT8 分数。Vector 读回，恢复对应 Q 缩放。 |
| 指数、因果掩码和分母 | `token_prefill_carried_mix_aiv` 的 `pagefast_dense`、`pagefast_masked`，以及 [causal_mask.cce](kernels/causal_mask.cce) | 快路径按 FP16 缩放后的分数算 FP32 指数、求和。已省掉逐页最大值归约。两条循环各有左右半页。 |
| Vector → Cube、PV | [probability_nz_v3.cce](kernels/probability_nz_v3.cce)、[load_value.cce](kernels/load_value.cce)、[write_pv.cce](kernels/write_pv.cce) | P 转 BF16 并按 NZ 写出，PV 用 BF16，FP32 累加。检查 P 写入、跨核通知、Cube 读取顺序。 |
| 归一化与回退 | [prefill_epilogue.cce](kernels/prefill_epilogue.cce)、[PyTorch 参考](../c8-decode-host-compat-v2/w8a8-input/c8_joint_torch_reference.py) | 分母超出安全范围等异常触发分组回退，回退分支有动态最大值。最终输出 BF16。 |

保留 `deq_k_scale.cce`、`odd_scale_slot.cce`、`score_cube.cce` 是为了复现链接产物。当前 S8 的实际写出函数在 `shared_fixpipe_scalar.cce`。

## 4. 读结果与首个实验

- 单算子看 `ranks → 0/1 → 32768 → timings_ms`。同一行比 `ready_s8`、`ready_candidate`、`ready_cann`，从 Q 和 V 暂存就绪计到输出，含回退。再比 `complete_*`，其中 C8 计入本块 KV 写页、V 展开、Q 准备。加速比为同边界 CANN FP16 时延除以候选时延。用 `paired_savings` 检查相对封存的配对节省和胜场。
- 看 `checks.normal`、`checks.forced_fallback` 和 `graph_checks`。真实输入与强制放大一个查询头的压力输入分别记录。整模 `shared_reference` 是抽样对拍，单算子覆盖全部 8,192 个查询。
- rank 0 的 `profiles` 记录两版图回放的 PipeUtilization 与 MemoryAccess。该环境图采样可能缺少 AIV 计数。`--vector-counters` 追加同一主核的直接调用采样，单列在 `direct_vector`。性能表仍取图回放。多个 pipe 同时工作，占用率不可相加推算等待时间。
- 整模原始文件见 `e2e.json` 的两个 `report` 路径。检查 `samples[i].pipe8.attention_dispatch` 中的 rank、context_calls 和 context_binaries。固定轨迹仅用于对齐工作量。

在算子测试成功后，按下面的方法打印每组的完整边界时延和 L2。数字顺序为 CANN、封存、候选，时延单位为 ms。

```bash
python3 - "$work" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
path = json.loads((work / 'operator.json').read_text())['report']
for rank, contexts in json.loads(Path(path).read_text())['ranks'].items():
    for length, row in contexts.items():
        times = row['timings_ms']
        ms = [round(times['complete_' + key], 3) for key in ('cann', 's8', 'candidate')]
        err = row['graph_checks']['complete_candidate']['complete']
        print(rank, length, ms, f'L2 {err:.5%}')
PY
```

首个优化实验建议选 32K 尾块的一处数据交接，例如在保持每个 K128 的 P 布局及同步语义时调整写出顺序。先比较两份 rank 的 `complete`、回退数和 P 写出相关计数，再判断 24K 和整模是否受益。交付包含个人 Git 提交号、`build.json`、单算子报告、整模报告及对关键路径的判断。离线克隆的 `origin` 指向容器中的只读路径 `/seed`，在个人 Git 分支提交后可用下面的命令导出增量。先检查 `git status`，避免把权重、输入和 profiler 原始目录加入提交。

```bash
docker run --rm --pull=never --network none --runtime=runc \
  -v "$home_dir:/personal" -w /personal/repo --entrypoint git "$image" \
  bundle create "/personal/$dev-attention.bundle" "refs/heads/backend/910c-$dev-attention" \
  ^refs/remotes/origin/handoff/910c-kernels
```

## 5. 常见问题

| 现象 | 下一步 |
|---|---|
| 首次原样重建没有得到 `828a642e8f52…` | 查看 `build.log`、镜像 ID、Git 差异和文件换行。核对 [构建脚本](build.sh) 和 MLIR，先解释产物差异再做性能比较。 |
| 仍在测 `low_bit_paged_attention`、`probability_rows` 或 `token_prefill` | 回到本页第 2 步。独立实验可以继续单列，不能用其耗时或瓶颈替代 C8。担心选错时先检查 32K 两个 rank 的产物哈希和 `ready_s8`。 |
| 想把固定最大值 17 移植到 C8 | 先核对 `pagefast_dense` 和 `pagefast_masked`。正常 S8 路径已经没有逐页求最大值，只有异常回退才走动态最大值。检查触发次数和占用时间，保留回退保护。 |
| 找不到模型、镜像、历史目录或提示模版不匹配 | 在部署好的 910C 宿主机执行，检查 `/data/flagos-qwen3-int8-2507/reports/quant-attention-resume-migration-bpGYpi`。离线包只含 Git 历史和源码，不能单独恢复整台服务器。 |
| 整模失败 | 在最后一个 `Run directory` 下读 `c8-decode-host-compat-v2/w8a8/paired/worker.log`，找到首个 worker 异常。若出错于第一个目录，候选尚未运行。`flagos_gate_half_verify` 检查的是 MoE 投影与激活。保留失败样本，不降低门槛。 |
| 只看到旧报告 | 以本次命令成功退出和本次日志的路径为准。每项独立实验新建一个 `work`，不要混用失败前的 JSON。 |

[真机验证记录与可复现的候选示例](../../../../docs/validation/910c-c8-attention-20261215.md) · [单算子工作进程](../../../../benchmarks/ascend_910c/attention_worker.py) · [宿主机入口](../../../../benchmarks/ascend_910c/attention.py)
