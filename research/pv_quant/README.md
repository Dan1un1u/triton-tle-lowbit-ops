# 天数智芯 BI-V150 · full_block127 与可选 R4 Down

适用于 Qwen3-30B-A3B-Instruct-2507，TP=2，单请求 32K 输入、128 输出，Prefill 按 8K 分块。三个模式均用独立工作副本，保持主线默认 vLLM 路径和历史基线不变。[实测与限制](VALIDATION.md)

| 入口 | 对照 | 修改生效范围 |
| --- | --- | --- |
| `reproduce` | BF16、原生 W8A8、封存 full_block127 | 复跑交接基线 |
| `develop` | 封存 full_block127 与工作树 PV 候选 | 仅加载下列七个 Attention 文件 |
| `compare-r4` | 封存 full_block127 与相同 Attention + 指定 W4A4 Down | 仅替换路由专家 Prefill 的 SwiGLU 到 Down 路径 |

## 交接来源与环境

W8A8 来自 [天垓交接提交 5faa5c0](https://github.com/Dan1un1u/triton-tle-lowbit-ops/tree/5faa5c074ade4ec0cee248952ef0b1055c0e46f0/research/pv_quant)。其中 `stage_pairs.json` 是已有 384 题的输入摘要和对照结果，用于核验样本。新实验另行记录。历史版本与数据见[原交接手册](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5faa5c074ade4ec0cee248952ef0b1055c0e46f0/docs/tiangai150-owner-quickstart.md)。

在已部署的天垓宿主机执行。需要 Python 3.8+、Git、Docker、CoreX 和 ixsmi。沿用项目镜像、模型、运行时 overlay、fresh1 和 fixtures。选择空闲整板，默认自动选择，可用 `--board` 指定物理板号。设备运行涉及项目的特权容器，只使用可信交接包、模型与源码。

```bash
export FLAGOS_T150_ROOT=/data1/flagos-qwen3-tiangai150
export T150_HANDOFF_BUNDLE="$FLAGOS_T150_ROOT/baselines/t150-block127-v1/handoff.bundle"
P=research/pv_quant
bash "$P/stage_run.sh" reproduce --shard 2 --samples 3
```

每个对照从固定的 `790df978bdcc72d5b450148edadf7f5a07581398` 导出，不读取个人旧工作树。当前仓库缺少该对象时自动从上述 bundle 在临时目录恢复。也可从上游获取恢复标签。

```bash
git fetch https://github.com/Dan1un1u/triton-tle-lowbit-ops.git refs/tags/t150-full-block127-20261226:refs/tags/t150-full-block127-20261226
python3 -B "$P/test_handoff.py"
# 在有 PyTorch 的环境执行
python3 -B "$P/test_r4.py"
```

## 修改 Attention

首块保留浮点 PV，后续按层和窗口混合执行，逐通道标定 V，使用 P127 编码和浮点保护。修改当前目录下的 `online.py`、`block_v.py`、`pv_policy.py`、`pv_runtime.py`、`schedule.py`、`short.py`、`head.py` 之一后运行以下命令。

```bash
bash "$P/stage_run.sh" develop --shard 2 --samples 3
```

候选没有改动时会退出。用 `--only tail` 做四份尾块单测，默认同时测整模。检查双 rank 的实际分派、标定与回退次数以及编译段。历史 `57f900d` 恢复点、原生 W8A8 和 full_block127 是不同对照。

## 准备 R4 权重

在项目环境挂载原始 BF16 模型和独立可写输出目录。下例在仓库根目录执行，先将 `CUDA_VISIBLE_DEVICES` 设为一个已确认空闲的 die，`R4_DIR` 设为个人权重目录的绝对路径。每种方案约需 4.6 GiB。输出子目录必须是新的，防止混用旧权重。

```bash
mkdir -p "$R4_DIR"
docker run --rm --network none --pull=never --privileged \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?select an idle die}" \
  -v "$PWD/$P:/study:ro" -v "$FLAGOS_T150_ROOT/models/float:/model:ro" \
  -v "$R4_DIR:/out" --entrypoint python3 f7ca2198aa97 \
  -B /study/r4_weights.py --model /model --out /out --rotation h64
bash "$P/stage_run.sh" compare-r4 --rotation h64 --weights "$R4_DIR" \
  --shard 2 --samples 3 --candidate-first
```

`--rotation` 支持 `plain`（无旋转）、`h64`、`h128`、`s128`（先按 rank 加固定随机符号）。两条命令使用同一选项。每个子目录有 48 层 × 2 个分片。H64、H128 和 s128 在天垓上定标以复现原实验的舍入，plain 沿用 CPU 定标。不要把模型、原始激活、权重或请求内容提交至仓库。

- Gate/Up 保持 W8A8。每个分片的 SwiGLU 输出有 384 个通道。在线按块旋转激活，离线对 Down 权重施加相同的正交变换。激活每行共用一个 FP32 尺度，权重按专家和输出通道跨两个分片的 768 个输入通道取同一尺度。
- 尺度为最大绝对值除以 7，最近偶数舍入并截断到 [−8,7]。零行码值为零。偶数 K 在低半字节，奇数 K 在高半字节。每层每分片压缩权重占 48 MiB，另有尺度。保留 W8 权重供 Decode 使用，不能由此估算整模显存节省。
- 第三轮内核融合 SwiGLU、旋转、定标和 A4 打包，按输出通道重排权重。片上展开为 INT8，两路点积用 INT32 累加，恢复 FP16，专家合并后转回原类型。Decode 仍走原路径。
- `compare-r4` 将两组 PV 都锁定到同一参考。每条请求每个 rank 要核实 48 层 × 4 个块，检查 127 次 Decode 图回放、PV 编译段一致性和输入摘要。候选应有 192 次 W4 Down，控制组不加载 R4 权重。权重装载在计时前完成。
- `RUN_DIR` 中查看 `summary.json`、`rows.json`、`comparison.json`、各组的 `sources.json` 与 `kernels.json`。详细 worker 记录在同级同名请求目录下的 `requests.json`。保留完整结果用于本地复核。仅公开脱敏汇总。
- 默认三题覆盖 HotpotQA、SQuAD 和多字段检索。正式评测需另跑 6 个分组，每组 64 题。原有 `stage_audit.py` 的六组汇总只适用于三组基线。R4 结果按相同输入分别配对，不能沿用历史 W8A8 的精度结论。

## 单独检查 W4 算子

在已选定空闲 die 的同一环境下执行。参考代码从固定提交导出。若手边仅有交接 bundle，可先用 `git fetch "$T150_HANDOFF_BUNDLE" refs/heads/handoff/tiangai150-kernels` 取回提交对象。

```bash
REF=$(mktemp -d)
git archive 790df978bdcc72d5b450148edadf7f5a07581398 | tar -xf - -C "$REF"
docker run --rm --network none --pull=never --privileged \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?select an idle die}" -e FLAGTREE_BACKEND=iluvatar -e USE_FLAGTUNE=0 \
  -v "$PWD/$P:/study:ro" -v "$REF:/work:ro" \
  -v "$FLAGOS_T150_ROOT/baselines/qwen3-30b-tiangai150-20261204/overlay/site:/vllm-stack:ro" \
  --workdir /work --entrypoint /bin/bash f7ca2198aa97 -lc \
  'export PYTHONPATH=/vllm-stack:/study:/work/qwen3_int8:/work:$PYTHONPATH; exec python3 -B /study/check_r4_device.py'
```
