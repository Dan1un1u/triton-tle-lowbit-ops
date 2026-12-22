# 910C 的静态 KV 标定和分页 PV 融合研究

这个目录属于独立研究分支 `research/910c-pv-fusion`。基于路线 B 的 `66a7823d`，只从路线 A 的 `b78ae801` 引入独立开发集标定、原生 W8A8 对照和留出题。保留原冻结分支、两条研究线和各自的测试入口。

## 哪些东西发生了变化

* 原生 W8A8 使用同一检查点和框架的原生 Attention 与浮点缓存。记录逐题自由生成。
* `frozen` 表示 C8 浮点 PV 内核。默认与候选使用相同的 A 静态表，和归档 C8 所用的表可不同。
* `inner16` 在 B 的调度和 V 准备下用浮点 PV，`int8` 在全部层上启用 B 的受保护页。首尾页仍保留浮点。
* `guard` 额外保护层 0、1、42 至 47，其余 40 层按 B 的 Orbit 阈值处理内部页。传入变体后，第四个对照换成 `orbit8`，用于隔离相对原始 B 内核的收益。
* `tables.py` 将 A 的逐层、逐 KV 头、逐通道 BF16 静态尺度写到图使用的原地址。两个 rank 分开验证形状、数值和内容指纹，推理后再次核验。使用 `--kv original` 可还原 B 的尺度做消融。

单板双 die，TP=2，Qwen3-30B-A3B-Instruct-2507，32,768 输入和 128 输出。沿用 C8 的 vLLM `FULL_DECODE_ONLY`、`arg_cache` 和 `pipe8`。调度器可接收整个请求，Attention 以 8,192 个新查询分四段，首段 CANN，后续验证 16K、24K、32K 三段的实际二进制。只用无 profiler 的记录计时。固定生成轨迹用于性能对照，独立的自然生成用于评估质量。

## 复跑

在已部署 C8 的 910C 上执行，与 [路线 B](../protected910c/) 使用相同的镜像、驱动、冻结包和受限板卡启动器。需要将这两个相邻目录一起复制到私有工作目录。模型、原始留出题、KV 表与 26 GiB 级实机张量保留在服务器上。以下 `A` 是路线 A 的资产目录，需要包含 `native1`、`records1`、`lb_public`、`fresh1` 和标定文件。不要在有其他任务的板卡上运行。默认断言必须开启。

```bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
F="$PWD/research/pv_quant/fusion910c"
B="$F/../protected910c"
D=$(mktemp -d)
: "${A:?A must point to the route A assets}"
: "${BOARD:?Set BOARD to a free physical board}"
common=(--board "$BOARD" --assets "$A" --output "$D")
python3 "$F/campaign.py" anchors "${common[@]}" --prefix b --profile
core=(--board "$BOARD" --assets "$A" --tail "$(cat "$D/b32768.path")" --mid "$(cat "$D/b16384.path")")
python3 "$B/bf16_recall.py" --board "$BOARD" --private --timing | tee "$D/bf.log"
awk '$1=="RESULT"{print $2}' "$D/bf.log" > "$D/bf.path"
python3 "$F/study.py" "${core[@]}" | tee "$D/static.log"
awk '$1=="PAIRED"{print $2"/c8-result.json"}' "$D/static.log" > "$D/static.path"
python3 "$F/timing.py" --board "$BOARD" --output "$D" --baselines bf --runs static --save "$D/timing.json"
python3 "$F/study.py" "${core[@]}" --trace-only | tee "$D/trace.log"
```

固定轨迹四组对照各 24 次，顺序覆盖四种实现的全部排列。浮点基线取 12 次固定轨迹。报告 Prefill、Decode、整请求独立中位数。整请求计入框架余量。避免 CPU 对拍和性能测试重叠，尤其要监测图更新的主机时间。

```bash
python3 "$F/study.py" "${core[@]}" --part old:0:0:1 --parts-shadow --witness | tee "$D/witness.log"
python3 "$F/reference.py" "$(awk '$1=="PAIRED"{print $2}' "$D/witness.log")" --workers 8 --threads 3
python3 "$F/campaign.py" native "${common[@]}" --prefix n
python3 "$F/campaign.py" paired "${common[@]}" --prefix sync
python3 "$F/score.py" --board "$BOARD" --output "$D" --prefix sync --save "$D/score.json"
```

* 同实现 L2 检查实际量化输入、静态尺度和回退，覆盖 2 个 rank × 48 层 × 3 段。与同输入 C8 的差异是算法偏差，单列。
* 留出集为 216 条字段查找、387 条长文、512 条 SQuAD 和 512 条 HotpotQA。通过输入指纹对齐，报告配对变化。长文与短问答不使用强制输出作准确率证据。
* `campaign.py` 可用 `--sets` 指定子集。相同命令重跑时复核已经完成的分片，未完成部分另写日志。更换板卡需重新生成锚点。
* `screen.py` 先在真实页数据回放，测正常、压力和强制回退输入。仅单 rank、用于成本拆解或保留错误回退标记的二进制均不得提升为整模候选。成本消融不产生有效推理结果。
