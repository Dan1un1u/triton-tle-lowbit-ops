# 天垓 150 · 三段通道分片的精度复核

研究分支为 `research/mlp-moe-t150`。这里只改 Prefill MoE 加权部分和的传输方式。沿用 W8A8 专家投影、原有 384 通道分片、768 + 768 + 512 的输出分列、全 48 层、相同 Attention、KV 和 Decode。所有方案均不复制对端专家权重。阶段性能和质量分开看，见 [RESULTS](RESULTS.md)。

## 四种传输与原方案

| 选项 | 每个元素的表示 | 双缓冲预留，每 die | 含义 |
|---|---|---:|---|
| `cols3` | 2 位指数、7 位小数、符号和共享指数 | 41 MiB | 早期性能对照 |
| `cols3e3` | 增至 3 位指数 | 45 MiB | 降低小值截断 |
| `cols3e4` | 增至 4 位指数 | 49 MiB | 精度消融，仍可能改变很小的值 |
| `cols3bf` | 完整 BF16 | 64 MiB | 不压缩对照 |
| `cols3x4` | 4 位指数差，超出范围时传完整指数 | 81 MiB | 无损传递本地 BF16 部分和 |

每 32 列一组。`cols3x4` 先对本 die 的八份 Down 结果执行逐项 FP32 权重乘加，局部结果舍入到 BF16。保留原来的符号与尾数，最大指数记作 H。对当前指数 e，存 H − e，0 至 14 直接编码，15 表示这里另有一个完整指数。向对端写入时只为有标记的位置写额外字节，恢复时读同一位置。完整指数缓冲区按最坏情况预留，双缓冲总容量和实际传输的字节数不同。两端都用原值做最后的 FP32 加法，最终结果为 BF16。所谓无损限于这里的通信。权重量化、激活函数、路由权重和其余算子仍遵守各自的精度约定。

### 改动位置

- 在 [tp_modes.py](tp_modes.py) 注册选项和缓冲长度。[peer_combine.py](peer_combine.py) 只对预设长度开放双端映射。
- [seq_contiguous.py](seq_contiguous.py) 的 `E < 0` 分支在发送前保存未压缩本地值。[tp_concurrent.py](tp_concurrent.py) 根据标记掩码读取对端例外指数。新路径不对未标记的旧字节作任何假设。
- 单独验证时，先核对 [tp_curve_test.py](tp_curve_test.py) 的同精度独立参考与压力用例，再用 [panel.py](panel.py) 覆盖一次真实请求所有层块。完整不压缩对照使用 `cols3bf`，它保持相同的 W8A8 专家计算。测速表中的 BF16 指原始浮点整模。

## 上机

先按[原手册](../../docs/tiangai150-owner-quickstart.md)核对模型、镜像、运行路径和冻结 Git 对象。在独立工作树运行，清空此前由实验环境传入的 `T150_DEVELOPMENT_SHA`，让运行器记录当前提交。确认所选物理板的两个 die 都空闲。同一个分片下的所有对照都绑定到相同的物理板。编号和路径由实际使用者填写。

```bash
unset T150_DEVELOPMENT_SHA
M=research/mlp_t150
METHOD=cols3x4
COMMON=(--board "$BOARD" --variant dual_square --decode down --topk both
        --split-router --window --act exact --gate-silu boundary
        --tp-codec "$METHOD" --decode-packet)
python3 -Bu "$M/run.py" "${COMMON[@]}" --shard 0 --samples 1 --panel
python3 -Bu "$M/run.py" "${COMMON[@]}" --shard 0 --samples 4 --memory-probe
python3 -Bu "$M/holdout.py" "${COMMON[@]}" --tag "$METHOD" --sensors 8 \
    --shard "$SHARD" --replicate --arms all
```

前两条为诊断，耗时不能用于测速。最后一条是正式主集的四组对照，分片号为 0 至 5，每个 64 题。要加跑另一种传输方式，在同板执行下面这条命令。方法和标签都从同一个变量取值，避免仅改标签却仍跑旧内核。

```bash
OTHER=cols3
python3 -Bu "$M/holdout.py" --board "$BOARD" --shard "$SHARD" --replicate \
    --variant dual_square --decode down --topk both --split-router --window \
    --act exact --gate-silu boundary --decode-packet --sensors 8 \
    --tag "$OTHER" --tp-codec "$OTHER" --arms candidate
```

去掉 `--replicate` 后，分片 0、1 是混合留出。替换成 `--qa-dir "$QA704"` 或 `--retrieval` 对应 704 问答和 288 检索。实际采集顺序和对照来源见 [实验记录](EXPERIMENTS.md)。

记录每组的 RUN_DIR，保留原始文件。使用当前研究分支的 `study.py` 按分片顺序传入各个 RUN_DIR。例如把六个独立目录组成 Bash 数组 `REPS` 后，执行 `python3 -B "$M/study.py" "${REPS[@]}" --output "$OUT/reptest.json"`。同板对照分开运行时，每种方法独立生成一份汇总。检查 `_twin_gate`、`_tp_first`、`_tp_end`、`_tp_finish` 每端预热各 192 次，`_tp_step` 两段合计 384 次，两端 Decode 每个请求各实际重放 127 次。若启用复制权重路径、前缀复用、强制输出或 Attention 回退，不能用来证明当前结论。

## 额外新题

使用项目固定的 [SQuAD 2.0 开发集](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json)、同一检查点的 tokenizer.json 和 704 题输入目录中的 manifest.json。以下第一条命令需要在已有 tokenizers 的环境中执行，只需 CPU。输出目录必须尚未创建。

```bash
python3 -B "$M/squad_complement.py" "$SQUAD" "$TOKENIZER" "$QA704/manifest.json" "$EXTRA"
python3 -Bu "$M/holdout.py" "${COMMON[@]}" --tag "$METHOD" --sensors 8 \
    --shard "$SHARD" --extra-squad "$EXTRA" --arms native_candidate
```

第一条命令复现既有 512 个匿名指纹后生成其余 692 题，校验清单和全部输入顺序。总共六组，每组 115 或 116 题。与上述旧题目标段落和问题不重复。若逐项运行，可选 `--arms native` 或 `--arms candidate`。保持完整图、自然生成 128 个 token 和短答评分。原始问答、权重、容器和运行日志都留在机器上。

## 离线核查

在包含各采集提交的完整研究仓库中，使用 Python 和 NumPy 执行 `python3 -B research/mlp_t150/precision_audit.py --git --output precision.json`。无需连接服务器。脚本读取已归档证据，复核实际加载文件、编译产物、每端调用和重放次数、输入、物理板、配对统计、显存和 PyTorch 误差。开发新版本时，请把新数据放在新的输出目录，按新提交检查，避免覆盖本轮原始证据。
