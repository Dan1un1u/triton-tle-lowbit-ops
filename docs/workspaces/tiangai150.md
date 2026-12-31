# 天垓 150 · 联合 Attention 和 MoE

A 和 B 分别是 `--baseline` 和 `--develop` 导出目录。完整复制导出目录，保留 `src/.git`。`ARCHIVE.md` 的检出步骤已由 stage 完成。两条线使用同一运行树。

在主仓 `src/lowbit_ops/backends/tiangai150/cols3x4` 编辑。Attention 从 `attention/pv_policy.py` 追到实际 kernel，MoE 从 `moe/tp_concurrent.py` 查看 Down 流水。新增 Python 模块时在 `moe/extensions` 放唯一命名的文件，在芯片 JSON 的 `workspace.maps` 登记 `"moe/extensions": "research/mlp_t150/extensions"`，在 `workspace.files` 同键列出文件名，在消费点按模块名 import。提交后由 stage 创建新目录。

```bash
set -eu
export FLAGOS_T150_ROOT
python3 -B "$A/run.py" --check
python3 -B "$A/run.py" test --board "$BOARD" --controls none --samples 3 --output "$OUT/repro.json"
python3 -B "$B/run.py" --check
python3 -B "$B/run.py" test --board "$BOARD" --samples 3 --output "$OUT/pair.json"
```

BOARD 取当前空闲的物理板，OUT 为个人绝对路径。A 走 reproduce，B 在同一板运行 x4 和 candidate。修改 MoE 时可给 B 增加 `--expect 实际符号名`，调度可选 `--columns 1024,1024`。查两个 rank 的 loaded、JIT sections、首轮调用和图捕获。changed_not_loaded 里出现目标模块时不得报成功。Attention 另查四组尾块、派发和编译摘要。核对 `summary.tail_sections_changed` 与 `records[].attention` 中对应 rank 的 `.text`，仅有源码版本变化不足以证明改动进入机器码。
