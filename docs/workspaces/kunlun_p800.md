# 昆仑 P800 · 分页 Attention

在主仓 `src/lowbit_ops/backends/kunlun_p800` 修改 `prefill` 派发或 `native/p800_history_640_depth3.xpu` 长段主核。A 和 B 分别是 `--baseline` 和 `--develop` 导出目录，传输时保留 `src/.git`。`ARCHIVE.md` 用于查资产及正式评测，候选包勿用 `benchmarks/replay.py` 重新还原旧快照。

```bash
set -eu
export P800_DEVICE P800_MODEL_DIR P800_FLAGTREE_DIR P800_TAIL_FIXTURES PV_PAGES_DIR
for J in "$A" "$B"; do
  R="$OUT/$(basename "$J")"
  run() { python3 -B "$J/run.py" "$@"; }
  run --check
  run prepare "$R"
  run tail timing "$R"
  run tail boundary "$R"
  run custom "$R" 3
done
```

OUT 是个人输出目录，所有路径均用绝对路径，A、B 目录名不同。P800_MODEL_DIR 指向包含 `Qwen3-30B-A3B-Instruct-2507` 和 `Qwen3-30B-A3B-Instruct-2507-RedHatAI-W8A8` 的模型父目录。P800_FLAGTREE_DIR、P800_TAIL_FIXTURES 指向旧交接区的 flagtree 和 tail-fixtures，PV_PAGES_DIR 指向 20261229 的 pages。选空闲 `/dev/xpuN`，N 与 xpu-smi 序号可能不同。入口按 sysfs 的 PCI 地址匹配管理序号和 UUID，如已有 `P800_UUID` 会核对。一次对照使用同一张卡。`k640-build.json` 的 binary 必须与两组尾块、每条整模结果中 24K/32K 的 long_history_sha256 一致，且 127 次 Decode 重放。修改长段主核应比较 A 与 B 的二进制，仅变调度则检查目标层实际派发。三轮通过后另做正式九轮和自然生成。
