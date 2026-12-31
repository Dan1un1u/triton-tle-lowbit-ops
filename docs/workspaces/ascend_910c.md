# 昇腾 910C · Orbit Attention 和 MoE 240

A 和 B 分别是 `--baseline` 和 `--develop` 的导出目录。每条线单独 stage，路径用绝对路径。本地用完整历史打包，仅传包到本人的服务器目录。`ARCHIVE.md` 提供依赖和历史对照，无需再切换分支。选择空闲物理板，BOARD 是板号，P 是已验证的策略模板目录。A、B 在同一板顺序执行。

## Attention

修改主仓 `research/ascend_910c/c8_orbit/candidate`，同目录新增 .h、.hpp、.cce 时需从实际编译入口引用。可用 `git apply research/ascend_910c/c8_orbit/window2.patch` 在独立练习分支产生真实差异，提交后再 stage。

```bash
python3 -B "$A/run.py" pack "$OUT/attn-A.tgz"
python3 -B "$B/run.py" pack "$OUT/attn-B.tgz"
```

在服务器使用独立新目录，先设 `arm=A`，第二次设 `arm=B`。核对 `graph68.json`、两个 `graph68-r*.json` 及 `paired.json`，A 实测对象前缀 6592cdc84f13，B 必须命中新对象。

```bash
set -eu
export BOARD P
export R="$OUT/attention-$arm"
mkdir -m 700 "$R"
tar xzf "$OUT/attn-$arm.tgz" -C "$R"
case "$arm" in A) mode=reproduce;; B) mode=develop;; *) exit 2;; esac
bash "$R/runner/replay.sh" "$mode"
```

## MoE

A 和 B 改指 MoE 导出目录。修改 `research/ascend_910c/moe` 中的 `nz_tiles.cce` 等源码。入口根据回执自动选择 240 或候选。使用同一份封存 Orbit 包，避免把 Attention 的变化带入 MoE。

```bash
python3 -B "$A/run.py" pack "$OUT/moe-A.tgz" --orbit-pack "$OUT/attn-A.tgz"
python3 -B "$B/run.py" pack "$OUT/moe-B.tgz" --orbit-pack "$OUT/attn-A.tgz"
```

在服务器设置 `arm=A` 或 `arm=B`。如已在同板完成 Attention 的 A，设 `R="$OUT/attention-A"`。否则先 unset R，在 A 包中复跑 Orbit，随后两组共用 `R="$OUT/moe-A/replay"`。如果在同一 shell 中刚跑完 Attention B，务必先把 R 指回 A。

```bash
set -eu
export BOARD P R
W="$OUT/moe-$arm"
mkdir -m 700 "$W"
tar xzf "$OUT/moe-$arm.tgz" -C "$W"
cd "$W"
bash owner.sh init
bash owner.sh check
if [ "$arm" = A ] && [ -z "${R:-}" ]; then bash owner.sh orbit; fi
export R=${R:-"$OUT/moe-A/replay"}
bash owner.sh build
bash owner.sh audit audit
bash owner.sh pair paired
```

核对 live/sources.json、audit.json、paired.json，两端各 48 层、实际对象、通信和图重放均须有证据。把两组的 audit.json、paired.json、同名 -board.json 和 live/sources.json 取回后，在主仓库分别执行复核，RUN 指向各组的取回目录。只对 A 追加 `--exact-240`。

```bash
m=research/ascend_910c/moe
python3 -B "$m/analysis/review_session.py" "$RUN/live/sources.json" "$RUN/audit.json" "$RUN/paired.json"
```

本轮改 Down 时，比较复核输出的 `down` 摘要与两端实际加载对象。修改其他阶段时看对应模块和对象，不能要求未改动的 Down 也换摘要。
