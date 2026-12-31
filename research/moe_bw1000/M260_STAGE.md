# BW1000 MoE 研究快照 M260

M260 只改变 MoE 一侧。S296 的 Attention、页缓存、图模式和量化口径保持不变。交接状态为研究候选。恢复旧版可直接选择 `hygon_bw1000 attention` 并使用 S296 的完整配方。

|角色|源码或证据|
|---|---|
|A，原整模 S296|交接 `a0d5d0cb1a448c46253ca521ba8e25a78374c2b8`，推理 `bb1be271d6321ded5dea8f1c070b77fc6a4bc05d`|
|B，实测 M260|`857035f842b27018fa41a98dc591e60a0f6a47df`。MoE 的 `stage --baseline` 恢复此提交|
|C，待验证的导出|不加 `--baseline`。在 `receipt.json` 中核对 source、snapshot、runtime、staged 和 files。未修改时 C 应与 B 相同|
|完整记录|研究分支 `research/moe-bw1000`。用 `prepare` 取项目登记的快照。测量、重建与开发题工具都在这个快照里|

## 先核对存档

在含有 M260 登记的整合分支上执行。需要完整 Git 历史、Python 3.10+ 和 NumPy。若仓库使用 `upstream` 指向主仓库，替换下面的 `origin`。输出目录必须是新的仓库外路径。已具备对象时可离线操作。

~~~bash
git fetch origin refs/heads/research/moe-bw1000 --tags
python3 -B benchmarks/pipeline.py show hygon_bw1000 moe
python3 -B benchmarks/pipeline.py prepare hygon_bw1000 moe ../M260-record
python3 -B ../M260-record/research/moe_bw1000/research_check.py --prefix m260
python3 -B benchmarks/pipeline.py stage hygon_bw1000 moe ../M260-B --baseline
python3 -B benchmarks/pipeline.py stage hygon_bw1000 moe ../M260-C
~~~

选择 CPU 复算时到此即可。若直接检出的就是研究分支，可在根目录执行 `python3 -B research/moe_bw1000/research_check.py --prefix m260`。研究快照内的 `research/moe_bw1000/M260_RESULTS.md` 记录锁定结果，`M260_REPLAY.md` 记录完整复跑与开发题方法。这里的文件名均相对该目录。最新研究工具不能覆盖 B 中用过的驱动。

独立 384 题上 AITER BF16、原生 W8A8、S296、M260 整请求均值分别为 6133.37、5703.46、3039.97、2877.79 ms。M260 的 Prefill 为 1962.24 ms，Decode 为 911.48 ms。相对 BF16 为 2.1313×，相对 S296 省 162.18 ms。S296 与 M260 的 384 条生成序列逐条一致。原生 W8A8 与 M260 均答对 194 题，个别题目有变化。每组计时单独报告，跨捕获时 Decode 减时不稳定。

## 在导出的 src 中复跑

同一张海光 BW1000，TP=1、并发 1、32K 输入、128 输出、8K 分块、禁前缀复用、FULL_DECODE_ONLY。先从记录树查看 `docs/bw1000-fp16-pv-reference.md` 的镜像和设备要求、`research/bw1000_pv/HANDOFF.md` 的原始题包准备办法。权重与题包仅放私有目录。

在 Linux 的 B 或 C 导出目录中打开 Bash，配置空闲 render 节点 `GPU`、私有可写的 `RUN_ROOT` 和原始开发题目录 `CASES`。若已进入对应的 `src`，跳过第一行。保持同一会话。脚本只从该 src 创建 S296 的参照目录，不重新检出研究分支覆盖候选。

~~~bash
cd src
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
: "${GPU:?idle render node}" "${RUN_ROOT:?private scratch}" "${CASES:?development inputs}"
study=$(pwd -P)
p=research/bw1000_pv
m=research/moe_bw1000
root=$(mktemp -d "$(realpath "$RUN_ROOT")/m260-XXXXXXXX")
cases=$(realpath "$CASES")
gpu=$GPU
src="$root/src/ref"
job="$root/jobs/ref"
mkdir -p "$root/src" "$root/jobs"
python3 -B - <<'PY'
import hashlib, json, pathlib, subprocess
r=json.loads(pathlib.Path("../receipt.json").read_bytes())
assert (r["chip"],r["track"])==("hygon_bw1000","moe")
assert r["runtime"]=="857035f842b27018fa41a98dc591e60a0f6a47df"
assert r["staged"]==subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
if r["mode"]=="baseline":
    assert r["staged"]==r["runtime"] and not r["files"]
else:
    assert r["mode"]=="candidate" and r["files"]
    for rel,item in r["files"].items():
        assert hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest()==item["sha256"]
print(r["mode"],r["staged"])
PY
git -c core.autocrlf=false worktree add --detach "$src" bb1be271d6321ded5dea8f1c070b77fc6a4bc05d
python3 -B "$p/checkout_receipt.py" "$src" bb1be271
python3 -B "$p/checkout_receipt.py" "$study" "$(git rev-parse HEAD)"
common=(--gpu "$gpu" --root "$job" --cases "$cases" --arm panel --page flip8
        --policy guard43 --gate pack4_kn --matched-controls --rank-gate 87
        --qkv-layout dpp16 --o-rows)
run296() { python3 -B "$src/$p/next_run.py" "${common[@]}" "$@"; }
moe() {
    python3 -B "$study/$m/moe_runs.py" --prefix m260 --workspace "$root" \
        --gpu "$gpu" --cases "$cases" --ref-src "$src" --reference "$job" \
        --candidate p_duet --tail 164 --external-restore direct_four \
        --gate-schedule write_s --down-schedule write_s \
        --encode-schedule guarded --wave-budget norm4-code3 "$@"
}
moe --print-only fixed
~~~

确认打印的配方含 `--issue-serving`、`p_duet+cross`、`--decode-pair rgt`、`--packed-decode 164`。以下才会占用设备。为两份导出分别选择独立的新运行目录。单次对照始终使用同一物理卡。

~~~bash
run296 --steps prepare tail-probe fixed
run296 --epilogues hidden router tail --steps bridge-shadow bridge-fixed bridge-live
python3 -B "$m/baseline.py" "$job" "$root/locked.json"
moe capture
moe proof
moe fixed
moe screen
python3 -B "$m/issue_receipt.py" "$root/loads.json" \
    "$root/jobs/m260op" "$root/jobs/m260ab" "$root/jobs/m260nat"
~~~

`proof` 包含同卡厂商 FP16 对照和逐元素检查。`fixed` 在同一个引擎中交替运行完整 S296 和候选，单独抓取时间线。`screen` 仅在 16 道开发题上自然生成。已缓存对照可用记录树内的 `dev_trend.py` 做离线比较。仅在锁定新版本后才考虑独立验收。既有 384 题结果不能用作新方法未见题。

## 如何确认新代码进入模型

- 对照 `receipt.json` 的 staged 与运行目录 `ffn-plan.json` 中的 study.source。核对 overlay 对应文件、`ffn-issue-loaded.json` 和 `ffn-down-loaded.json`。Gate 和 Down 的写回均选 `write_s`，实际对象必须通过相应身份检查。
- 单请求 192 个层块。两段投影、整行编码和 Post 各 192 次。跨层归并 188 次，末层 4 次。Attention 仍为 S296，二进制摘要前缀 `741bee7b8aff`。Decode 的 127 步中 Gate 13 和 Tail 164 各执行 6096 次，保留 hidden、router 和 tail 融合。
- 改动在整合分支完成并提交，再生成新目录。更改指令或调度时，先用同卡 `proof` 验证新的对象和对应的算子证据。不要复用旧对象、不匹配的板号或删除身份断言。回退时选择原 S296 或重新生成未经修改的 M260 基线，不在导出副本中开发。
