# BW1000 Prefill PV 量化交接草稿

接手时先完成一次不改代码的回放，再用个人分支改一个变量。保留 [原 BW1000 手册](../../docs/bw1000-owner-quickstart.md)用来恢复冻结路径。下文只替换 Attention 的 Prefill。Decode、RoPE、QK Norm、MoE、物理页格式和权重均沿用原配方。

## 先选实验和工作目录

从仓库根目录执行。需要 Git 完整历史，不能只拷贝单个 Python 文件。个人分支名、空闲卡和输出根目录由操作者指定。GitHub 不通时可以从可访问仓库的机器制作本分支的 Git bundle，在目标机上获取同一提交。服务器使用组内已确认指纹的 SSH 直连，禁止把凭据放到命令、文件包、容器或提交中。

| 用途 | 固定代码 | 编译参数 `family` | 参数 `variant` | 首块 |
|---|---|---:|---:|---|
| 保护完整首块的候选 | `5e232212d9f13d67c1dc7bea77685195b9d61527` | 65 | 928 | 124 |
| 首块也使用混合 PV 的实验 | `f1bc51a7a312fd177e627fd9dbab3a889afe6c4c` | 74 | 1014 | 前 2048 个查询保护 |

编译族只减少生成的 HIP 实例数。变体还会选择主核外的定标、暂存和保护策略。不要只根据 `.so` 是否存在判断命中。

~~~bash
git fetch origin research/pv-quant-bw1000
git worktree add -b work/bw1000-pv-your-id ../bw1000-pv-your-id 5e232212d9f13d67c1dc7bea77685195b9d61527
cd ../bw1000-pv-your-id
git rev-parse HEAD
p=research/bw1000_pv
python3 -B "$p/test_protocol.py"
bash backends/hygon_bw1000/tools/replay.sh verify
for f in /sys/class/drm/renderD*/device; do
    printf '%s %s  busy= %s  vram_bytes= %s\n' "$f" "$(basename "$(readlink -f "$f")")" \
      "$(cat "$f/gpu_busy_percent")" "$(cat "$f/mem_info_vram_used")"
done
~~~

使用实际空闲的 BW1000，对照站点监控、占用进程和显存确认。在项目根目录的 Bash 中运行。下面的 `gpu` 是 `/dev/dri/renderD...` 完整路径，`parent` 指向个人有写权限、空间足够且在工作树之外的文件夹。不要清理其他使用者的任务。一次 A/B 内固定同一物理卡，另一次可以重新选。单个工作流按步骤启动个人临时容器，复用现有镜像和只读模型目录，退出后删除容器。

~~~bash
read -r -p 'Idle render device > ' gpu
read -r -p 'Existing private directory outside repository > ' parent
test -c "$gpu" && test -d "$parent" || exit 2
umask 077
run=$(mktemp -d "$parent/bwpv.XXXXXXXX")
out="$run/results"
cap="$run/captures"
family=65
variant=928
run_bw1000() {
    python3 -B "$p/workflow.py" --out "$out" --gpu "$gpu" --captures "$cap" \
      --family "$family" --variant "$variant" "$@"
}
run_bw1000 verify aa --plan
run_bw1000 verify aa
~~~

选择第二行时把 Git 提交、`family`、`variant` 三者一起换掉。脚本对每次运行使用新目录。阶段可拆开调用，但不要在同一目录重复提交已完成的阶段。模型和编译器的路径及版本以 `backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime-lock.json` 为准。切换机器先部署同一资源目录，不要通过编辑锁文件跳过核验。

## A/A 后再走候选

1. `aa` 先回放原始单算子、整模和 trace，再以 `BW1000_ATTENTION_BUILD=1` 重编，给后两项传入 `BW1000_ATTENTION_FROM`。检查 `aa.json`。冻结单算子和整模必须都是 token-query 124 覆盖前三块、fragment-pairs 123 覆盖尾块。看到独立实验入口、只跑一层或只有 JIT 日志都不足以说明整模命中。
2. 下一段把单算子、异常保护、地址检查、主核计数、实际模型回放和整模连起来。尾块是 8192 个新查询和 32768 个总 KV。FP16 用于厂商对照，BF16 是模型实际传给 Attention 的输入。单算子的 `ready` 及 `full` 都要看。完整边界包括量化和页写入，不能拿 `ready` 去除厂商 `full`。
3. 先在不带性能分析器的请求上测固定轨迹配对。另取一次带跟踪的请求解释差距。用 `fixed-receipt.json` 核对同一个编译产物、相同 `pv_stage.py`、变体、各分块实际调用数和卡号。正式吞吐和得分依赖后面的自然生成。

~~~bash
run_bw1000 build tail stress causal counters equivalence
run_bw1000 capture
if [ "$family" = 74 ]; then
    run_bw1000 front front-causal --cases "$cases"
fi
run_bw1000 replay fixed
~~~

若涉及首块，先按下节设置 `cases`。也可选 `run_bw1000 develop` 代替部分步骤，它需要已有的 `base` 捕获，四块实验还需要 `front`。原始算子基线使用冻结的真实第 47 层夹具。`replay` 使用本次重新捕获的投影后、完成 Q/K Norm 和 RoPE 的三份张量。首块分开捕获时，回放会逐层比对它与主捕获的首块 K/V。捕获含有额外同步和复制，严禁拿其时延报数。

## 384 条自然生成和额外数值输入

取得团队的私有评测包后把 `cases` 设成解包目录，里面有 `source.json`、三个天垓评分/输入脚本、`shard0.json` 至 `shard5.json`、`heldout.json` 及附加的 `reserve.json`。不把题面、答案、激活、权重或原始运行日志提交到 Git。

若需要重建，在可读天垓内部资料并有该分支历史的机器上，从本仓库根目录执行。变量 `src` 指向 `fresh1/inputs/` 的父级的父级。需要该目录中的 `manifest.json`、`block00.json`、`block01.json`、`block08.json`、`block09.json`、`block10.json`。取出的五个输入块包含额外诊断样本。实际评分只用锁定的 384 条。其余查找任务按原脚本的种子生成。

~~~bash
git fetch origin research/t150-orbit-transfer
git cat-file -t 5faa5c074ade4ec0cee248952ef0b1055c0e46f0
cases="$run/inputs"
mkdir -m 700 "$cases"
python3 -B "$p/cases.py" --heldout "$src" "$run/stage.tar.gz"
tar -xzf "$run/stage.tar.gz" -C "$cases"
python3 -B "$p/reserve.py" "$src" "$cases/reserve.json"
~~~

同一目录内接着执行。完整捕获请为 928 预留 85 GiB 以上，带首块的 74 族预留 133 GiB 以上，另外留出运行日志和其他使用者的内存空间。激活可在内存盘或个人磁盘，两者都需私有权限。内存盘与宿主机 RAM 共享预算。不要将大量激活留在共享目录。

~~~bash
run_bw1000 heldout numeric recapture live --cases "$cases"
run_bw1000 reserve challenge --cases "$cases"
run_bw1000 controls natural pack --cases "$cases"
python3 -B "$p/stage.py" summarize "$out/summary.json" "$out/pairs.json"
~~~

`stage.py summarize` 需要 NumPy，可以只把脱敏的 `pairs.json` 取回本机进行。原始输出散布在 `$out` 下，不要直接加入版本控制。以上分阶段任务也可以在全新目录中一次运行 `run_bw1000 expanded --cases "$cases" --plan` 预览，再去掉 `--plan`。若阶段失败，保留失败日志及已生成的指标，修复后重新使用干净目录。不要把两个不同版本或两张卡的结果拼成同卡配对。

## 继续开发时应改哪里

| 要验证的问题 | 第一处修改 | 一起检查 |
|---|---|---|
| V 的定标区间、中心和量化步长 | [pv_stage.py](pv_stage.py) 中的 `fit`、`_combine`、`_pack_dwords` | [pv_ref.py](pv_ref.py) 独立 PyTorch 公式，`_pack_dwords` 的 K/V 和 FP16 保护区地址 |
| QK 到 P 及 PV 交接 | [pv_wave.hip](pv_wave.hip) 的 `consume`、`block127`、`transfer::launch` | 先看 `PV_FAMILY` 和 case 编号，图回放对照、[内层指令](inner_loop.py)、[设备计数器](events.py) |
| 命中哪些分块、哪些层 | [risk.py](risk.py) 和 [pv_worker.py](pv_worker.py) 的 `plan`、`attend` | [pv_model.py](pv_model.py)、`profile.json` 的 `calls.pv_main` 与 `calls.old_main`，[stage.py](stage.py) 的逐条检查 |
| 稳定性与边界 | [stress.py](stress.py)、[causal.py](causal.py) | 缺页、极端分数、未来位扰动、重放确定性和原始 KV 内容 |
| 冻结路径 | `backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime` 的 `bw1000_attention_wave_worker.py`，`attention_wave_fragment_pairs.hip` | 123、124 是 A 臂。候选走研究目录的 `pv_worker`，保留 A 臂可切换 |

给新实验加一个未用的变体号，必要时增加一个编译族。相同内核配置也要确认 `policy`、`TRANSFER`、`shift_limits`、`FRONT` 等 Python 选择器返回的值。调整算法时独立更新数值合同和参考。更换 HIP 调度时保持输入与参考不动，同输入核对每个输出元素。保留单卡同轮 A/B，记录真实回退次数，训练用例与阶段验收输入分开。

工作流在 `--compiled` 下只接受已编译库，在 `--verified` 下使用已对拍的库和证据。勿在两步中间换文件。编译失败先看 `build/pv_wave.log`，对拍看 `tail/op.json` 和 `replay/op.json`，整模看 `fixed/paired.json` 及 `fixed-receipt.json`，展开性能归因看 `profile.json`。区分固定输出轨迹的耗时和自然生成得分。二者都需要核实 4×8192 的输入分块与 127 次图重放。

## 从工作流输出复核

在研究分支**最新文档所在的单独工作树**执行下面的命令，给出上述 `out` 的绝对路径。这样即使候选提交比检查脚本更早也能验证。脚本读取原工作流目录及其编译产物，不改分支、不连设备、不追加数据。

~~~bash
python3 -B research/bw1000_pv/inspect_run.py "$out" --level pair
python3 -B research/bw1000_pv/inspect_run.py "$out" --level tensors
python3 -B research/bw1000_pv/inspect_run.py "$out" --level natural
~~~

第一步须已完成 `replay fixed` 及 `tail`，第二步增加图重放、数值对拍、因果、计数和额外六条输入的核对，第三步再检查四臂 384 条自然生成。只离线阅读提交数据则使用 [audit_bundle.py](audit_bundle.py)，不需要原服务器的私有实验目录。输出包含比例，示例 `same_l2 = 0.0001` 对应 0.01%。画图和正式置信区间均用 `stage.py summarize` 的配对结果。
