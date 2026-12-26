# BW1000 Prefill PV 量化交接草稿

**推荐从 1017 复跑。** 先验证冻结版，再用固定提交编译。验证与开发使用不同目录。当前变更只接管 Attention 的 Prefill，Decode、RoPE、QK Norm、MoE、物理页格式和模型权重沿用项目配方。环境要求、硬件检查和官方基线见[原手册](../../docs/bw1000-owner-quickstart.md)。

| 角色 | 固定实现提交 | family | variant | 8K 首块 |
|---|---|---:|---:|---|
| 比较对象 | `b899412` | 原实现 | 124、123 | token-query 124 |
| 硬件指数对照 | `e7bba11b9d47ae3fa2cced240a08dc4097fd3fcf` | 79 | 1091 | 沿用 1017 的保护，所有区域使用硬件指数 |
| 三块备选 | `5e232212d9f13d67c1dc7bea77685195b9d61527` | 65 | 928 | 完整保留 124 |
| 四块接管 | `f1bc51a7a312fd177e627fd9dbab3a889afe6c4c` | 74 | **1017** | 2048 个查询用 FP16 PV，其后混合并按头保护 |

1014 和 1017 使用同一个动态库，首块策略不同。1014 在额外输入上发现 PV 偏差 1.085%，仅保留作诊断。实际命中必须同时核对变体、定标代码、主核和覆盖，不能只比库文件。

### 先用这四步定位生产核

以下链接固定在实测提交。后续代码行号可能移动，优先按函数名和编译族定位。

1. 在 [Observer.select](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_worker.py#L86) 和 [attend](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_worker.py#L137) 看派发。关闭候选时还原原有 124、123。开启后检查 `(总 KV, 层号)`，再取当前请求的实际页表。四个分块各 48 次命中，运行方案名为 `P127-1017-8192-16384-24576-32768-tail256`。
2. 从 [fit](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L367)、[_combine](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L313) 和 [_pack_dwords](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L512) 追踪中心、尺度和临时布局。[保护阈值](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L157) 在 Python 侧决定，首块量程系数为 1.25。首块一个头的 32 个位置内，至少 4 个分量超出 127.5，或峰值超出 190.5，即从该组向后保护。其它块使用 64 个分量或峰值 381 的门槛。实施时向下对齐至 128 键，尾窗长 256。
3. 在 [1017 的 C++ 入口](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L1380) 看实际实例。首块用 `launch<false,false,2048>`，后三块用 `launch<false,false,0,true,5,100>`。再看 [模板常量](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L1266)、[block127](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L976)、[consume](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L406) 和 [K 到 V 的交接](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_wave.hip#L481)。编译时模板族用 74，运行时变体用 1017。首块与主路径每线程分别用 246、245 个向量寄存器，均无 Scratch 溢写。动态 LDS 均为 16 KiB。详见[设备指令](evidence/b74g-isa.json)。
4. 最后看 [主核与修复](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L857) 和 [独立参考](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_ref.py#L55)。普通的局部浮点保护在主核完成。页表异常、分母失稳等情况另进 [重算](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_stage.py#L750)。测量时这两类开销都要计入。只比较首块用 [front_pair](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_model.py#L79)，测整请求用 [pair](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_model.py#L13)，剖析调用另用 [profile_pair](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/f1bc51a7a312fd177e627fd9dbab3a889afe6c4c/research/bw1000_pv/pv_model.py#L59)。

## 1　建两个工作树

以下命令在 Linux Bash 下执行，要求 Python 3.10 以上、Git 完整历史以及原环境的本地镜像、模型、设备权限。通过组织已确认指纹的 SSH 直连，凭据只允许从自己的本机读取。网络受限时可用内部 Git bundle 传入同一段历史。先在已有仓库中执行以下命令，工作树名称需尚未使用。

~~~bash
set -euo pipefail
umask 077
git fetch origin research/pv-quant-bw1000
git worktree add --detach ../bw-pv-tools FETCH_HEAD
git worktree add --detach ../bw-pv-pin f1bc51a7a312fd177e627fd9dbab3a889afe6c4c
cd ../bw-pv-tools
p=research/bw1000_pv
pin=$(cd ../bw-pv-pin && pwd -P)
python3 -B "$p/test_protocol.py"
for f in /sys/class/drm/renderD*/device; do
    printf '%s  %s  busy=%s  vram_bytes=%s\n' "$f" "$(basename "$(readlink -f "$f")")" \
      "$(cat "$f/gpu_busy_percent")" "$(cat "$f/mem_info_vram_used")"
done
~~~

用站点监控、进程与显存核对实际空闲的卡。一次 A/B 固定同一张，跨实验不锁死板号。脚本每步在独立容器中运行，挂载只读权重和评测包，结束后释放容器。自己选一处有权限、在仓库之外的私有目录。全流程保留全部中间张量时建议预留 175 GiB 及日志空间，内存盘与宿主 RAM 共享预算。只跑 A/A 与尾块不需要全量激活。

~~~bash
read -r -p 'Idle /dev/dri/renderD... > ' gpu
read -r -p 'Private parent folder outside Git > ' parent
test -c "$gpu" && test -d "$parent" || exit 2
run=$(mktemp -d "$(realpath "$parent")/bwpv.XXXXXXXX")
out="$run/results"
cap="$run/captures"
run_bw1000() {
    python3 -B "$p/reproduce.py" --source "$pin" --out "$out" --gpu "$gpu" \
      --captures "$cap" "$@"
}
run_bw1000 verify aa build tail --plan
run_bw1000 verify aa
run_bw1000 build tail stress causal counters equivalence
~~~

上面默认使用 `--release b74g`。硬件指数对照另建表中的 `e7bba11` 源码工作树，改用 `--release b79h`，并使用新输出、新采集目录。驱动会同时核对源码提交、编译族和动态库，再决定能否执行。实际命中和逐块派发仍由单算子与模型回执验证。

[复跑入口](reproduce.py)读取[固定配置](evidence/b74g-release.json)，核对源码和编译库。库 SHA-256 以 `f0064ec9db51` 开头。编译器或镜像不同会导致摘要改变，此时先按原手册核验环境。在自己的开发分支上验证不同实现请用第 5 节。脚本拒绝覆盖已有输出。保持同一 Bash 会话，断线后恢复上面几个变量，按已经完成的阶段接续。

- `aa` 先运行冻结单算子、配对和跟踪，再以 `BW1000_ATTENTION_BUILD=1` 重编，向后两项传入 `BW1000_ATTENTION_FROM`。看 `aa.json`。冻结前三块为 124，尾块为 fragment-pairs 123。单层实验入口或只见 JIT 日志均不足以证明命中。
- `tail/op.json` 为既有第 47 层夹具，8K 新查询、32K 总 KV。FP16 组的厂商、冻结、1017 完整边界约为 **27.00、17.69、11.69 ms**。用 `vendor_full / pv1017_full` 算加速，数值单位为微秒。另有输入就绪边界和 BF16 接口组。禁止用候选就绪时间去除厂商完整时间。
- `stress`、`causal`、`equivalence` 分别检查压力条件、未来扰动和重放一致性。后者在此编译族仅作为自身重复性检查。`events.json` 是硬件计数，不作墙钟分割。

## 2　准备同一组输入

取得团队的私有评测包，变量 `cases` 指向已解包的目录。应包含 `source.json`、三个天垓评测脚本、`shard0.json` 至 `shard5.json`、`heldout.json`、`reserve.json` 和 `confirmation.json`。不提交题面、答案、激活、权重、原始日志或访问凭据。验收面板六片共 384 条，附加数值输入不参与评分。

~~~bash
read -r -p 'Extracted internal cases directory > ' cases
cases=$(realpath "$cases")
~~~

<details>
<summary>需要重新建立私有包时展开</summary>

在能访问天垓原始资料和分支历史的机器上执行。将 `src` 设为包含 `fresh1/inputs` 的目录。需要其下的 manifest 和第 00、01、08、09、10 块。在项目根目录运行，`run` 是前文的私有目录。lookup 的输入按原脚本的种子生成。生成后内部传输整个目录到目标机，再设置 `cases`。

~~~bash
git fetch origin research/t150-orbit-transfer
git cat-file -t 5faa5c074ade4ec0cee248952ef0b1055c0e46f0
cases="$run/inputs"
mkdir -m 700 "$cases"
python3 -B "$p/cases.py" --heldout "$src" "$run/stage.tar.gz"
tar -xzf "$run/stage.tar.gz" -C "$cases"
python3 -B "$p/reserve.py" "$src" "$cases/reserve.json"
python3 -B "$p/reserve.py" --confirmation "$src" "$cases/confirmation.json"
~~~
</details>

## 3　整模配对和全量数值

~~~bash
run_bw1000 capture
run_bw1000 front front-causal --cases "$cases"
run_bw1000 replay fixed
python3 -B "$p/inspect_run.py" "$out" --level pair

run_bw1000 heldout numeric --cases "$cases"
run_bw1000 recapture live --cases "$cases"
run_bw1000 reserve challenge --cases "$cases"
run_bw1000 confirmation-capture confirmation --cases "$cases"
python3 -B "$p/inspect_run.py" "$out" --level tensors
~~~

- `replay` 重新捕获后依次回放第 47 层的 8K、16K、24K、32K。输入为投影后且 Q/K 已经做完 Norm、RoPE 的真实张量，模型实际接口为 BF16。独立捕获的首块要与其余三块的 K/V 对齐。捕获用额外的同步和复制，时延不参与对比。
- `fixed` 先隔离是否接管首块，再比较完整冻结与新版本。每项 10 对交替请求，使用固定生成轨迹。看 `fixed/first-pair.json`、`fixed.json`、`profile.json` 和 `fixed-receipt.json`。新路径在四个块各 48 层。冻结、候选均为单卡、并发 1、32768 入、128 出、8192 分块、`FULL_DECODE_ONLY`，每请求重放 127 次。Prefill 在该官方模式下按块派发。单算子的图回放是另一项独立测试。
- `numeric` 和 `live` 分别用冻结版与候选自身的激活。每组 3 个请求 × 48 层 × 4 块。每个张量均对拍全部 33,554,432 个元素。第一批 6 个附加输入用于发现风险，第二批 6 个用于独立复核。两批均为每题首块 48 层、后三块各 8 个指定层。`confirmation-capture` 使用新工具生成额外输入，`confirmation` 经 `--op-source` 回到固定实现对拍。
- 查 `same_l2` 时使用小数比值，0.0001 表示 0.01%。`pv_only_l2` 只隔离 PV。`actual_l2` 是最终输出相对相同物理 QKV 的 FP32 公式。`frozen_l2` 单列。出现 `rescued_waves` 时要另查实际重算行，见下节。按最坏张量验收，不用多层均值掩盖超标。

## 4　自然生成和离线核验

~~~bash
run_bw1000 controls natural pack --cases "$cases"
python3 -B "$p/inspect_run.py" "$out" --level natural
python3 -B "$p/guard_cost.py" "$out/pairs.json" "$out/guards.json" \
    --collect "$out/pv/requests.json" > "$out/guard-summary.json"
python3 -B "$p/stage.py" summarize "$out/summary.json" "$out/pairs.json"
~~~

`controls` 各自载入官方 AITER BF16、原生 W8A8、冻结浮点 PV。最后一个模型由 `natural` 载入，使用与 `replay` 同一份已验证的库。第二张卡的独立重复实验换新目录，先跑 `natural`，再跑 `controls pack`。同一卡的四份记录必须都有 384 个不同输入，配对按输入摘要一一对应。用贪心自然生成，忽略提前 EOS、固定长度 128，无既定输出序列。

`stage.py summarize` 需要 NumPy，允许在本机仅用脱敏 `pairs.json` 做。输出按题配对重采样。注意保存正确的 `natural-receipt.json` 与 `fixed-receipt.json`，检查镜像、PCI、主核、图配置和实际分块。如果只需复核仓库内记录，从本分支文档工作树运行下列命令。离线审阅需要可读取对应 Git 对象和 NumPy，不需要加速卡。

~~~bash
python3 -B "$p/audit_bundle.py" --release b74g --level all
python3 -B "$p/audit_bundle.py" --release b65 --level all
~~~

独立复测只跑了四组自然请求、`build tail replay` 且已有 `pack` 时，可用 `python3 -B "$p/inspect_run.py" "$out" --level panel` 单独复核这一组。若对照臂来自这张卡的同一批实验，附加 `--controls "$other/bf16" "$other/native" "$other/frozen"`，顺序固定。检查器会从各自运行目录重读模型调度、物理设备、容器镜像、源文件和输入摘要，并逐项核对配对文件。它不替代固定轨迹与全层检查。

需要检查 384 条自然请求的中间输出时，另按[敏感层与保护事件核对](TRAJECTORY.md)运行。带采集的运行不能参与速度排名。

<details>
<summary>核对真实重算行</summary>

主对拍会将芯片真实结果同整块默认公式比较。若某个波前走了紧急重算，再用 [rescue_proof.py](rescue_proof.py) 针对该波前独立算稳定的在线 Softmax 和 FP16 PV，以重算后的参考替换这些行，核对局部和完整输出。下面的示例适用于首块基准请求的第 2 层。若测试收到其它输入，按相应标记选择有效层，分析脚本要求确有触发。辅助程序使用单独临时工作树，已验证库和固定核心代码不改。

~~~bash
git worktree add --detach "$run/proof" f1bc51a7a312fd177e627fd9dbab3a889afe6c4c
for tool in runner.py rescue_proof.py; do
    git show "b7505df:$p/$tool" > "$run/proof/$p/$tool"
done
python3 -B "$run/proof/$p/runner.py" --gpu "$gpu" --out "$out/rescue-base" \
    --compiled "$out/build" --inputs "$cap/front/base" rescue --variant 1017 --layers 2
~~~
</details>

## 5　从当前成果继续开发

另起个人工作树，给新候选单独的输出目录。以下模板回放现有 1017，面对新代码应替换 `family` 和 `variant`。同一次更改只改变一个因素，先用 `--plan` 核对命令。可只复用同一组**冻结输入**，前提是来源一致，卡的选择按本次对照重新核实。不要复用不同版本的 library、op.json 或候选激活。

~~~bash
git worktree add -b work/bw1000-pv-your-id "$run/dev" HEAD
devout="$run/results-dev"
python3 -B "$run/dev/$p/workflow.py" develop front-causal --out "$devout" \
    --gpu "$gpu" --family 74 --variant 1017 --captures "$cap" --plan
~~~

去掉 `--plan` 执行。先看同卡速度、命中和逐项正确性，再补齐与第 3、4 节相同的阶段。`workflow.py` 按所在工作树执行，显式传 `--family` 和 `--variant`，不要用旧默认值。需要回放 928 时用表中的 65 族固定检出和它自己的 `workflow.py`，跳过 `front`、`front-causal` 和第二批附加输入。其余单算子和整模步骤相同。

| 要验证的问题 | 第一处修改 | 一起检查 |
|---|---|---|
| V 的定标区间、中心和量化步长 | [pv_stage.py](pv_stage.py) 中的 `fit`、`_combine`、`_pack_dwords` | [pv_ref.py](pv_ref.py) 独立 PyTorch 公式，`_pack_dwords` 的 K/V 和 FP16 保护区地址 |
| QK 到 P 及 PV 交接 | [pv_wave.hip](pv_wave.hip) 的 `consume`、`block127`、`transfer::launch` | 先看 `PV_FAMILY` 和 case 编号，图回放对照、[内层指令](inner_loop.py)、[设备计数器](events.py) |
| 命中哪些分块、哪些层 | [risk.py](risk.py) 和 [pv_worker.py](pv_worker.py) 的 `plan`、`attend` | [pv_model.py](pv_model.py)、`profile.json` 的 `calls.pv_main` 与 `calls.old_main`，[stage.py](stage.py) 的逐条检查 |
| 稳定性与边界 | [stress.py](stress.py)、[causal.py](causal.py) | 缺页、极端分数、未来位扰动、重放确定性和原始 KV 内容 |
| 冻结路径 | `backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime` 的 `bw1000_attention_wave_worker.py`，`attention_wave_fragment_pairs.hip` | 123、124 是 A 臂。候选走研究目录的 `pv_worker`，保留 A 臂可切换 |

给新实验加一个未用的变体号，必要时增加一个编译族。相同内核配置也要确认 `policy`、`TRANSFER`、`shift_limits`、`FRONT` 等 Python 选择器返回的值。调整算法时独立更新数值合同和参考。更换 HIP 调度时保持输入与参考不动，同输入核对每个输出元素。保留单卡同轮 A/B，记录真实回退次数，训练用例与阶段验收输入分开。

工作流在 `--compiled` 下只接受已编译库，在 `--verified` 下使用已对拍的库和证据。勿在两步中间换文件。编译失败先看 `build/pv_wave.log`，对拍看 `tail/op.json` 和 `replay/op.json`，整模看 `fixed/paired.json` 及 `fixed-receipt.json`，展开性能归因看 `profile.json`。区分固定输出轨迹的耗时和自然生成得分。二者都需要核实 4×8192 的输入分块与 127 次图重放。
