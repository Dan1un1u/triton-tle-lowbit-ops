# BW1000 MoE 开发入口

## 当前研究版本 M260

**日常开发**用[固定的 16 题](M260_REPLAY.md#6开发题集和验证题集)。先看相对 S296 和原生 W8A8 逐题的转对与转错，复用已有自然生成对照。新候选可用 `screen --native-control`，不用每次加载 BF16。只在锁定待验收的版本后按需运行完整验证集。

[结果和精度](M260_RESULTS.md) · [分段与实机计数](PROFILE.md) · [开发接续](DEVELOPMENT.md)

实机工作从 [M260 复跑步骤](M260_REPLAY.md) 开始。推理源码为 `857035f842b2`，单卡对照始终为 `bb1be271` 的完整 S296。要检查本地保存的证据，使用带实验记录的分支根目录执行下列命令。下文未给 `--prefix` 的示例是历史 M183 复跑。

~~~bash
python3 -B research/moe_bw1000/research_check.py --prefix m260
python3 -B research/moe_bw1000/test_m260_panels.py
~~~

M260 与 S296 的区别在 MoE。Attention 的 4×48 处派发和图模式保持原样。正式数字来自自然生成，开发样本、固定轨迹和 profiler 仅用于归因。第三、第四和第五组已经分别用于三个版本，均不能当作新的留出集。

## 之前的研究版本

[M183 后续改动与 M243、M251 的同图复跑](DEVELOPMENT.md) · [只读核对开发证据](development_limits.py)

[M183 的成绩与限制](M183_RESULTS.md) · [M140 历史对照](RESULTS.md) · [张量和代码位置](DATAFLOW.md) · [主要瓶颈](PROFILE.md)

使用单卡、TP=1、并发 1、32K 输入、8K 分块、128 输出、禁前缀复用和 FULL_DECODE_ONLY。每请求有 4×48 个 Prefill 层块和 127 步 Decode 重放。本文是研究复跑说明，正式交接仍用 [S296](../bw1000_pv/S296_HANDOFF.md)。

## 本机先核对已保存的证据

在包含研究记录的分支根目录，用 Python 3.10 及以上版本执行。无需模型或加速卡。

~~~bash
python3 -B research/moe_bw1000/research_check.py
python3 -B research/moe_bw1000/test_research_check.py
~~~

工具按 M183 的注册记录核对实测代码、单算子和模型派发、逐层取值、题组和统计口径。从旧检出的裸推理源码启动会缺少正式评测后才生成的证据。检查器会拒绝缺失证据和不同批次的混用。脱敏汇总只能验证各记录之间的一致性。要重算逐题分数、逐位差异和时延，仍需在设备端执行下面的流程。

默认会读到干净重编和单份部署。查看输出中的 `clean_single_ms` 和 `resources`。前者是单进程只保留一份 Down 权重时的三段请求均值，单位为毫秒。后者把原题双图、独立题双图和单份部署的每一份设备采样记录与各自的自然生成结果关联。重现到中间阶段时，可加 `--through fixed`、`--through primary` 或 `--through independent`，输出会标出检查到哪一步。

## 两个源码目录

在海光宿主机上选一张没有进程、利用率接近零且显存空闲的 render 设备。使用项目原有的固定镜像、检查点和题库。不要将 SSH 凭据复制进容器。研究目录应在原生 Linux 文件系统干净检出。选用下表的完整提交，在 [RUNBOOK](RUNBOOK.md) 从选卡开始，执行到「无修改的整模对照」结束，保留同一 Bash 会话。

|复跑对象|研究提交|recipe|
|---|---|---|
|M118| `117faadb6333591aef5cc00f4707bd315e92bd8e` | `pd16` |
|M140| `1a2ac052273b7897558ca06e9ef1e9d99ebf0506` | `p_u1` |
|M183，含单份部署修复| `707a3b8d58ee7b8eccfae081f4ad2b1665376da1` | `p_top8` |

控制组源码独立检出 `bb1be271`。所有对象都使用相同的翻页方法、Attention、QKV、Gate 87 和三处 Decode 融合。底座 `bridge-fixed` 保留常规 O 投影。确认匹配图的 436 个节点和 48 层派发，分辨改动前后各自的二进制。底座的 Gate 87 标志只能确认入口，还需读取 `decode_capture.overrides` 和实际时间线。

## M183 开发复跑

先在上表的 M183 检出中运行。旧的 `ea4b216d` 会在单份权重打包时拒绝模式 164。修复版证据前缀是 `m183r`。生成每项证据时保持同一条工作路径、同一个提交和同一张卡。下面使用独立前缀，输出写到 `$root/jobs/next-*`。不使用未选定的正式题组。

~~~bash
replay_product() {
    python3 -B "$study/$m/moe_runs.py" --ref-src "$src" --reference "$job" \
        --gpu "$gpu" --cases "$cases" --workspace "$root" --prefix next- \
        --candidate p_top8 --tail 164 "$@"
}
replay_product capture
replay_product proof
replay_product counters
replay_product fixed
replay_product screen
replay_product single
~~~

确认 `selection.variant=8`，192 次选路。Decode 要看到 48 处生产者与尾核相连，`selected_mv<2,0,5,4>` 和 `tail16<60,4,5,272>` 每请求各 6096 次。只有前 768 列是有效乘积。此版无单独的 `isolate` 阶段。[预设协议](M183_PROTOCOL.md) 与 [实验记录](EXPERIMENTS.md) 说明如何分别评价两个改动。

## M140 同卡对照

运行 M140 的最短完整开发流程如下。M118 早于编排脚本，按 RUNBOOK 的 M118 章节调用底层入口。切换研究提交或设备时另建工作目录。每组 A/B 必须同一张卡。

~~~bash
replay_moe() {
    python3 -B "$study/$m/moe_runs.py" --ref-src "$src" --reference "$job" \
        --gpu "$gpu" --cases "$cases" --workspace "$root" --prefix trial- \
        --candidate p_u1 --tail 64 "$@"
}
replay_moe proof --print-only
replay_moe capture
replay_moe proof
replay_moe counters
replay_moe fixed
replay_moe isolate
replay_moe screen
replay_moe single
~~~

- `proof` 检查四处真实路由、508 个 Decode 层步、单一面板的两种消费者。投影最坏同合同相对 L2 必须低于 1%，另查整数码、尺度与融合前后位模式。
- `fixed` 用双图重放做配对与时间线。核实 192 处投影和每个请求的图身份。`isolate` 只隔离双路定标的增量，保留行主序 Decode，不能用作部署结果。
- `screen` 使用 16 题自然生成，单独运行 AITER BF16。候选和 S296 交替。结果见 `$root/trial-dev.json`。`single` 在新进程里测试逐层转换，只留一套 Down 权重，结果见 `$root/trial-single.json`。
- 双图配对额外保留 9 GiB 对照权重。单份模式仅用于当前固定 8K 完整分块合同，退出后重新加载原权重即可恢复。不得把已重排权重交给行主序回退核。
- 先按 [数据流](DATAFLOW.md) 定位修改点。每轮只改一个因素，提交到个人分支并干净检出，重做 `proof`，再看 `fixed` 和 `screen`。不要从其它提交复制编译缓存或借用其通过记录。

正式评估见 RUNBOOK 末尾。先锁定一个候选，再跑完整原题组和未使用的独立题组。公开报告只含汇总。复现既有独立结果时，同一题组不能再次当作新留出集。

## 调整投影发射顺序后的核验

`p_issue` 和 `p_duet` 是两项独立研究。前者改变 Gate，后者在前者基础上改变 Down。禁止将开发模式同图交叉测量作为正式自然生成结果。面向单次复跑，沿用本页两个已核实的源码目录，在独立空工作区选定一个候选，并在该轮保持不变。

~~~bash
run_projection() {
    python3 -B "$study/$m/moe_runs.py" --workspace "$root" --prefix "$prefix" \
        --candidate "$arm" --tail 164 --ref-src "$src" --reference "$job" \
        --gpu "$gpu" --cases "$cases" "$@"
}
run_projection capture
run_projection proof
run_projection counters
run_projection fixed
run_projection screen
run_projection witness
run_projection single
~~~

`witness` 单独运行原 16 条开发请求。保留同一套投影、Decode 和所有图节点的数值配置，额外插入探针，逐一对比 97536 个层步的十个字段。该进程不参与计时。正式的固定轨迹、初筛与单份部署不注入探针。若更换机器码、权重、题集、设备或捕获配置，原记录无法代替新一轮核验。只需开发复跑时到此为止，禁止用独立题调参。

对于正式锁定后的研究结果，`collect_report.py WORKSPACE PREFIX NEW_OUTPUT_DIR --through fixed` 汇总实测记录。目标文件夹必须不存在。后续按评估进度用新的导出目录和 `primary`、`independent` 或 `rebuild` 复核。需要原实验主机可在无设备、无网络的容器内用同一镜像的 DTK 反汇编，不传输输入、权重或逐题生成文本。另一台机器只需 Python 即可执行 `python3 -B research_check.py --evidence EXPORTED_DIR --prefix PREFIX`。装载回执绑定每个进程的代码及元数据，派发审计确认四段各 48 层，后续 127 步图重放，单份部署另外核对与开发过程不同的内存上界。
