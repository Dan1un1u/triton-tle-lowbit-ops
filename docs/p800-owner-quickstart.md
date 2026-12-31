# 昆仑芯 P800 接续开发手册

接手开发请先按[统一入口](integration-start.md)生成 A 和 B，随后读 [P800 工作区指南](workspaces/kunlun_p800.md)。已有导出目录时跳过下面的历史恢复步骤。`benchmarks/replay.py` 仅用于从零复跑封存代码，会重新取固定提交。 本次交接标签为 `qwen3-30b-p800-handoff-20261229`。先复跑原样版本，再在自己的分支改动一个变量。结果和复核条件见[验收记录](../baselines/kunlun_p800/qwen3-30b-20261229/README.md)。

> **旧入口已停用。** `handoff/p800-kernels`、`qwen3-30b-p800-handoff-20261211`、旧版 Python 导出目录和旧自研 4.91402 s 记录仅供溯源。旧加载器可能把 MoE 两组量化步长连同厂商原参数放大 127 倍。固定轨迹仍可跑完，旧自研自然生成曾为 0/384。不要把旧目录中的 `portable_runtime.py` 或编译产物覆盖到新目录。20261211 目录中的镜像清单、FlagTree、两份尾块输入和固定请求继续使用。

[混合 PV 精度归因与离线复核](validation/p800-accuracy-20261231.md)记录了 576 题独立验证和逐题复核命令。保留交接版的混合 PV，开发阶段先用 48 题看趋势。

## 1. 从哪里开始

项目 leader 管理服务器和共享环境。成员通过已有堡垒机 SSH 直连，在自己的工作目录复用本机镜像。用 `xpu-smi`、`xpu-smi -q` 及 `/sys/class/kunlun/xpu*/device` 的 PCI 地址核对空闲设备与 UUID。一次对照保持同卡，下一轮可重新选卡。脚本会检查占用并只映射一个设备和 `/dev/xpuctrl`。不要把凭据写入环境脚本、镜像或仓库。

在线时从已更新的项目主仓库根目录执行。`benchmarks/replay.py` 按 [Git 索引](../baselines/qwen3_30b_w8a8.json) 取出固定提交。在离线机器上预先导入包含该提交的 Git 历史。已经在上述新标签的独立检出中时，直接从 `git switch` 开始。没有 GitHub 连接时，可先在服务器用下面的离线包检出同一标签，再跳到 `git switch`。这份包只包含项目 Git 对象。

~~~bash
set -euo pipefail
drop=/data/flagos-qwen3-p800/handoff/qwen3-30b-p800-20261229
(cd "$drop" && sha256sum --check bundle.sha256)
work=$(mktemp -d "$HOME/p800-work-XXXXXXXX")
git init -q "$work/source"
cd "$work/source"
git fetch --no-tags "$drop/p800-handoff.bundle" refs/tags/qwen3-30b-p800-handoff-20261229
git switch --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$(cat "$drop/COMMIT")"
~~~

在线恢复与通用环境设置如下。

~~~bash
set -euo pipefail
work=$(mktemp -d "$HOME/p800-work-XXXXXXXX")
python3 benchmarks/replay.py kunlun_p800 --dest "$work/source"
cd "$work/source"
git switch -c backend/p800-prefill-week1
git rev-parse HEAD
git status --short

common=/data/flagos-qwen3-p800
assets="$common/handoff/qwen3-30b-p800-20261211"
inputs="$common/handoff/qwen3-30b-p800-20261229"
export P800_MODEL_DIR="$common/models"
export P800_FLAGTREE_DIR="$assets/flagtree"
export P800_TAIL_FIXTURES="$assets/tail-fixtures"
export PV_PAGES_DIR="$inputs/pages"
xpu-smi
xpu-smi -L
read -r -p '空闲卡的完整设备路径，例如 /dev/xpuN  ' P800_DEVICE
read -r -p '这张卡对应的完整 UUID  ' P800_UUID
export P800_DEVICE P800_UUID
b=benchmarks/kunlun_p800
run=$(mktemp -d "$HOME/p800-run-XXXXXXXX")
printf '实验目录 %s\n' "$run"
~~~

宿主机使用 Python 3.10 或更高版本及 Docker。需要官方 BF16 和 `Qwen3-30B-A3B-Instruct-2507-RedHatAI-W8A8` 两个完整权重目录。镜像、模型配置和工具链由[环境校验器](../benchmarks/kunlun_p800/verify_environment.py)检查。[新增清单](../baselines/kunlun_p800/qwen3-30b-20261229/shared-assets.sha256)固定五份官方 BF16 分页快照与两份公开题源。原始输入、权重、回答和设备 UUID 留在服务器。

## 2. 复跑速度和算子精度

Qwen3 单卡，TP=1，并发 1，输入 32,768，输出 128，页长 128。vLLM 按 8,192 个新 token 分四块执行 Prefill。`FULL_DECODE_ONLY` 捕获 Decode，每请求重放 127 次。关闭前缀复用和 XProfiler。四块结束时的 KV 长度分别为 8K、16K、24K 和 32K。

~~~bash
bash "$b/replay.sh" bf16 "$run/bf16" 9
bash "$b/replay.sh" w8a8 "$run/w8a8" 9
bash "$b/replay.sh" prepare "$run/custom"
bash "$b/tail.sh" timing "$run/custom"
bash "$b/tail.sh" boundary "$run/custom"
bash "$b/replay.sh" custom "$run/custom" 9 \
    --bf16-json "$run/bf16/results/official-hot-bf16.json"
python3 "$b/verify_release.py" --bf16 "$run/bf16" --w8a8 "$run/w8a8" \
    --custom "$run/custom" --boundary > "$run/speed.json"
~~~

- `prepare` 从本次检出编译 K640 长核、首两块短核、采样核。源码、头文件和三份二进制绑定在 `k640-build.json`。改源码后换新目录重新 prepare。旧布局、旧二进制或准备后再修改的源码会被拒绝。
- `timing` 在真实尾块 144 和 191 上检查分子、分母及峰值的未写哨兵、保护决定、回退和全量输出。每份检查 33,554,432 个值，`pytorch.l2 < 0.01`。`pytorch.algorithm_l2` 是针对浮点 PV 计算的额外算法偏差。旧 K640 只读挂载给对照进程，不能用 `stock_main` 算厂商加速比。
- `boundary` 从 Q/K/V 和已有历史页开始，包含新页写入、当前量化及布局准备、Attention、保护和输出。厂商 FP16 与厂商 BF16 分列。`boundary-four-0.json` 是第 0 层四块，`boundary-tail-47.json` 是第 47 层最后一块。设备图时间与含主机决策的时间分开。四块整体另计时，不能平均四个加速比。正式单算子用同次厂商 FP16 时长除以自研时长。捕获和建图不计入热态时延。
- `custom` 会先预热和验证 4 种物理页顺序，再按交替顺序跑 9 对专家路由。每个样本都必须执行 192 次整数 QK。首两块各 48 次短核，24K 和 32K 每段各 96 次长核。检查 `long_history_binaries` 和 `long_history_sha256`，确认与尾块的长核一致。默认加载审计要求 48 层 MoE 均校验通过。
- 取 `device-route-verified-summary.json` 的 `medians_s.candidate`。同一目录的 `stock` 与 `candidate` 只切换专家路由。比较两版 Attention 必须分别建目录并比较各自的 `candidate`。整请求取墙钟中位数，包含两阶段之间的调度。测速固定输出轨迹，无法验证模型回答。

## 3. 独立下游验收

只用这一组题做交付复核。开发调参使用两份尾块或另建开发集。自然生成采用空替换队列、贪心解码、不强制最小生成长度，生成 128 token 后按第一个 EOS 截断评分。每次只跑一个容器。下列命令复用上一节的运行目录和同一张卡。

~~~bash
bash "$b/quality.sh" prepare "$inputs/qa" "$run/panel"
bash "$b/quality.sh" custom "$run/custom" "$run/panel"
bash "$b/quality.sh" w8a8 "$run/w8a8" "$run/panel"
bash "$b/quality.sh" bf16 "$run/bf16" "$run/panel"
python3 "$b/verify_release.py" --bf16 "$run/bf16" --w8a8 "$run/w8a8" \
    --custom "$run/custom" --boundary --quality > "$run/release.json"
~~~

`independent` 单列 384 道新题。HotpotQA 192、SQuAD 96、八字段查表 96。问答按规范化精确匹配，查表要求八个编号与顺序全部正确。同时报总命中数和三类精确匹配率的等权平均。Token F1 和字段正确率只作补充。三路输入顺序必须相同，每题核对 127 次图重放。不要按中间得分改参数或只挑一段汇报。目录损坏或运行中断时保留日志，换新目录完整重跑失败的一路。

## 4. 继续开发

- [MoE 加载](../src/lowbit_ops/backends/kunlun_p800/moe_scales.py) 在厂商加载前独立复制 Gate/Up 与 Down 两组权重步长。厂商转换后核对不同存储及 `原步长 × 127 = 厂商最大值`。两组尺度的单位必须保持独立。
- [生产调度](../benchmarks/kunlun_p800/harness/model_timeline.py) 通过 [vLLM worker](../src/lowbit_ops/integrations/vllm/kunlun_p800/portable_timeline_worker.py) 进入[长核选择](../src/lowbit_ops/backends/kunlun_p800/prefill/late_mixed_stripes.py)。首两块看 [early KV](../src/lowbit_ops/backends/kunlun_p800/native/p800_critical_early_kv.xpu)，后两块改 [K640](../src/lowbit_ops/backends/kunlun_p800/native/p800_history_640_depth3.xpu)。保留原文件名和运行符号。
- [量化配置](../src/lowbit_ops/backends/kunlun_p800/native/p800_pv_config.hpp) 与 [区域选择](../src/lowbit_ops/backends/kunlun_p800/prefill/pv_features.py) 共同定义混合区域。改数值规则时同步更新 [PyTorch 参考](../benchmarks/kunlun_p800/harness/pv_mixed_reference.py)。[Decode](../src/lowbit_ops/backends/kunlun_p800/replay_abi/quant_attention/decode_qk_reuse.py) 的 `FP16_BRIDGE` 描述整数点积后的分数交接，Q/K 仍为 INT8。
- 独立分析使用 `bash "$b/replay.sh" profile "$run/profile"`。跟踪目录独立，不能作为正式计时。旧的 `tail.sh profile`、`tail.sh timing --exact` 和任意改名的长核不再作为交接入口。

首周先提交一份复跑记录，再对一个可解释的瓶颈做同卡 A/B。报告提交号、三份二进制摘要、完整边界、长段命中、回退数量、实现误差及整模三项时延。先用 profiling 判断额外工作是否落在关键路径，避免单纯扩大 INT8 覆盖率。沿用 1% 整请求净收益作为 PV 研究判断线，项目的 1.5× 整模与 1.2× 单算子门槛单独报告。

~~~bash
# 完成一次源码修改之后，保留原目录作为 A
bash "$b/replay.sh" prepare "$run/candidate"
bash "$b/tail.sh" timing "$run/candidate"
bash "$b/tail.sh" boundary "$run/candidate"
bash "$b/replay.sh" custom "$run/candidate" 9 \
    --bf16-json "$run/bf16/results/official-hot-bf16.json"
python3 "$b/verify_release.py" --bf16 "$run/bf16" --w8a8 "$run/w8a8" \
    --custom "$run/candidate" --boundary > "$run/candidate-speed.json"
~~~

按索引恢复的目录默认不配置推送地址。将个人 fork 添加为远端后，仅推送个人开发分支。提交源代码和简要证据。不要上传权重、问题正文、答案、原始模型输出、日志或凭据。
