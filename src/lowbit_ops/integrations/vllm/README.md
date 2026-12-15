# Qwen3 vLLM 接入

## 按芯片恢复和接入

在目标服务器的项目根目录运行，使用已有的模型、厂商容器和冻结环境。单独运行 `python benchmarks/replay.py 芯片标识` 只恢复已登记的 Git 源码和手册。附加 `--` 后的参数交给该芯片原来的启动器。

| 芯片 | 当前项目接入 | 整模复跑 |
| --- | --- | --- |
| 910C | [C8 Attention 主核](../../backends/ascend_910c/c8_attention/README.md)、[独立 Attention 适配](ascend_910c/attention.py)、[Gate/Up → SwiGLU](../../backends/ascend_910c/c8_pipeline/README.md) | `python benchmarks/replay.py ascend_910c -- e2e` 复跑冻结版。个人分支见 [C8 候选复跑](#910c-c8-候选复跑)。 |
| 天垓 | [整模 worker](tiangai150/vllm_t150_portable.py)、[Attention](tiangai150/vllm_t150_attention.py) | `bash benchmarks/tiangai150/run_swiglu_ab.sh full-layout`，同板按冻结、候选、候选、冻结的顺序运行。 |
| S5000 | [W8A8 worker](mthreads_s5000/portable_runtime.py) | `python benchmarks/replay.py mthreads_s5000 --candidate --dest /data/my-work/s5000-layout-01 -- pair layout-01 1`，末尾为自行选定的空闲卡号。 |
| BW1000 | [生产 Decode worker](hygon_bw1000/bw1000_decode_load_worker.py) | `python benchmarks/replay.py hygon_bw1000 --candidate --dest /data/my-work/bw-layout-01 -- pair /data/my-work/bw-run-01 /dev/dri/renderD135`，替换为空闲设备和个人目录。 |
| P800 | [自研 W8A8 worker](kunlun_p800/p800_chunk_profile_worker.py) | 用 `python3 benchmarks/replay.py kunlun_p800` 恢复登记的交接提交。同卡 BF16 对照、图模式和尾块入口见 [P800 交接手册](../../../../docs/p800-owner-quickstart.md)。 |

S5000 和 BW1000 的 `--candidate` 将当前工作树的 Python 源码接入独立的冻结环境副本，运行日志通过 `LOWBIT_CANDIDATE_WORKER` 给出实际加载路径。`pair` 对比厂商浮点和当前自研 W8A8；比较目录迁移前后的 W8A8 时，在同一设备上再用冻结副本运行对应 W8A8。每次候选运行指定新的个人目录，保存 `candidate.json` 标记来源。在修改公共实现前先提交代码，以便用同一提交重建候选。

## 910C C8 候选复跑

**Prefill Attention** 使用 [Attention 开发手册](../../backends/ascend_910c/c8_attention/README.md) 中的 `attention.py build / operator / e2e` 三条命令。整模对照固定 SwiGLU 的 `pipe8`，逐请求核对 24K 和 32K 两处的 `shared-s8.o`。

**Gate/Up → SwiGLU** 使用下方 `--candidate` 流程。它编译五份投影与激活相关目标文件，Attention 取封存二进制。

在个人分支修改 [C8 kernel 与 worker 源码](../../backends/ascend_910c/README.md)，先完成同合同单算子验证。在已部署交接环境的 910C 宿主机，从当前仓库根目录运行以下命令。使用个人目录并确认交接配置的逻辑 die 6、7 空闲。

```bash
python benchmarks/replay.py ascend_910c --candidate --dest /data/my-work/c8-candidate-01 -- e2e
```

命令把当前分支的 `c8_pipeline/` 和相邻的 `c8-decode-host-compat-v2/` 复制到指定的新目录，保存来源提交和改动状态。在交接的 CANN 9.0 镜像中从该副本编译五份目标文件，再启动 32K 输入、128 输出、单板双 die TP=2、`FULL_DECODE_ONLY` 整模。省略 `-- e2e` 时只准备源码，之后可运行 `bash /data/my-work/c8-candidate-01/c8_pipeline/replay.sh e2e --candidate`。

从终端打印的整模结果目录进入 `c8-decode-host-compat-v2/`。查看 `w8a8/candidate-source.json`、`w8a8-input/c8-candidate.json`，以及 `w8a8/paired/` 下的 `c8-result.json` 和 `summary.json`。汇总会验证每个 rank 加载的目标文件与核心 worker 源码、48 层 Prefill 候选调用、127 次 Decode 图重放及 PyTorch 同合同相对 L2 < 1%。

候选报告里的 `serial` 与 `pipe8` 共用这次准备的 worker。与冻结版做同卡对照时，再运行表中的冻结命令，对比两次各自 `pipe8` 的 Prefill、Decode 和整请求。

## 天垓同卡整模复跑

在已部署交接环境的天垓服务器上，从本分支仓库根目录运行以下命令。

```bash
bash benchmarks/tiangai150/run_swiglu_ab.sh
```

默认使用板卡的两个 die `0,1`。可通过 `FLAGOS_T150_DEVICES=2,3` 选择另一块完整板卡。脚本复用本机镜像 `f7ca2198aa97` 以及 `/data1/flagos-qwen3-tiangai150` 下的模型、交接 bundle 和厂商 overlay，项目数据根目录可用 `FLAGOS_T150_ROOT` 指定。

旧版从交接 bundle 检出 `57f900d`，容器仅启用 `fl`。新版在同一镜像内离线构建当前 checkout 的 wheel，将安装目录只读挂载到 `/candidate-site`，在容器内设置 `VLLM_PLUGINS=fl,lowbit_ops_t150_swiglu` 并把安装路径加到冻结 worker 路径之后。两个版本均使用同一份冻结模型代码。直接从宿主机给旧版冻结启动器设置插件环境变量，容器仍只会收到 `fl`。

运行顺序为旧、新、新、旧。每次独立启动后预热一轮并计时四轮。每个 rank 在 Decode 捕图和首个真实 Prefill 请求中记录 SwiGLU 实际发射的 Triton kernel、源文件、输入 shape 和 dtype，首轮预热结束即移除观测代码。任一 rank、阶段或实现来源不符即停止。固定请求轨迹用于性能复跑。

脚本打印本轮的报告目录。各次启动的 `swiglu-rank{0,1}.json` 保存命中证据，`requests.json` 保存每次请求的时延和图计数，`comparison.json` 汇总对照。Prefill 在图外计时，Decode 使用实际生效的 `FULL_DECODE_ONLY`。

## 单独绑定 worker

直接维护 worker 启动代码时，也可在初始化、预热和捕图之前显式绑定。冻结脚本通过顶层名导入 `vllm_t150_portable`，这里使用同一个模块对象。

```python
import vllm_t150_portable
from qwen3_int8 import t150_moe
from lowbit_ops.integrations.vllm import bind_swiglu

bind_swiglu(vllm_t150_portable, implementation="auto")
bind_swiglu(t150_moe, implementation="auto")
```

worker 在 [Gate/Up 和 Down 之间调用该入口](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/qwen3_int8/vllm_t150_portable.py#L154)。厂商融合门控、910C C8 流水和直接调用其他专用 kernel 的分支各自有独立派发。正式整模接入时用 worker 日志或设备 profiling 核对实际调用，分别记录 Prefill 与 Decode。
