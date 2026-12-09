# Qwen3 vLLM 接入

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
