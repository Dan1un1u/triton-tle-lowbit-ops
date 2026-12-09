# Qwen3 vLLM 接入

首次迁移沿用冻结 worker 已有的 `portable.swiglu.swiglu_int8` 调用签名和 `out=(codes, scales)`。启动天垓交接版 worker 时，把新 wheel 安装到个人目录，在容器的 `PYTHONPATH` 中保留原有厂商 overlay、`/work/qwen3_int8` 和 `/work` 的顺序，并将新安装目录追加到末尾。将容器内的 `VLLM_PLUGINS` 从 `fl` 设为 `fl,lowbit_ops_t150_swiglu`。插件在每个进程中绑定模型使用的两个模块，包括特化专家路径。仅选择 `fl` 时，该插件不会绑定 worker，Python 按导入顺序解析 `portable.swiglu`。

直接维护 worker 启动代码时，也可在初始化、预热和捕图之前显式绑定。冻结脚本通过顶层名导入 `vllm_t150_portable`，这里使用同一个模块对象。

```python
import vllm_t150_portable
from qwen3_int8 import t150_moe
from lowbit_ops.integrations.vllm import bind_swiglu

bind_swiglu(vllm_t150_portable, implementation="auto")
bind_swiglu(t150_moe, implementation="auto")
```

worker 在 [Gate/Up 和 Down 之间调用该入口](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1b4118679caf59502e01998ad32096a7c41af0c3/qwen3_int8/vllm_t150_portable.py#L154)。厂商融合门控、910C C8 流水和直接调用其他专用 kernel 的分支各自有独立派发。正式整模接入时用 worker 日志或设备 profiling 核对实际调用，分别记录 Prefill 与 Decode。
