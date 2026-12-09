# Triton-TLE 低比特算子

当前开发以 Qwen3-30B-A3B-Instruct-2507 的 W8A8 和 32K 推理为模型用例。 [当前量化合同](docs/qwen3-w8a8-contract.md) · [项目协作手册](docs/project-workflow.md)

五芯基线的 Git 恢复点、五个通用算子的源码候选和当前协作顺序见[项目整合清单](docs/integration-start.md)。

## Qwen3 开发入口

在已有本芯片 PyTorch、FlagTree/Triton 的个人环境中，从仓库根目录安装。离线构建需要环境中已有 setuptools 和 wheel。使用仍安装了旧发行包的冻结镜像时，可用 `pip install --no-deps --no-build-isolation --target <个人目录> .` 单独安装，按该 worker 的启动说明设置导入顺序。

```bash
python -m pip install --no-deps --no-build-isolation .
python -m unittest discover -s tests -v
```

| 位置 | 本轮可用内容 |
| --- | --- |
| [公共算子](src/lowbit_ops/ops/) | SwiGLU 的 W8A8 kernel、独立 PyTorch 参考和输出缓冲接口。GEMM、Attention、Softmax 和 RMSNorm 目录各自链接冻结源码。 |
| [芯片后端](src/lowbit_ops/backends/) | 已迁 SwiGLU 冻结入口中的 910C 和天垓发射策略，其余后端记录现有实现位置。 |
| [vLLM 接入](src/lowbit_ops/integrations/vllm/README.md) | 在预热前将已有 worker 的独立 SwiGLU 调用绑定到所选实现。 |
| [模型配置](recipes/qwen3_30b_a3b/) | W8A8 合同和当前入口，Qwen3-30B W4A4 标记待定。 |
| [基线索引](baselines/qwen3_30b_w8a8.json) | 五平台的 W8A8 交接提交、标签及待补项。 |

```python
from lowbit_ops.ops.swiglu import swiglu_int8
from lowbit_ops.ops.swiglu.reference import swiglu_int8_reference

codes, scales = swiglu_int8(gate_up, implementation="auto")
reference_codes, reference_scales = swiglu_int8_reference(gate_up.cpu())
```

`gate_up` 是连续的 FP16/BF16 `[M,2H]` 张量。结果为 INT8 `[M,H]` 和逐行 FP32 scale。用 `implementation="portable"` 强制公共计算路径，`"specialized"` 要求确实命中这次迁入的专用发射路径。独立 PyTorch 参考可在 CPU 环境运行。

在带卡的个人容器内，可把新入口与冻结源码分别捕图，用同一批输入比较图重放结果。下面的 910C 示例覆盖 32 行 tile 的尾部。命令记录设备同步后的墙钟中位数、实际选择的 launcher、同合同误差及新旧输出的逐项一致性。

```bash
git fetch origin tag qwen3-30b-bw1000-handoff-20261209
git show 1b4118679caf59502e01998ad32096a7c41af0c3:portable/swiglu.py > /tmp/frozen_swiglu.py
python benchmarks/swiglu.py --device npu --rows 1025 --width 384 --dtype float16 --previous /tmp/frozen_swiglu.py --comparison exact
```

同实现迁移用 `--comparison exact` 额外检查新旧码值及 scale 逐项相等。跨实现对照用默认的 `--comparison contract`，分别检查两臂对同一 PyTorch 参考的恢复值相对 L2 < 1% 和零行。例如上述命令改用 `--rows 65536 --implementation portable --comparison contract` 可比较 910C 的公共逐行和冻结特化路径。

在天垓服务器的本分支仓库根目录运行 `bash benchmarks/tiangai150/run_swiglu_ab.sh`，可在同一单板双 die 上对比冻结版与新版 W8A8 整模。环境前提和结果字段见 [vLLM 复跑说明](src/lowbit_ops/integrations/vllm/README.md)，实测结果见 [SwiGLU 迁移验证](docs/validation/swiglu-layout-20261209.md)。

## 早期 W4A8 迁移记录

首个实现是 Llama 3.2 3B Instruct 无旋转的 `down_proj`。H100 和昇腾从同一份 Triton-TLE 源码编译，验收项为 FP32 投影输出相对 PyTorch 同精度参考的 L2 误差严格低于 1%。

### 数值约定

- 输入激活为行优先 U8 矩阵 `[M, K]`，沿用 HTP 的静态仿射 scale 和零点。
- 每个输出通道有一个 FP32 权重 scale。权重以有符号 INT4 存储，每字节沿 K 存两项，偶数项在低四位。
- kernel 在 tile 内读取和解包权重，将 U8 激活减 128 后转为 INT8。INT32 累加后补偿同样平移过的零点，再恢复激活和权重的尺度，输出 FP32。
- PyTorch 参考从未打包的 INT4 码和同一份 U8 激活直接计算。FP64 矩阵乘精确表示此处的整数累加，再按同一约定转换为 FP32。

误差为 `||Y - Y_ref||₂ / ||Y_ref||₂`。参考范数为零时，输出全零记作误差 0。

### 验证

在已配置相应 FlagTree 和 PyTorch 的单卡环境中运行。昇腾环境同时需要 torch-npu 和 CANN。

~~~bash
python validate.py --device cuda
python validate.py --device npu
~~~

基础用例覆盖 M/N/K 尾块、INT4 符号边界、非零激活零点和零输出。在本地模型库中找到已验证的 HTP 无旋转权重包后，可从其中一层导出测试数据。

~~~bash
mkdir -p .artifacts
python tools/export_htp_fixture.py \
  --layer-dir "$HTP_PACKAGE/payload/layer0" \
  --model-package "$HTP_PACKAGE_ID" \
  --output .artifacts/llama3-down.npz

python validate.py --device cuda --fixture .artifacts/llama3-down.npz
~~~

导出脚本读取 HMX 打包权重、逐通道尺度和 `middle` 激活的量化参数。默认生成固定种子的 U8 激活；已有匹配的行优先激活时，可传入 `--activation-u8`。模型权重和测试数据存放在 Git 忽略的 `.artifacts/`。

量化格式和权重布局参照 [htp-research Down8 数值参考](https://github.com/Dan1un1u/htp-research/blob/064cd2d2/htplab/llama_down8_reference.py)。

### 初版 FP32 输出正确性实测

两端分别使用 FlagTree `0.7.0+git317a0249`（H100）和 `0.6.1+ascend3.5`（昇腾 910C）。分块 `(BLOCK_M, BLOCK_N, BLOCK_K)` 分别为 `(32, 32, 64)` 和 `(16, 32, 32)`。昇腾通过较小分块降低片上统一缓冲区的占用。

| 用例 | `(M, N, K)` | H100 相对 L2 | 昇腾 910C 相对 L2 |
| --- | --- | ---: | ---: |
| 三维尾块与符号边界 | `(37, 45, 79)` | 0 | 0 |
| 零参考输出 | `(37, 45, 79)` | 0 | 0 |
| Llama 3.2 3B 第 0 层 `down_proj` | `(1, 3072, 8192)` | 0 | 0 |
| Llama 3.2 3B 第 0 层 `down_proj` | `(64, 3072, 8192)` | 0 | 0 |

模型用例使用已核验的 HTP 模型包 `43714b129853478d26ee8665763e29b3e7eb1e7aa5a95f7fe7589658a326aac9`。第 0 层使用真实 INT4 权重和量化参数，激活由固定种子 `20261127` 生成。激活 scale 为 `0.02821405790746212`，零点为 `192`。

- 两端实测 kernel 源码的 SHA-256 为 `56ab8a78ba8a91e291082c969c7bdf81db0b0749b602500ba01b3c2a131b1c02`。
- 两端实测数据文件的 SHA-256 为 `849da5d8c4dea4fdddda02db469b34f0a6c770753f656f2bf20c213b583b2f5e`。

### 厂商 FP16 对照

~~~bash
python bench_down.py --device cuda --fixture .artifacts/llama3-down.npz
python bench_down.py --device npu --fixture .artifacts/llama3-down.npz
~~~

两边使用同一份第 0 层权重码和 U8 激活。厂商侧输入预先反量化成 FP16，自研侧使用已量化的 U8 激活和已打包的 INT4 权重。两边都返回 FP16。用单流设备事件计时，每组预热 20 次，按厂商、W4A8、W4A8、厂商的顺序各采 50 次，取每种实现 100 个样本的中位数。首次编译、输入准备、权重打包与 FP16 输入的构造均在计时区间之外。

| 芯片与基线 | `M` | FP16 中位数 | W4A8 中位数 | FP16 / W4A8 |
| --- | ---: | ---: | ---: | ---: |
| H100，cuBLAS | 1 | 26.592 µs | 53.184 µs | 0.500× |
| H100，cuBLAS | 64 | 28.640 µs | 78.352 µs | 0.366× |
| 昇腾 910C，CANN | 1 | 51.470 µs | 103.547 ms | 0.000497× |
| 昇腾 910C，CANN | 64 | 52.480 µs | 414.946 ms | 0.000126× |

两个 M 使用 `N=3072, K=8192`。以上四组的 W4A8 FP16 输出相对同精度 PyTorch 参考的 L2 均为 0。

### vLLM 单层接入

在已安装 vLLM 和 FlagTree 的 Python 环境里安装本项目，vLLM 会通过 `vllm.general_plugins` 加载 `htp_w4a8_down`。

~~~bash
python -m pip install --no-deps --no-build-isolation .
export VLLM_PLUGINS=htp_w4a8_down

python run_vllm_down.py --model "$LLAMA_MODEL" --mode fp16 --input-len 64 --repeats 20
python run_vllm_down.py --model "$LLAMA_MODEL" --mode w4a8 \
  --input-len 64 --fixture .artifacts/llama3-down.npz \
  --trace .artifacts/down-trace.jsonl --repeats 0
python run_vllm_down.py --model "$LLAMA_MODEL" --mode w4a8 \
  --input-len 64 --fixture .artifacts/llama3-down.npz --repeats 20
~~~

量化适配器将第 0 层 `model.layers.0.mlp.down_proj` 的权重替换为 HTP 的 INT4 权重，并用同层的静态 scale 和零点把 FP16 激活转为 U8，随后调用独立测试里的 Triton-TLE kernel。两个模式使用单卡 eager、512 MiB KV cache 和相同的请求设置。计时覆盖 `LLM.generate` 从接收输入 token ID 到返回全部输出 token ID 的过程。调用验证和计时使用独立的进程。

在 H100 上使用 vLLM `0.32.0+cu129` 运行完整的 28 层 Llama 3.2 3B Instruct。单请求输入 64 token、生成 8 token，各模式预热一次后测量 20 次。

| 模型配置 | 请求耗时中位数 | 输出 token/s |
| --- | ---: | ---: |
| 原始 FP16 | 69.918 ms | 114.42 |
| 第 0 层 `down_proj` 改用 W4A8 | 70.413 ms | 113.62 |

本轮端到端速度比为 0.993×（FP16 耗时除以 W4A8 耗时）。单独的调用验证中，自研 kernel 执行了一次 `M=64` 的 prefill 和七次 `M=1` 的 decode。使用实际请求的量化激活与同精度 PyTorch 对拍，八次调用的相对 L2 均为 0。

后续 Attention 和 Softmax 分别保留完整 Attention 与独立 Softmax 的测试入口，整模以融合的 Attention 执行对应的 Softmax 数值逻辑。
