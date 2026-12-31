# Triton-TLE 低比特算子

**第一次参与开发**　[开分支、拉取和交 PR](CONTRIBUTING.md) · [角色与合入条件](docs/project-workflow.md) · [五芯整模入口](docs/integration-start.md) · [W8A8 数值合同](docs/qwen3-w8a8-contract.md)

主线保留五个算子的统一接口、GPU / NPU 两类通用实现及五芯特化。跨算子流水独立登记，使用本仓库的命令定位对应的 Git 版本、启动器和实测证据。默认不启动模型、不占卡。

~~~bash
python benchmarks/pipeline.py list
python benchmarks/pipeline.py show tiangai150 moe
python benchmarks/pipeline.py stage tiangai150 moe ../t150-A --baseline
# 修改 working_source 对应的代码并提交后，在本仓库执行
python benchmarks/pipeline.py stage tiangai150 moe ../t150-B --develop
python3 -B ../t150-A/run.py --check
python3 -B ../t150-B/run.py --check
~~~

查询方向为 `attention` 或 `moe`。昇腾 Attention 从 [Orbit](research/ascend_910c/c8_orbit/README.md) 开始，[MoE 240](research/ascend_910c/moe/HANDOFF.md) 可直接打包。天垓两条流水共用 cols3x4。海光 Attention 保留 S296，MoE 单独登记 [M260 研究快照](docs/integration-start.md#海光-m260-复跑)。摩尔 R44 和[昆仑新版](docs/p800-owner-quickstart.md)是各自 Attention 的接续点，两款芯片的 MoE 继续在原分支研究。[五芯对应的运行源码和命令](docs/integration-start.md#从哪改怎么跑)随本项目维护。stage 在干净目录组装候选，依赖原交接的运行脚手架。未更改默认设备派发。

## Qwen3 开发入口

在已有本芯片 PyTorch、FlagTree/Triton 的个人容器中，进入仓库根目录。先将当前检出的 `src` 放在导入路径首位，后续修改会在下一次测试时生效。第一次验证时检查打印的路径应指向本仓库的 `src/lowbit_ops/__init__.py`。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import lowbit_ops; print(lowbit_ops.__file__)'
python -m unittest discover -s tests -v
```

整模启动器按各芯片说明加载对应的候选源码或 wheel。需要打包部署时，从所选提交执行 `python -m pip install --no-deps --no-build-isolation .`。离线构建需要环境中已有 setuptools 和 wheel。

| 成员要做什么 | 入口 |
| --- | --- |
| 改公共算子或对拍 | [五个算子](src/lowbit_ops/ops/) 按 GEMM、Attention、Softmax、RMSNorm、SwiGLU 分目录。每个算子的 GPU、NPU 派发入口分别在 `gpu.py`、`npu.py`。两端共用数值合同和 PyTorch 参考；RMSNorm 还共用[同一份设备实现](src/lowbit_ops/ops/rmsnorm/shared.py)。 |
| 改一款芯片的实现 | [芯片后端](src/lowbit_ops/backends/) 存放 tile、页布局、特化 kernel 和原生代码。[vLLM 接入](src/lowbit_ops/integrations/vllm/README.md) 负责选择模型实际调用的实现。 |
| 查模型数值合同 | [W8A8 配方](recipes/qwen3_30b_a3b/w8a8.json) 列出五个入口和参考。Qwen3-30B 的 [W4A4 配方](recipes/qwen3_30b_a3b/w4a4.json) 等待模型合同确认。 |
| 复现、对照、交接 | [当前流水配方](recipes/qwen3_30b_a3b/pipelines/) 分芯片列出可复验版本。[基础复跑索引](baselines/qwen3_30b_w8a8.json) 继续支持原测试。 |

设备按输入张量选择通用实现。天垓 150、S5000 和海光 BW1000 走 GPU，昇腾 910C 走 NPU。P800 归入 NPU 开发组，走本端专用路径；公共张量派发尚未注册 XPU。芯片已有的专用快路径仍由后端选择。

设置好源码导入路径后，在个人容器中运行五算子的小输入对拍。910C 使用 `npu`，天垓和 BW1000 使用 `cuda`，S5000 使用 `musa`。恢复整模时，选择目标芯片和流水，先查看指定提交的启动器与手册。

```bash
python -m lowbit_ops.validation.smoke --device npu --verify-family
python benchmarks/pipeline.py show ascend_910c attention
```

独立 Softmax 单测使用自己的输入输出边界；整模 Attention 内的在线 Softmax 随 Attention 一起计时。公共性能优化由作者完成五芯同卡 A/B。目录迁移的实测范围、端到端数据和复跑命令见[本次验证](docs/validation/full-layout-20261209.md)。
