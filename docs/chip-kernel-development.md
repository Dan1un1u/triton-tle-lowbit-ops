# 芯片 Kernel 开发者手册

初稿 · 2026-11-29

芯片 Kernel 开发者负责特定芯片上的 kernel 实现、适配和调优，交付正确性、同卡厂商 FP16 对照和后端特化配置。项目 leader 管理承载芯片的服务器、接入权限和公共开发环境。 [项目协作手册](project-workflow.md)

接到 Qwen3-30B 的算子后，先按当前合同核对数值接口和本芯片的 KV、派发约定，再复跑对应基线。 [Qwen3-30B W8A8 量化合同](qwen3-w8a8-contract.md)

## 获取目标机和开发环境

1. 从项目 leader 获取目标服务器的接入信息、公共镜像和容器启动模板。登录后用 `hostname` 确认连接到目标机。
2. 使用项目 leader 发布的镜像和本机模板，在启动时填写个人目录、容器名和本次使用的设备。把个人 Git 目录挂载到 `/workspace`。如需共享权重，单独挂载为只读。
3. 在实测记录中填写芯片型号、驱动、SDK、PyTorch、FlagTree 版本和镜像 ID。适配需要新增或变更公共依赖时，把所需版本和最小复现交给项目 leader 协调。 [FlagTree 安装文档](https://docs.flagos.io/projects/FlagTree/zh-cn/latest/getting_started/install.html)

下面是 Bash 启动模板的结构。`backend_args` 取自项目 leader 发布的本机模板，其中包括设备、驱动挂载和环境参数。H100 与 910C 各用自己的配置。910C 的设备编号和 DIE 映射按模板核对。

```bash
docker run --rm -it --pull=never \
  --name "$container_name" \
  "${backend_args[@]}" \
  --mount "type=bind,source=$repo_dir,target=/workspace" \
  --workdir /workspace \
  "$image" bash
```

当前 910C 已用过指定 `/dev/davinci*` 节点及驱动目录的映射方式。切换物理设备时，按本机模板传入新卡号启动个人容器，再挂回同一工作目录。 [Docker 设备参数](https://docs.docker.com/reference/cli/docker/container/run/#device) · [昇腾设备映射文档](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#manual-device-mapping-without-ascend-docker-runtime)

## 自选设备并验证环境

1. 在宿主机查看进程和设备显存，选择自己可用的空闲设备。910C 使用 `npu-smi info`，再查询计划使用的设备和 DIE。下例的两个 ID 按本机编号填写。

   ```bash
   npu-smi info
   npu-smi info -t proc-mem -i "$npu_id" -c "$die_id"
   ```

2. 启动个人容器，核对容器内逻辑设备对应的物理卡。先执行一次 PyTorch 设备运算，确认设备及运行库都能工作。910C 容器里可以执行下面的命令。

   ```bash
   python -c "import torch, torch_npu; print((torch.ones(1, device='npu') + 1).cpu())"
   ```

3. 在容器内的仓库根目录运行 Qwen3 W8A8 五算子小输入检查。导入路径应指向当前检出的 `src/lowbit_ops/__init__.py`。910C 使用 `npu`，天垓和 BW1000 使用 `cuda`，S5000 使用 `musa`。

   ```bash
   export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'import lowbit_ops; print(lowbit_ops.__file__)'
   python -m lowbit_ops.validation.smoke --device npu
   ```

4. 记下本轮使用的镜像 ID、物理和逻辑设备、启动和验证命令。正式计时前再次检查同卡进程。遇到同时用卡，成员自行换卡或择时复测，用完结束自己的任务。

宿主机有卡而个人容器看不到时，先核对传入的卡号和模板。接入、宿主机驱动、Docker 或公共镜像的问题，记录目标机、命令和报错，交给项目 leader 协调。PyTorch 能在设备上运行而 TLE kernel 编译失败时，由芯片 Kernel 开发者用最小失败用例排查 FlagTree 后端和 lowering。

## 接手一个算子

1. 从算子负责人取同一个提交号、合同、输入和复跑命令。在个人复验目录检出该版本，用 `git rev-parse HEAD` 核对。权重或大型 fixture 单独获取并核对校验值。
2. 复跑小输入、边界和目标形状。默认在容器内用 CPU 计算独立 PyTorch 参考，用目标卡跑 kernel，比较完整输出，确认相对 L2 < 1%。编译或对拍失败时，记录首个失败形状、实际类型、版本和复现命令。
3. 找到本芯片的厂商 FP16 算子入口。对齐输入形状、输出语义和输出精度，使用可比的计时边界，记录调用的库和 API。不同接口的布局准备或元数据工作写在测量记录中。

已有交接版本的平台，从 [芯片基线登记](../baselines/qwen3_30b_w8a8.json) 恢复锁定的版本。以下命令打印冻结源码、对应手册和整模启动器的位置。候选改动在当前开发分支的 `src/lowbit_ops/backends/<芯片>/` 提交，接入代码放在同包 `integrations/vllm/<芯片>/` 下。 [分平台运行命令](../src/lowbit_ops/integrations/vllm/README.md)

```bash
python benchmarks/replay.py ascend_910c
```

## 计时与性能优化

**计时从两个边界分别做。** 输入就绪计时从各自接口所需输入准备完成开始。含运行时准备的计时纳入实际必需的动态量化、布局变换、KV 写页等步骤，厂商侧从可比的上游输入开始。记录具体纳入的操作，区分两行结果。

- 完成正确性后再采样。首次编译和预热单独执行，稳定后的重复测量用设备事件，记录样本数量、统计值和执行模式。首次出数或遇到回退时，用相同的形状、图模式和设备状态单独跑 profiling。
- 算出 `低比特耗时 / 厂商 FP16 耗时`，任务书门槛为 **≤ 0.83**。速度比写作 `厂商 FP16 耗时 / 低比特耗时`。用同一边界的两项数据计算。
- 用 profiling 找到差距再改。GEMM 可看解包、数据搬运、矩阵计算和输出处理。910C 分页 Attention 可分看 QK、Softmax 及 P 的重量化或打包、搬运及 Cube 等待、PV。先选一项，在同一基线上做单变量 A/B，复跑参考、两种计时边界和对应的 profiler 项。
- 芯片侧可调 tile、访存布局、流水和启动配置。有必要的专用 kernel 通过共用接口派发。涉及公共量化合同的改动，与算子负责人共同定参考和实测范围。

## 在 vLLM 复验同一候选

把完成单算子对拍的候选接入本机 vLLM，和整模负责人用同一模型与量化配置切换前后版本。先用 worker 日志或 profiler 确认实际命中和回退，再用固定请求做正式计时。分开读 prefill 和 decode，并记整模时延与吞吐。发现单算子收益在整模里变小时，当轮核对量化、数据重排、KV cache 更新和调度的时间线，据此选择下一处本机优化。 [项目迭代流程](project-workflow.md#算子与端到端迭代)

优化 910C 生产 C8 Attention 时，按 [Attention 专用流程](../src/lowbit_ops/backends/ascend_910c/c8_attention/README.md) 重建 `shared-s8.o`，对齐 32K 尾块约 9.5 ms 的输入就绪基线。修改 910C Gate/Up → SwiGLU 的成员，按 [C8 候选复跑](../src/lowbit_ops/integrations/vllm/README.md#910c-c8-候选复跑) 从个人分支编译并接入候选，核对两个 rank 的实际产物与调用次数。

## 结果怎么回传

每次交付用同一条记录关联提交、镜像、卡号和测试结果。

```text
芯片和设备
算子、位宽、形状
算子提交号、参考版本、输入校验值
镜像 ID、驱动、SDK、FlagTree、PyTorch
执行命令、实际派发路径
相对 L2 和通过状态
计时边界、厂商 FP16 API、两边时延、时延比
本轮优化假设、单算子前后时延和 profiling 证据
vLLM 请求与候选版本、实际派发、prefill、decode 和整模前后结果
本轮结论和下一项改动
```

在对应 PR 附复跑命令和摘要结果，把原始日志放在团队可访问的项目目录。芯片 Kernel 开发者在目标机复跑整模，vLLM 负责人统一对照条件并核对实际命中、融合和回退。在交回的记录中注明所用开发提交和冻结恢复点。
