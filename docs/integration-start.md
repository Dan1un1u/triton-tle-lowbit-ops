# Qwen3-30B 五芯整合清单

## 整合起点与迁移进展

Qwen3-30B-A3B-Instruct-2507 的 W8A8 研究从本页选版本。[成员操作步骤](../CONTRIBUTING.md) · [评审和权限](project-workflow.md)。本次先让同一个仓库能准确找到各芯片的代码、复跑入口和证据。每个版本在独立 Git 工作树内运行，原引擎、容器和调度方式不变。

## 五芯基线登记

| 芯片 ID | Attention / PV | MoE 专项 | 进入整层的 token 数 |
| --- | --- | --- | --- |
| [ascend_910c](../recipes/qwen3_30b_a3b/pipelines/ascend_910c.json) | 主线 Orbit，目标对象 `6592cdc84f13` | 240 仅 Leader 本地，需增量包 | 32,768，Attention 内分四块 |
| [tiangai150](../recipes/qwen3_30b_a3b/pipelines/tiangai150.json) | full_block127 | 已交接 cols3x4，与 Attention 共用 owner.sh | 4 × 8,192 |
| [mthreads_s5000](../recipes/qwen3_30b_a3b/pipelines/mthreads_s5000.json) | R44 研究版，需保留质量对照限制 | 开发中 | 4 × 8,192 |
| [hygon_bw1000](../recipes/qwen3_30b_a3b/pipelines/hygon_bw1000.json) | S296 已交接，运行源码另锁 bb1be271 | 开发中 | 4 × 8,192 |
| [kunlun_p800](../recipes/qwen3_30b_a3b/pipelines/kunlun_p800.json) | 主线 20261229，旧权重加载器停用 | 开发中 | 4 × 8,192 |

`main` 表示该版本已进入主线，`handoff` 为独立交接，`research` 为可复查的研究快照。`local` 依赖尚未公开的 Git 对象。`in_progress` 仅表示还没有指定新 MoE 的交接版本，目前整模仍有已有的 MoE 路径。查询开发中项会明确停止，不自动改用早期实现。

### 复跑与候选

使用 Python 3.10+、Git 完整历史。先按[首次配置](../CONTRIBUTING.md#何时拉取)设置 upstream。从主线检出根目录运行下列命令。命令只查看本地对象和建立工作树，不登录服务器或占卡。

~~~bash
git fetch upstream --tags
python benchmarks/pipeline.py list
python benchmarks/pipeline.py check
python benchmarks/pipeline.py check --git
python benchmarks/pipeline.py show tiangai150 moe
python benchmarks/pipeline.py prepare tiangai150 moe ../t150-A
python benchmarks/pipeline.py prepare tiangai150 moe ../t150-B --branch backend/alice-t150-down
~~~

`check` 检查五算子、两类通用实现及五芯配方。`--git` 复核共享版本与附加提交，跳过 Leader 本地记录和开发中项。仅需一款芯片时直接 prepare，缺某个对象按报错取相应分支或标签。浅克隆先补全历史。受限机器可在联网端准备包含所需对象及标签的 bundle。

`show` 给出本次采用的提交、手册、启动器、示例源码和结果位置。路径相对于**恢复出的工作树**。A 目录用于封存对照，B 从同一版本开个人分支。若已经 prepare，不必再执行芯片手册中最初的 clone，直接接着准备私有运行目录和环境。每款芯片继续用手册中区分复现与候选的命令。跑前核对工作树与环境，跑后核对实际加载源码或二进制。仅切换 Git 分支不能证明新代码被执行。

- 910C 的 `attention` 入口只接 Orbit Attention。要改 MoE，先取得 240 交付包，按包内说明将增量 bundle 导入同一仓库，可用 `git fetch /path/to/research-moe-910c-final.bundle refs/heads/research/moe-910c:refs/remotes/leader/moe-240`。再用 `python benchmarks/pipeline.py prepare ascend_910c moe ../moe-A`。另有 `check --local` 用于连同本地对象做完整核对。
- A/B 在同一物理板上进行，可以为下一次实验另选空闲板。统一单板、并发 1、32K 输入、128 输出、图模式、首 token 归入 Prefill。MoE 每步逻辑行数为输入 token 数乘 8，实测时另核对 padding 和切分。四个 Attention 终点相同，MoE 的输入可能相差四倍。
- [原始索引](../baselines/qwen3_30b_w8a8.json)和 `benchmarks/replay.py` 用于原交接版本与既有回归测试。P800 沿用该索引的新版入口。其他四芯的新研究请查本页配方。

## 开发入口和来源

| 范围 | 维护位置 | 约束 |
| --- | --- | --- |
| 算子合同、PyTorch 参考、GPU / NPU 通用实现 | [ops](../src/lowbit_ops/ops/) 中的五个算子目录 | 家族入口为 gpu.py、npu.py，保留既有导入 |
| 定标、舍入、打包和模型适用范围 | [quantization](../src/lowbit_ops/quantization/) 与 [模型配方](../recipes/qwen3_30b_a3b/) | W8A8、W4A4 分开版本化。30B W4A4 等待合同确认 |
| 五款芯片的实现、布局、编译 | [backends](../src/lowbit_ops/backends/) | 后端决定设备侧优化，公共接口不导入厂商运行库 |
| 跨算子衔接 | [pipelines](../src/lowbit_ops/pipelines/) 和 [分芯片版本](../recipes/qwen3_30b_a3b/pipelines/) | 先共享任务边界，KV 读写、Down 归并和通信按版本绑定 |
| 整模派发、图和进程 | [vLLM](../src/lowbit_ops/integrations/vllm/) | 仅登记复现点不自动修改整模默认配置 |
| 性能、对拍、历史实验 | [benchmarks](../benchmarks/)、[validation](../src/lowbit_ops/validation/)、[research](../research/) | 原始数据单独保存，保留可复算的证据 |

[五个公共算子的配方](../recipes/qwen3_30b_a3b/w8a8.json)描述通用接口。每个整模版本的实际 PV、页面和归并约定从对应 guide 核实。独立 Softmax 单独验收，融合 Softmax 在 Attention 里计入一次。

## 按什么顺序合并

1. 五芯先固定可执行的来源、版本和验证入口。每芯单独一个配方，变更不改别人的复跑点。
2. 以昇腾和天垓验证 MoE 的两种切分及通信合同。新增候选先在个人目录复跑，稳定后独立 PR 提取运行代码和最小测试。
3. 海光、摩尔、昆仑继续现有 MoE 研究。各自达标后按[旧分支迁移步骤](../CONTRIBUTING.md#旧分支怎样迁移)提交。先验旧结果可恢复，再验新代码真实接管。任一芯片可独立晋级。
4. 只有新旧入口已完成同场复验、旧版本已归档且没有活动分支继续依赖旧入口时，才单独提清理 PR。
