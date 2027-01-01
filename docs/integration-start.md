# Qwen3-30B 五芯整合清单

## 整合起点与迁移进展

Qwen3-30B-A3B-Instruct-2507 的 W8A8 研究从本页选版本。[成员操作步骤](../CONTRIBUTING.md) · [评审和权限](project-workflow.md)。五芯的可编辑源码、运行版本和复跑证据分别登记。开发者在同一项目树上改代码，在独立目录运行 A/B，原引擎、容器和调度方式不变。

## 五芯基线登记

| 芯片 ID | Attention / PV | MoE 专项 | 进入整层的 token 数 |
| --- | --- | --- | --- |
| [ascend_910c](../recipes/qwen3_30b_a3b/pipelines/ascend_910c.json) | 主线 Orbit，目标对象 `6592cdc84f13` | [240 已集成](../research/ascend_910c/moe/HANDOFF.md) | 32,768，Attention 内分四块 |
| [tiangai150](../recipes/qwen3_30b_a3b/pipelines/tiangai150.json) | full_block127 | 已交接 cols3x4，与 Attention 共用 owner.sh | 4 × 8,192 |
| [mthreads_s5000](../recipes/qwen3_30b_a3b/pipelines/mthreads_s5000.json) | 默认 R44，可选 crest、front、crestfront。质量对照为冻结自研 W8A8 | 开发中 | 4 × 8,192 |
| [hygon_bw1000](../recipes/qwen3_30b_a3b/pipelines/hygon_bw1000.json) | S296 已交接，运行源码另锁 bb1be271 | [M260 研究快照](#海光-m260-复跑) | 4 × 8,192 |
| [kunlun_p800](../recipes/qwen3_30b_a3b/pipelines/kunlun_p800.json) | 主线 20261229，旧权重加载器停用。[混合 PV 精度归因](validation/p800-accuracy-20261231.md) | 开发中 | 4 × 8,192 |

`main` 表示该版本已进入主线，`handoff` 为独立交接，`research` 为可复查的研究快照。`integrated` 从本仓库首次引入封存清单的提交恢复。`in_progress` 仅表示还没有指定新 MoE 的交接版本，目前整模仍有已有的 MoE 路径。查询开发中项会明确停止，不自动改用早期实现。

### 每个成员的第一次 A/B

在 Linux 宿主机的个人仓库根目录工作，使用 Python 3.10+、完整 Git 历史和各芯片既有镜像。按[分支操作](../CONTRIBUTING.md#何时拉取)配置上游。离线包已包含固定 Git 对象时跳过 fetch。在 Windows 和 WSL 之间传递代码优先用 bundle，在目标系统另行 clone，避免跨系统引用 Git 工作树路径。

~~~bash
git fetch upstream --tags
python benchmarks/pipeline.py list
python benchmarks/pipeline.py check --git
python benchmarks/pipeline.py show tiangai150 moe
python benchmarks/pipeline.py stage tiangai150 moe ../A --baseline
# 编辑 show 列出的 working_source，在当前个人任务分支提交改动
python benchmarks/pipeline.py stage tiangai150 moe ../B --develop
python3 -B ../A/run.py --check
python3 -B ../B/run.py --check
~~~

1. `show` 的 `working_source` 是本仓库可编辑的示例，`edit` 是它在运行目录中的位置。先读对应芯片的 guide，查清入口和预期的图、派发、回退。一次只改一个可归因的因素。
2. `stage` 只读本地提交。请在干净工作树操作。每次指定一个不存在的仓库外目录。A 取已测运行版本，B 合入当前提交的运行源码。不会自动启动容器、占卡、联网或推送。若修改了公共合同，作者还要保证真实消费者已适配；目录变更不等于模型已命中。
3. 910C、天垓、S5000、P800 先读各自的 `GUIDE.md`，用导出根目录的 `run.py` 启动。参数中的相对路径以 `src/` 为准，推荐写绝对路径。`ARCHIVE.md` 仅供查询资产和历史口径。海光则沿用下表的 S296 和 M260 入口。四芯的 B 推荐显式传 `--develop`，已有普通 stage 的源码覆盖行为保留。
4. 记录 `git -C ../B/src rev-parse HEAD`，核对 receipt、模型两端实际加载对象和计时日志。B 可在一次性副本里产生仅供运行的提交，不能在该副本里开发或将其作为 PR 基线。把下一次编辑做回本仓库，重新提交和导出。
5. 选择空闲板，同一次 A/B 固定物理板。单板、并发 1、32K 输入、128 输出、图模式，首 token 归入 Prefill。MoE 每步逻辑行数为输入 token 数乘 8，另核对 padding 和切分。四个 Attention 终点相同，MoE 的实际输入可能相差四倍。

`--check` 只检查交付目录，不能证明真机调用。跨机器可传完整导出目录（包含隐藏文件）或在服务器从相同提交重新 stage。910C 可只传打好的包，摩尔可省略 `src/.git`。海光保留 `.stage-git/`。切勿将个人仓库的 .git、凭据或密钥一起上传。

`receipt.json` 的 source 是集成提交，snapshot 是交接提交，runtime 是装配底座，staged 是实际运行树提交。映射文件在 files 逐项登记，原生目录直接使用 Git 提交。A 的 staged 必须与 snapshot 一致。若 B 产物未变，先查是否落回旧入口。改调度可以复用核，但须另交实际派发变化。

### 从哪改、怎么跑

| 方向 | 编辑位置与启动方法 |
| --- | --- |
| [910C Attention](workspaces/ascend_910c.md) | 改 [candidate](../research/ascend_910c/c8_orbit/candidate/)，用 run.py pack，分别跑 reproduce / develop。对照以 6592cdc84f13 开头 |
| [910C MoE](workspaces/ascend_910c.md) | 改 [240](../research/ascend_910c/moe/)，run.py pack 自动区分 A 与 B。共用同板 A 的 Orbit 复跑，验证两端各 48 层 |
| [天垓两条流水](workspaces/tiangai150.md) | 改 [cols3x4](../src/lowbit_ops/backends/tiangai150/cols3x4/)，用 run.py test 同时检查双端模块和编译对象。新增扩展须登记并导入 |
| [S5000 Attention](workspaces/mthreads_s5000.md) | 改 [R44](../src/lowbit_ops/backends/mthreads_s5000/r44/)，B 用 `--develop --variant crestfront`。独立目录编译、对拍、封存、核对整模派发。开发时用 `run.py dev64`，参见[同卡迁移证据](validation/s5000-pv-accuracy.json) |
| BW1000 Attention | [S296](../src/lowbit_ops/backends/hygon_bw1000/s296/)。交接 a0d5d0cb 内含后续实验，A、B 的运行底座均取 bb1be271。按 GUIDE.md 中的参数从已生成的 `src/research/bw1000_pv/next_run.py` 启动。可加 `--plan` 先看命令。不能再次检出 bb1be271 覆盖 B。promotion 和独立统计脚本在交接树中 |
| BW1000 MoE | [M260](../src/lowbit_ops/backends/hygon_bw1000/m260/) 中的 Gate/Down 写回和 TopK。用 `moe` 导出后按 GUIDE.md 在各自的 src 中运行 `research/moe_bw1000/moe_runs.py`。完整整模对照保留 S296 的三项 Decode 融合 |
| [P800 Attention](workspaces/kunlun_p800.md) | 改[后端](../src/lowbit_ops/backends/kunlun_p800/)，用 run.py prepare、tail 和 custom。按 PCI 地址核卡，核对尾块和整模的实际二进制 |

### 海光 M260 复跑

先区分完整 S296 对照 A、实测 M260 对照 B 和本次导出 C。MoE 的 `--baseline` 恢复 B。要回退到 A，选择 `attention --baseline` 导出原运行树，并按 S296 手册启用完整配置。M260 的 [复跑手册](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/9670927b451f8ddbe9d74ded9f5c395b8c1b5f7d/research/moe_bw1000/M260_STAGE.md)和[实测记录](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/9670927b451f8ddbe9d74ded9f5c395b8c1b5f7d/research/moe_bw1000/M260_RESULTS.md)保存在研究快照。

~~~bash
# 若只拉取过主线，先补齐研究分支和 S296 标签
git fetch upstream refs/heads/research/moe-bw1000 --tags
python -B benchmarks/pipeline.py show hygon_bw1000 moe
python -B benchmarks/pipeline.py prepare hygon_bw1000 moe ../M260-record
python -B ../M260-record/research/moe_bw1000/research_check.py --prefix m260
python -B benchmarks/pipeline.py stage hygon_bw1000 moe ../M260-B --baseline
python -B benchmarks/pipeline.py stage hygon_bw1000 moe ../M260-C
# 仅在试验新的 Gate/Down 访存策略时使用，不能与 --baseline 组合
python -B benchmarks/pipeline.py stage hygon_bw1000 moe ../M260-dev --develop
~~~

离线复算需要 NumPy。未改源码时，B、C 的 `receipt.json` 应指向同一实测提交 `857035f8`，C 还会列出映射文件。海光的两个方向均将 Git 元数据放在各自导出目录下的 `.stage-git/`，请保留整个目录。这样原版校验器能逐文件检查 `src/`。修改后要核对 C 的 `staged`、模型实际加载对象和图重放。按各自 GUIDE.md 先跑 16 道开发题，保留独立题组用于最终验收。

[写回策略开发](bw1000-m260-develop.md) 使用独立的开发导出。B 和普通 C 沿用实测装配器。开发导出在 C 上额外装入三个开发文件，允许新命名的访存策略在真机上生成自己的算子证明，不能复用其他候选的机器码。核对 `receipt.json` 的 `development` 和 `files`。所有海光导出保留同级的隐藏目录。

### 维护和恢复

- `check` 核对五算子、两类通用实现和五芯入口。`check --git` 同时核对固定依赖及迁移文件与原运行提交的差异。候选允许修改，差异列表用于代码审阅。尚未登记的 MoE 请继续原分支。
- 方向内的 `workspace` 优先于芯片级配置，运行提交必须来自这个方向的快照或已声明的依赖。海光 MoE 单独装配 M260，Attention 仍使用 S296。天垓的两个方向继续共用同一份配置。
- 天垓、摩尔、海光的版本适配由各芯片 JSON 里的 workspace 控制。每个映射目录的文件名逐一登记在 `workspace.files` 中，`check --git` 和候选 `stage` 校对 Git 提交，漏列、新增未登记、改名或删除都会报错。新增文件时更新清单和真实导入点。改名时还须修改加载器并验证实际命中，底座中原有文件不会自动删除。`develop_only` 按运行树路径列出只在 `--develop` 时覆盖的文件。没有映射的上游研究脚本仍从 Git 固定版本读取。若还需修改某个辅助文件，先将对应版本的源码迁入该目录，保留与原路径的映射，补正反测试。绝不从未登记的个人分支取运行时。
- 单独恢复原手册、历史证据或晋级脚本用 `python benchmarks/pipeline.py prepare hygon_bw1000 attention ../handoff`，它不会带入本地新改动。旧版 [replay.py](../benchmarks/replay.py) 保留给早期交接测试，P800 继续指向新版。
- 没有越过数值与整模验收的工作，默认不替换现有生产派发。4bit 独立排期和验证，不能套用此处 W8A8 的成绩。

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
2. 昇腾和天垓提供两种 MoE 切分及通信合同。新增候选先在个人目录复跑，稳定后独立 PR 提交运行代码和最小测试。
3. 海光 M260 按模块继续迁移，摩尔和昆仑收敛后按[旧分支迁移步骤](../CONTRIBUTING.md#旧分支怎样迁移)提交。先验旧结果可恢复，再验新代码真实接管。任一芯片可独立晋级。
4. 只有新旧入口已完成同场复验、旧版本已归档且没有活动分支继续依赖旧入口时，才单独提清理 PR。
