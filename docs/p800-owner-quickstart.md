# 昆仑芯 P800 接续开发手册

> **本页为原交接记录。** 在 `research/pv-quant-p800` 上复跑或修改混合 PV，请直接用[研究手册](../research/pv_p800/README.md)。下文的冻结成绩基于固定输出。冻结版在自然生成中出现 MoE 步长别名，不能作为正常质量基准。修复、未修复及同核浮点 PV 的对照见[研究报告](../research/pv_p800/REPORT.md)。本研究没有更新原冻结分支。

**开发从 `handoff/p800-kernels` 最新提交开个人分支。** 老标签仅供恢复历史成绩。已开工的成员先在个人分支保存改动，再合并上游交接分支。不要把旧工作目录里的预编译文件复制到新目录。单次 A/B 固定同一物理卡、同一请求和图配置，另一次实验可重新选空闲卡。先看下文“Attention 开发闭环”。

## 从哪个版本接手

Qwen3-30B-A3B-Instruct-2507 的 P800 阶段记录见 **`qwen3-30b-p800-handoff-20261211`**，`handoff/p800-kernels` 是交接分支。[基线索引](../baselines/qwen3_30b_w8a8.json)用于历史复现。阶段记录采用单张 P800、TP=1、并发 1、32,768 输入、128 输出、8,192 token Prefill chunk、128 token KV 页、关闭前缀缓存和固定 token 轨迹。vLLM 为 `FULL_DECODE_ONLY`，四个 Prefill 块在图外处理，每请求重放 127 次 Decode 图。

| 同卡整模 | Prefill | Decode | 整请求 | 相对官方 BF16 |
| --- | ---: | ---: | ---: | ---: |
| 官方 BF16 | 4.55175 s | 2.56710 s | 7.12189 s | 1.000× |
| 官方原生 W8A8 | 3.61935 s | 1.60105 s | 5.22336 s | 1.363× |
| 自研 W8A8 | **3.50516 s** | **1.40628 s** | **4.91402 s** | **1.449×** |

自研 Prefill 和 Decode 分别为 **1.299×** 和 **1.825×**。同卡 1.5× 的整请求时延预算为 4.74793 s，阶段版还差 166.1 ms。正式性能来自关闭 XProfiler 后的热测。新版入口的同卡复跑和尾块对拍见 [实机验证记录](../baselines/kunlun_p800/qwen3-30b-20261211/evidence/replay-contract-smoke-20261211.json)。 [单算子、环境与运行数据](../baselines/kunlun_p800/qwen3-30b-20261211/baseline.json) · [最新 Profiling 图](../baselines/kunlun_p800/qwen3-30b-20261211/evidence/p800-current-prefill-decode.png)

## 第一次上机

1. 从项目 leader 取得堡垒机权限、设备使用范围和共享目录。在本机终端沿用项目的 SSH 直连方式登录。宿主机、公共镜像和共享存储由 leader 管理。芯片负责人自行选空闲卡，在个人 Git 目录和个人容器中开发。
2. 宿主机上用 `xpu-smi` 确认空闲，用 `xpu-smi -q` 核对 PCI 地址和 UUID，从 `/sys/class/kunlun/xpu*/device` 找对应的 `/dev/xpuN`。启动器按 PCI 地址检查占用，只映射选中的设备节点和 `/dev/xpuctrl`，进容器后核对 UUID。
3. 直接克隆 P800 交接分支，再从中开个人分支。复跑命令会从当前 Git 源码组装个人目录，启动时复用已验证的官方镜像并只读挂载权重和 FlagTree overlay。

~~~bash
# 不通 GitHub 时将下一行的 URL 换为
# /data/flagos-qwen3-p800/handoff/qwen3-30b-p800-20261211/p800-attention-20261215.bundle
git clone --branch handoff/p800-kernels https://github.com/Dan1un1u/triton-tle-lowbit-ops.git
cd triton-tle-lowbit-ops
git switch -c backend/p800-prefill-first-week
git rev-parse HEAD

export P800_MODEL_DIR=/data/flagos-qwen3-p800/models
p800_shared=/data/flagos-qwen3-p800/handoff/qwen3-30b-p800-20261211
export P800_FLAGTREE_DIR="$p800_shared/flagtree"
export P800_TAIL_FIXTURES="$p800_shared/tail-fixtures"
export P800_DEVICE=/dev/xpuN
export P800_UUID=GPU-REPLACE_WITH_UUID
p800_run="$PWD/.artifacts/p800-week1"
~~~

镜像默认 ID、模型目录名、Python、vLLM 和 FlagTree 版本见[冻结记录](../baselines/kunlun_p800/qwen3-30b-20261211/baseline.json)。启动时校验镜像 ID、FlagTree 工具链、所选检查点配置及尾块输入。若服务器缺相应文件，由 leader 提供冻结记录对应的文件。个人改动提交到任务分支并用 PR 交付。复跑记录随 PR 带上 commit、卡号和 UUID、容器镜像、请求形状、逐轮结果和设备轨迹路径。

## 先复跑，再改代码

在宿主机的仓库根目录执行。同一轮的三路对照使用同一张空闲卡。开始另一轮时，可更新设备节点和 UUID 后使用新的个人目录。升级复跑脚本后，用新目录重新准备源码。官方两路各有一次预热和五轮热测。自研有一次预热，以及设备侧有界路由与上一版路由的九对交替热测。汇报采用自研候选的中位数。

~~~bash
bash benchmarks/kunlun_p800/replay.sh bf16 "$p800_run/bf16"
bash benchmarks/kunlun_p800/replay.sh w8a8 "$p800_run/w8a8"
p800_bf16_json="$p800_run/bf16/results/official-hot-bf16.json"
bash benchmarks/kunlun_p800/replay.sh custom "$p800_run/frozen" --bf16-json "$p800_bf16_json"
bash benchmarks/kunlun_p800/replay.sh profile "$p800_run/profile"
~~~

- 读各路 `results/*.json` 的 `completed`、图模式和三段时延。官方两路使用厂商模型和两个检查点，自研版使用项目 worker。核对四块共 192 次 INT8 QK、24K 和 32K 各 48 层的 K640 路径，以及每请求 127 次 Decode 图重放。九对自研结果核对有界路由、KV 写槽复用及 SRAM Norm，汇总写在 `device-route-verified-summary.json`。
- 传入本轮官方 BF16 的 `results/official-hot-bf16.json` 时，汇总从原始样本重算中位数，核对实际卡 UUID、固定 token 轨迹、请求和图配置，再计算加速比及距离 1.5× 的差值。省略 `--bf16-json` 时，汇总只给自研时延和配对差值。
- `replay-source.json` 记录 Git 提交和本次运行目录的源码来源。`profile-phases.json` 按四块 Prefill 与 Decode 切分，`traces/` 留原始设备轨迹。核对 `profile-phases.json` 和 `scope-phases.json` 的 `hardware_track`，其中的 PCI 地址应对应本轮所选卡。图内填阶段百分比。浅灰按轨迹内未记录到设备事件的时间统计。
- 在同一张卡上复跑冻结版和个人候选，每次用独立运行目录。复跑用测得的中位数和波动判断差异。用整模证明实际进入候选路径，再报告收益。

## Attention 开发闭环

**2026-12-15 真机交接验证。** 保持原符号重编后，144、191 两份输入的全量相对 L2 为 0.07149% 和 0.02761%。另在隔离副本构造未写分母的反例，检查拦截了 262,144 个未写值。整模用相同摘要的重编主核跑了两对路由样本，确认派发，正式性能仍按九对复跑。 [测试记录](validation/p800-attention-20261215.json) 保留此次从开发入口运行的实测值和加载证据，历史成绩仍按原始冻结表复现。

| 要改的内容 | 入口 |
| --- | --- |
| P800 特化 kernel 与原生代码 | [P800 后端](../src/lowbit_ops/backends/kunlun_p800/README.md)。32K 主核为 `native/p800_history_640_depth3.xpu`，8K／16K 用 `native/p800_critical_early_kv.xpu`。 |
| 叶子 kernel 的派发和模型接入 | [P800 worker](../src/lowbit_ops/integrations/vllm/kunlun_p800/) 确认 Prefill、Decode、缓存和回退。模型调用记入结果 JSON。 |
| 共用合同与独立参考 | [W8A8 配方](../recipes/qwen3_30b_a3b/w8a8.json) 列出 `lowbit_ops.ops` 的五个入口及 PyTorch 参考。移植影响公共合同或参考时和算子负责人对齐。 |
| 计时、采集、证据 | [复跑工具](../benchmarks/kunlun_p800/) 和 [冻结数据](../baselines/kunlun_p800/qwen3-30b-20261211/)。 |

冻结版直接用 Git 固定的 `.xpubin`。修改原生主核以后，在候选运行目录重新编译并保存二进制 SHA-256。下列命令把新编译的 K640 写到这个候选目录的 `long_variant/`，其余运行参数沿用冻结版。

~~~bash
bash benchmarks/kunlun_p800/replay.sh prepare "$p800_run/candidate"
bash benchmarks/kunlun_p800/build_native.sh "$p800_run/candidate" p800_history_640_depth3
bash benchmarks/kunlun_p800/tail.sh timing "$p800_run/candidate"
bash benchmarks/kunlun_p800/replay.sh custom "$p800_run/candidate" --bf16-json "$p800_bf16_json"
~~~

1. 先在未改的交接分支按上节跑 `frozen`。在个人分支修改 [K640 源文件](../src/lowbit_ops/backends/kunlun_p800/native/p800_history_640_depth3.xpu) 或其依赖头文件，保留原符号。每次改动都重新 `prepare` 到新目录，后续三步使用同一目录。不要在 `prepare` 生成的副本里改源码。
2. `tail.sh timing` 在同一设备上加载两份二进制。A 取自仓库冻结目录，B 取自个人运行目录的 `long_variant/p800_history_640_depth3.xpubin`。单测在两臂的精度检查前分别把分子、分母和峰值缓冲填入哨兵值。主核结束立即检查写入，再运行归一化和回退，填充与检查不计入时延。发现 `unwritten` 时先查二进制入口和覆盖范围，尤其不要在同一编译单元新增其它全局入口。两个句柄独立，`p800_history_640_depth3.json` 记录各自的 SHA-256、卡 UUID 及输入 144、191 的全量 PyTorch L2。未改代码重新编译可以得到相同摘要，这是 A/A。改动后摘要仍相同就先查编译产物。候选两份输出都必须满足 L2 < 1%。`--exact` 不替代 PyTorch 对拍。
3. 整模查看 `long_history_sha256` 和 `long_history_binaries`。24K、32K 各 48 层、每层两次长段调用，各应为 96 次，加载摘要须等于单测 B。Decode 图重放 127 次。`custom` 内部的 `stock/candidate` 对照切换的是专家路由，两者共用本次 K640。评估 Attention 要比较 `frozen` 与 `candidate` 两个不同目录的 `device-route-verified-summary.json` 中 `medians_s.candidate`，同卡看 Prefill、Decode 和整请求。
4. 若要分析候选整模，用独立新目录重复准备、编译、尾块对拍，然后执行 `replay.sh profile`。单独的 `tail.sh profile` 用的是冻结插桩核，仅用于诊断原版。

## 当前数值选择

投影用 INT8 权重和静态逐输出通道尺度，激活用动态逐 token／路由行尺度。定标采用 FP32、对称零点、最近偶数舍入及 `[-127,127]` 饱和。Add+RMSNorm 浮点计算，同时产生 BF16 残差和供投影用的 INT8 码及尺度。Gate/Up 以 BF16 交给浮点 SwiGLU，门控结果按 BF16 舍入后逐行编码为 INT8 + FP32 scale，接 W8A8 Down。

Q、K 在浮点 Norm 和 RoPE 后定标，V 从投影输出定标。页内 K/V 为 INT8，FP32 scale 按 token、KV 头保存，Prefill 和 Decode 共用。全四块均为 INT8 QK、FP32 在线 Softmax、FP16 PV 和 FP32 累加，输出 BF16。Prefill 保留按 tile 的稳定 BF16 PV 回退。独立 Softmax 另测 INT8 分数到 BF16 概率，整模把在线 Softmax 计入 Attention。对拍统一要求 PyTorch 同精度同实现全量相对 L2 **<1%**，记录普通及触发回退的压力样本。

## 首周目标

**先复现阶段版，再完成一轮 32K 尾块 Attention 的同卡优化闭环。** 当前四块 Attention 主核占 Prefill 50.3%，32K 尾块占该块 61.2%。优先从 K/V 读页与重排、片上交接和等待中挑一个在关键路径上的可验证点。固定 8K chunk、量化合同和 Decode 图配置。

| 必交项 | 验证与提交 |
| --- | --- |
| 8K chunk 图模式复跑 | 交同卡官方 BF16、原生 W8A8、自研 W8A8 三组逐轮时延、Prefill / Decode / 全请求中位数及实际派发。附几何配置、环境版本和冻结提交。 |
| Attention 尾块 Profiling | 固定 8K 新 query、32K 总 KV，使用首层和末层实机输入。拆 K/V 读页及准备、QK、在线 Softmax 和 P 重排、PV、等待和回退。核内角色计数按各自窗口汇报，端到端以设备时间线核对。 |
| 同卡 A/B | 冻结 A 和只改一处的 B 固定形状与输入，分别报操作数就绪边界及包含定标、布局、写页和回退的完整边界。记录普通与压力样本的 PyTorch L2、回退 tile、两档时延和整模三段结果。达到同卡官方浮点 **1.2×** 的 Attention 用例应复验保住。 |
| 优化目标 | **整请求配对中位数净省至少 30 ms**，Decode 持平于同场冻结版的波动范围。首周交验以上三项证据，后续整模继续对照 1.5×。 |

尾块内部可先用 K640 的角色时钟重放定位，再做同卡追踪。`tail-profile` 写出两个样本的角色阶段和等待，`tail-timing` 的 `*_main` 是主核时延，`*_finish` 从已准备的矩阵操作数和尺度开始，含保护检查、归一化和该样本固定回退计划的设备计算。完整边界另计 KV 写页、定标及由主机读取保护标记和建计划，按整模的回放条件复测。两条入口合起来能区分主核的变化与前后处理的变化。

~~~bash
bash benchmarks/kunlun_p800/tail.sh profile "$p800_run/tail-clock"
bash benchmarks/kunlun_p800/tail.sh timing "$p800_run/tail-control" --exact
~~~

开发候选按上面的“Attention 开发闭环”保留原符号。独立命名的变体只能单独探测，整模不会自动选用。正确性采集可以用 `PackedDecodeWorker.set_p800_compact_contexts` 的 `capture` 参数指定尾块调用序号。独立运行中采集实际码值、scale、BF16 输出和回退计划，交给 [PyTorch 参考](../benchmarks/kunlun_p800/harness/validate_live.py) 的 `compare_compact`。正式计时使用无采集的运行。

既有四 P 缓冲、合并 PV 栅栏及双发射的对照数和结果位于 [K640 回放](../baselines/kunlun_p800/qwen3-30b-20261211/evidence/k640-schedule.json)。
