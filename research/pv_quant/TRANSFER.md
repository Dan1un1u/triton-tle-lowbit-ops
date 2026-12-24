# 天垓 150 的 PV 量化迁移试验

本分支从 `research/pv-quant-t150` 的 `4e3b8b9` 分出。原版 [full_select](WINDOWS.md) 与交接冻结版 `frozen` 均作为对照。新增候选只在指定实验参数时启用。

## 复跑与口径

Qwen3-30B-A3B-Instruct-2507，单板双 die，TP=2，单请求 32768 输入、128 输出，分四块各 8192。vLLM 的 `FULL_DECODE_ONLY` 只在 Decode 重放图。每个 rank 每次请求重放 127 次。Prefill 用真实模型执行，没有捕获整段 Prefill 图。独立算子用设备图回放。

测速固定输出轨迹。自然生成检索另跑，禁用 token 强制替换。整请求直接统计墙钟中位数。各阶段中位数之和与整请求会有差异。浮点参照沿用 [原 8 轮官方 BF16 实测](WINDOWS.md)，本轮没有重新加载 BF16 测速。

原分支先复跑 8 轮，冻结 W8A8 为 4.31436 / 1.85120 / 6.17156 秒，`full_select` 为 3.90713 / 1.85349 / 5.77000 秒，依次为 Prefill、Decode、整请求。原存档 `full_select` 整请求为 5.76380 秒。首次三组同场 6 轮中，`full_select` 为 3.91148 / 1.85096 / 5.76838 秒，`full_dyn127` 为 3.79337 / 1.85154 / 5.65407 秒。

## 保持和改变了什么

Q、K、KV 页长 128、INT8 QK、FP32 指数与分母、原有因果掩码、FP16 边缘页、BF16 整模输出、Decode 均保持。FP16 保护范围沿用 select，包括 8K 的全部层、16K 的末 6 层、24K 和 32K 的第 45 层（从零编号）及其余层的保护页。比较仅改变 Prefill 的 V 和中间页概率编码。静态 V 先在回放里重建，不修改 Decode 页。

* A 用原始逐 token、逐 KV 头的动态 V。每行每页把未归一化权重乘对应 V 尺度，再按该页峰值编码为 0–255，使用 16 相位舍入与部分偏差补偿。INT8 点积实际接收减 128 的码值，需要加回 128 倍的 V 码和。
* B 以独立 benchmark 请求 32768 个投影后 V 的绝对最大值除以 127 标定。每个 rank、层、KV 头、通道一个尺度。P 直接按原指数编码，最终输出再乘 V 尺度。
* C 在 B 上从首块 8192 个 V 码计算逐通道均值，乘 15/16 后舍入到最近偶数。内页用减中心后截到 [-128,127] 的码，保护页用未截断的差值。归一化后加回中心再乘尺度。
* D 把 C 改为最近偶数舍入，仍用 0–255。E 改为 0–127，正码直接送 INT8 点积，省去主循环的偏置读取和补偿。E 与 D 均保留量化前的 FP32 分母。
* F 在 source 上按层合并两 rank 和各块的输出误差平方和，从 A–E 里选最小。47 个有内页实验的层全选 A，第 45 层沿用原浮点保护，所以没有重复跑和 A 完全相同的整模。
* G 即 `full_dyn127`，保留动态 V，只引入 E 的概率编码。当前准备阶段仍生成原有的 V 和缓冲，主循环不再读取。H 即 `full_mix127`，按 source 上逐层新增的误差平方和排序，在每个长度允许合并 L2 相对 A 增加至多 5%，尽量多切 G。这个 5% 是实验选层条件，和项目的 1% 实现门槛分别计算。三个长度分别切换 30、40、43 层。此规则在看过 G 的两个样本后提出，records 只能算交叉检查。

## 主核与数值诊断

真实 source 第 24 层、rank 0、8K 新查询加 32K 总 KV，图回放 4 轮预热后交替正反序测 12 轮。主核以已准备好的输入为起点，省略缓存写入、重排和回退发射。PyTorch 逐个核对 8192×16×128 个输出，同合同 L2 以参考输出为分母。

| 路线 | 主核 ms | 同合同 L2 | source 投影 V 偏差 | records 投影 V 偏差 |
|---|---:|---:|---:|---:|
| A 动态 V | 16.052 | 0.00361% | 0.649% | 0.581% |
| B 静态 V | 15.094 | 0.00323% | 5.585% | 4.635% |
| C 加中心 | 15.092 | 0.00336% | 5.606% | 4.657% |
| D 最近舍入 255 | 15.110 | 0.00356% | 5.607% | 4.659% |
| E 最近舍入 127 | 14.140 | 0.00342% | 5.611% | 4.662% |
| G 动态 V 加 127 | 14.879 | 0.00321% | 0.696% | 0.788% |
| H 分层混用 | 由 A/G 组成 | 按实际路径检查 | 0.679% | 0.698% |

最后两列用相同 INT8 Q/K 算出的 FP32 Softmax 乘量化前的 BF16 投影 V 作为共同参考，比较各算法在输出转 BF16 前的偏差。每条请求抽样 18 个查询位置、全部 16 个本地查询头、两个 rank，32K 共 47×2 组。先合并误差平方和与参考平方和，再开方。与前两列的单层实机全输出检查分开。16K、24K、32K 合计每条请求 272 组。合并值小于 1% 不代表每层都小于 1%。records 尾块有 20/94 组 G 的投影 V 偏差超过 1%，A 为 4/94，H 为 18/94。

单独固定 FP32 P，仅改变 V，records 尾块的偏差由动态的 0.578% 增至静态的 4.635%。合并 benchmark 和 source 标定为 2.268%，仅用当前请求首块标定为 1.697%。即使用整条目标请求的最大值，消除饱和后也有 1.771% 偏差。这一项仅用于诊断，不能用于在线推理。扩大标定范围解决部分截断问题，同时使通道内多个 token 共用较粗的量化步长。这里的证据限于本次标定法和样本。

独立算子用同一组合成输入按 48 层实际派发顺序回放，含本块定标、写页、准备、保护检查和输出。厂商 ixFormer FP16 为 25.712 ms，冻结版为 20.707 ms，A 为 17.679 ms，G 为 16.497 ms。G 各种窗口同合同 L2 最大 0.00534%，相对同一份低比特 QKV 的 FP32 算法最大偏差 1.423%，A 对应为 0.875%。压力输入触发预期回退时与冻结输出逐元素相同。不能据此推断所有真实输入的算法偏差都达标。

## 四组轮换测试

单板双 die，同引擎，每版 8 次，Williams 顺序轮换。每组四次执行中各版各运行一次。两 rank 均检查了实际层名、物理路径、每块 48 次调用及图重放，未发生保护重算。

| 版本 | Prefill 秒 | Decode 秒 | 整请求秒 | 对历史官方 BF16 |
|---|---:|---:|---:|---:|
| 官方 BF16 存档 | 5.87164 | 2.90958 | 8.78931 | 1.000× |
| 冻结 W8A8 | 4.31797 | 1.85629 | 6.18123 | 1.422× |
| A full_select | 3.91241 | 1.85109 | 5.77048 | 1.523× |
| G full_dyn127 | 3.79317 | 1.84853 | 5.64967 | 1.556× |
| H full_mix127 | 3.80983 | 1.83983 | 5.65969 | 1.553× |

相对 A，G 在 8 组里每组整请求快 104.8–139.8 ms，H 快 83.1–135.0 ms。两版都未改 Decode，各组 Decode 差值有正有负。G 的整请求中位数比 5.49 秒目标多 160 ms，Prefill 比 3.70 秒目标多 93 ms，尾块比 16 ms 目标多 0.497 ms。继续保留 A 为研究基线，G 和 H 保持显式开关。

## 自然生成检索

24 条三方配对的 32K 合成检索，每条 8 个六位数，贪心生成，不强制 token，不计时。沿用原套件前 24 条。H 尚未运行检索。

| 版本 | 完全正确 | 逐位置正确 |
|---|---:|---:|
| 冻结 W8A8 | 16/24 | 176/192 |
| A | 14/24 | 172/192 |
| G | 15/24 | 168/192 |

G 与 A 对比，21 条位置得分不变，2 条分别多答对 1 个，另 1 条少答对 6 个。用例 6（零起始）里，G 输出 7 个可解析的六位数，6 个在目标集合中，按位置只对了 1 个，A 为 7 个。整题和逐位置指标方向不同。样本数量有限，不能证明 G 与冻结 W8A8 等效，也不能替代原 216 条检索。此处的冻结 W8A8 是天垓已交接的自研配置，未额外启动第三方原生 W8A8 引擎。

## 如何复跑

在本分支的 `research/pv_quant` 目录执行。沿用 [天垓环境说明](ONLINE_PV.md) 的镜像和模型。为 `FLAGOS_T150_DEVICES` 选择同一块空闲板的两个相邻 die，为 `PV_DIE` 选择空闲 die。使用包含冻结提交的 Git 仓库。脚本会检查是否空闲，避免抢占。

```bash
export PV_REPO=$(git rev-parse --show-toplevel)
bash replay_online.sh boundary select,windowbf
bash replay_online.sh model frozen,full_select 8
bash replay_online.sh boundary select,dyn127
bash replay_online.sh model frozen,full_select,full_dyn127 6
PV_WILLIAMS=1 bash replay_online.sh model frozen,full_select,full_dyn127,full_mix127 8
bash replay_online.sh recall frozen,full_select,full_dyn127
```

原始数据仅在服务器内保存。在单独的实验目录复制本目录的脚本后执行下列步骤。使用 `orbit_capture.sh` 打印的三个 DATA_DIR，依次赋给 `BENCHMARK`、`SOURCE`、`RECORDS`。使用任一 boundary 的 RUN_DIR 下的 frozen 子目录作为 `PV_SOURCE`。采集时额外复制投影 V，采集时间不计入性能结果。

```bash
bash orbit_capture.sh benchmark source records
export PV_CAL="$BENCHMARK" PV_SOURCE="$BOUNDARY_RUN_DIR/frozen"
PV_INPUTS="$SOURCE" bash transfer.sh screen 32768 24576 16384 > source.jsonl
PV_INPUTS="$RECORDS" bash transfer.sh screen 32768 24576 16384 > records.jsonl
python3 transfer_summary.py source.jsonl records.jsonl
PV_INPUTS="$SOURCE" bash transfer.sh core 32768 0 24
PV_INPUTS="$RECORDS" PV_CAL2="$SOURCE" bash transfer.sh calibration
python3 -B -m unittest test_online test_transfer
```

[结果数据](transfer_results.json) 内的 `screen.percent` 每项依次为投影 V 偏差、相对同一路线解码 V 的理想 PV 偏差、单独 V 编码偏差，单位为百分数。`core.contract`、`boundary.metrics.impl` 和 `vs_fp32` 用比值。模型的 `rows` 按组保留每轮 Prefill、Decode、整请求秒数。检索 `rows` 为用例号、按位置正确的数字个数、整题是否全对。未保存权重、原始激活或生成文本。
