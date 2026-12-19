# 天垓 150 上的分页 Attention 混合精度 PV

本文记录第一阶段。后续在 `full_wide45` 上挑选少数敏感层扩大浮点窗口。交接复跑请先读 [第二阶段结果和命令](WINDOWS.md)。

## 第一阶段的选择

**第一阶段首选 `full_wide45`。** 它在 32K 尾块保留约 95.52% 的 INT8 PV 矩阵块，8K 到 32K 全部 Prefill 加权后为 87.00%。权重、K/V 缓存、INT8 QK 和 Decode 均沿用冻结版。覆盖率按实际执行形状 Q512 × K128 计算，包含因果末页，不代表执行时间占比。原交接分支和默认派发保持不变。

| 对照 | 8K 总 KV | 16K 总 KV | 24K 和 32K 总 KV |
|---|---|---|---|
| `frozen` | 冻结短块 | 冻结短块 | 冻结 BF16 PV |
| `full_guarded` | 浮点预取 | 浮点预取 | 带预取的 BF16 PV |
| `full_edges` | 浮点预取 | 浮点预取 | 首尾 FP16、中间 BF16 |
| `full_pilot` | 浮点预取 | 浮点预取 | 48 层均用首尾 FP16、中间 INT8 |
| `full_wide` | 浮点预取 | 0–41 层启用 INT8 内页，余下 6 层浮点 | 同 `full_pilot` |
| `full_wide45` | 浮点预取 | 同 `full_wide` | 同 `full_pilot`，仅第 45 层全程在线 FP16 PV |

层号从 0 开始。每个分块始终有 8,192 个新 query。左至右指分块结束时可见的 KV 总长。此前已有的归档输入和源码输入表明，第 45 层是长块新增平方误差最大的层，所以沿用了研究分支的单层保护。该决定固定在派发表里，没有按待测输出动态选层。在第 45 层的 32K 对照里，冻结版误差为 0.17792%，快版为 0.21279%，保护后为 0.16504%。

### 同板整模对照

Qwen3-30B-A3B-Instruct-2507，单板双 die 0、1，TP=2，单请求 32K 输入、128 输出，vLLM 图模式。下表为 `model:controlled` 每种配置 10 轮交替测试的中位数。BF16 为同板另载权重的 8 轮中位数 `model:bf16_paired`。加速比均以该官方 BF16 为分子。

| 路径 | Prefill | Decode | 整请求 | Prefill 加速 | Decode 加速 | 整请求加速 | 整请求 ≥1.5× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方 BF16 | 5.872 s | 2.910 s | 8.789 s | 1.000× | 1.000× | 1.000× | — |
| 冻结 W8A8 | 4.311 s | 1.851 s | 6.171 s | 1.362× | 1.572× | 1.424× | 0/10 |
| 浮点预取 | 4.175 s | 1.855 s | 6.038 s | 1.406× | 1.568× | 1.456× | 0/10 |
| 首尾 FP16、中间 BF16 | 4.179 s | 1.869 s | 6.057 s | 1.405× | 1.557× | 1.451× | 0/10 |
| 仅长块量化 `pilot` | 3.977 s | 1.888 s | 5.867 s | 1.476× | 1.541× | 1.498× | 5/10 |
| 快版 `wide` | 3.892 s | 1.894 s | 5.793 s | 1.509× | 1.536× | 1.517× | 10/10 |
| 单层保护 `wide45` | **3.898 s** | **1.897 s** | **5.802 s** | **1.506×** | **1.534×** | **1.515×** | **10/10** |

配对比较以相同轮次的两次请求时延相减后取中位数。冻结版到 `wide45` 的 Prefill 节省 **414.06 ms**，整请求节省 **390.99 ms**。同样的页保护下，从 `edges` 到 `pilot` 单独引入长块 INT8 内页及其配套流水，Prefill 省 **201.33 ms**，10 轮范围 196.15–209.63 ms。从 `pilot` 扩大到 `wide` 再省 **86.02 ms**。保护第 45 层多用 **5.76 ms**。各组配对中位数不可直接相加。启用混合核前后的预取和调度也有贡献，整模相对官方的全部提速中还包含原有 W8A8 的贡献。

上一批 `model:final` 的 `pilot`、`wide` 整请求分别为 1.507×、1.530×。这批 Decode 变化更明显。没有修改 Decode 的内核或量化合同，仍须报告测得的差异。下面另列固定顺序之外的复测。

**第二组按位置均衡的 12 轮复测。** 四个版本在每个执行位置各出现三次，仍使用原来固定的 BF16 时延作为加速比的分子。单板双 die、图设置和请求均未改变。

| 路径 | Prefill | Decode | 整请求 | Prefill 加速 | Decode 加速 | 整请求加速 |
|---|---:|---:|---:|---:|---:|---:|
| 冻结 W8A8 | 4.317 s | 1.844 s | 6.168 s | 1.360× | 1.578× | 1.425× |
| 仅长块量化 | 3.978 s | 1.844 s | 5.829 s | 1.476× | 1.578× | 1.508× |
| 快版 | 3.892 s | 1.844 s | 5.743 s | 1.509× | 1.578× | 1.530× |
| 单层保护 | **3.899 s** | **1.843 s** | **5.750 s** | **1.506×** | **1.578×** | **1.529×** |

折中版的 Prefill 和整请求在两组共 22 次测试中都超过原 BF16 中位数的 1.5×。第二组整请求比冻结 W8A8 快 1.073×，配对中位数节省 418.33 ms。相比快版只多 6.07 ms。Decode 对冻结版的配对中位差仅 0.15 ms，第一组测得的变化未稳定复现，不能把所有波动都归因于出场顺序。分轮数据见 `model:balanced`。各次运行均核对物理路径与两个 rank。两批中 INT8 内页主核的二进制摘要一致，部分在线 FP16 核摘要有差异，但寄存器数量及溢出计数相同。没有假定所有编译结果逐字节一致。

第二组后同板重载官方 BF16 又测 8 轮。Prefill 为 5.862 s、Decode 为 2.893 s、整请求为 8.766 s。把这个更快的浮点时延除以候选时延，`wide45` 在 22 轮中的最低 Prefill 加速仍为 1.503×，最低整请求加速为 1.506×。表内仍用预先固定的 8.789 s 基线。

### 完整单算子和误差

最终单算子记录为 `boundary:combined`。在 die 2 比较同一组 FP16 起点、历史页已就绪的合成输入。从投影后定标和写当前页开始，直至 Attention 输出。每条路径按 48 层的派发顺序重放，7 次各取每层平均后报告中位数。

| 8K 新 query，32K 总 KV | 每次时延 | 相对厂商 FP16 | 相对冻结 W8A8 |
|---|---:|---:|---:|
| 厂商 ixFormer FP16 | 25.712 ms | 1.000× | — |
| 冻结 BF16 PV | 20.703 ms | 1.242× | 1.000× |
| 首尾 FP16、中间 BF16 | 20.056 ms | 1.282× | 1.032× |
| 快版 | 17.548 ms | 1.465× | 1.180× |
| 第 45 层保护 | **17.637 ms** | **1.458×** | **1.174×** |

早期的 INT8 PV 快版（交接仓库 `docs/tiangai150-qwen3-validation.md` 第 1121–1127 行） 曾测得 14.542 ms。它使用页级 K 和逐 KV head V，压力输入的 6 条抽样行相对相同页级 K 的 FP16 PV 偏差为 95.43%。本轮沿用冻结的逐 token、逐头 K/V，比较对象是已交接的 BF16 PV。17.637 ms 没有超过早期速度纪录，两个实验的精度样本、参考和定标规则也不同。

`boundary:paired` 在同一 die 复测快版为 17.548 ms。另有早期 die 6 记录 `boundary:relay`，重复间时延波动明显，保留原记录，不用于加速比。真实 QKV 的回放 `replay:relay` 单独包含布局准备和保护，不包含本次量化和写页，32K 冻结路径约 20.50 ms、快版约 17.29 ms。两种计时边界不能拼接。

对 4 条不同输入，分别采集冻结模型的全部量化 Q/K/V，再逐层回放。每个上下文有 4 条 × 2 个 rank × 48 层，共 384 份，每份完整比较 8192 × 16 × 128 个输出值。FP32 对照固定 QKV 的 INT8 码和尺度，衡量改变 PV 带来的效果。下表使用合并平方误差。正值是误差增加。

| 总 KV | 冻结版对 FP32 | `wide` 对 FP32 | `wide45` 对 FP32 | `wide45` 相对冻结版变化 | `wide45` 同合同 PyTorch 最大 L2 |
|---|---:|---:|---:|---:|---:|
| 8K | 0.16604% | 0.16604% | 0.16604% | 逐位一致 | 0.00769% |
| 16K | 0.16615% | 0.17459% | 0.17459% | +5.08% | 0.00794% |
| 24K | 0.21192% | 0.18810% | 0.18151% | −14.35% | 0.00882% |
| 32K | 0.21223% | 0.18495% | 0.17967% | −15.34% | 0.01153% |
| 全部 1,536 份 | 0.19056% | 0.17869% | **0.17560%** | **−7.85%** | **0.01153%** |

`wide45` 在 32K 尾块有 322/384 份更接近参考。全体中 639 份更准、432 份相同、465 份更差。合并指标会给高能量层更大权重。单份最大跨合同误差为 0.30023%，高于冻结版的 0.27455%。若要求 16K 逐位保持原输出，可用 `pilot`，但其整请求中位数曾低于 1.5×。

为检查是否由最后一层主导，另按层与 rank 等权统计。32K 的逐份平均从 0.22037% 降到 0.18881%，中位数从 0.22119% 降到 0.18026%。第 47 层占该块参考输出平方和的 39.44%。移除这一层再计算合并误差，仍下降 9.87%。四块混合后的逐份平均由 0.19342% 降到 0.18378%，中位数则从 0.16982% 升到 0.17545%。因此长块结论更明确，四块的不同统计口径需并列阅读。见 `distribution_audit.wide45`。

另用独立的 `transit` 输入走整模，每个候选在自己产生的激活上检查全部 4 × 2 × 48 份输出。`pilot`、`wide` 和 `wide45` 共 1,152 个完整输出摘要均匹配独立回放。`wide45` 的同合同全量最大 L2 为 0.01067%。再以另写的 CPU PyTorch 实现每份抽查 18 个 query 位置，`wide45` 最大 L2 为 0.02311%。CPU 还直接用 FP64 Softmax 和 FP64 PV 交叉核对趋势，32K 抽样合并误差从模拟冻结算术的 0.21047% 降到 0.17365%。

### 为什么能快，精度又是哪里来的

对同一组 32K 尾块做逐项替换。下表是 384 份固定输入、BF16 输出相对 FP32 参考的合并 L2。仅变更表中所列的数据表示和舍入，其余 QK、分母与归一化不变。证据在 `ablate:archive/records/sql/source`。

| 数学对照 | 合并相对 L2 |
|---|---:|
| 仅将理想结果写成 BF16 | 0.16547% |
| P 和 V 都用 BF16 | 0.21224% |
| 首尾页改用缩放 FP16，内页仍为 BF16 | 0.16782% |
| 保持保护页，内页改为最近舍入 INT8 | 0.30510% |
| 内页改用 16 档交错舍入 | 0.18682% |
| 再加入预计算的列偏移补偿 | 0.18495% |

浮点保护降低了首尾页的舍入误差。交错舍入和补偿减少了普通 INT8 量化造成的损失。与同样保护首尾页、内部仍做 BF16 的对照相比，INT8 内页仍然增加了误差。**组合使用这两项改动后，速度和合并精度才都超过冻结版。** 随机合成 FP16 输入上，常用内页配置相对 FP32 的误差为 0.875%，冻结版为 0.229%，说明这种精度改善依赖分布。单算子同合同 PyTorch 比较仍通过。

### 模型输出的额外检查

固定轨迹的测速结果不能证明模型回答正确。这里另做三种检查，各表互相独立。

1. 8 条独立合成长请求，重放相同的 BF16 贪心前缀，共 1,024 步。冻结 W8A8 的平均 KL 为 0.015183，`wide45` 为 0.013713，总变差距离从 0.030604 降到 0.029455。与官方 BF16 的首选一致数从 997 降到 996。8 条中 6 条的 KL 减小。
2. 在同一板的两个 die 上，用 24 个互不重叠的 CPython 3.12.11 标准库片段检验 3,072 个真实后续 token。表中的首选命中比较真实下一个 token。KL 则比较相同前缀下 BF16 与候选的完整输出分布。概率只用于诊断，未用于修改任何层的派发规则。
3. 另有 24 条独立生成的 32K 检索任务。每条给出 8 个待检索的记录号，每 4K 取一个目标，要求按指定顺序输出 8 个六位数。模型自由贪心生成，不替换 token。最后两列合计 192 个数值、24 条完整请求。

| 路径 | 源码困惑度 | 真实 token 命中 | 对 BF16 的 KL | 检索顺序正确 | 8 个数全部正确 |
|---|---:|---:|---:|---:|---:|
| 官方 BF16 | 1.87692 | 2607/3072 | 0.000000 | 182/192 | 17/24 |
| 冻结 W8A8 | 1.89079 | 2593/3072 | 0.011593 | 176/192 | 16/24 |
| 仅长块量化 | 1.87804 | 2595/3072 | 0.011179 | 174/192 | 15/24 |
| 快版 | 1.89030 | 2597/3072 | 0.011509 | 173/192 | 15/24 |
| 第 45 层保护 | 1.88864 | 2600/3072 | 0.011491 | 173/192 | 15/24 |

对 24 条源码分别配对，以请求为单位重采样 5,000 次。折中版相对冻结版的每 token 平均 NLL 差值的 95% 区间为 [-0.005448, +0.002956]。官方 BF16 同输入另载后与第一次的首选一致数为 3,048/3,072。两次 BF16 在 CPU 复算的平均 KL 为 0.001249。冻结 W8A8 复跑有 24/24 条检索的全部生成 token 一致。

首轮检索中，折中版比冻结版少命中 3 项。24 条中有 20 条命中数相同、3 条减少、1 条增加。按请求重采样，顺序正确率变化的 95% 区间为 −4.17 到 +0.52 个百分点。

### 追加 96 条独立检索

保留同样的随机生成方法、记录格式、每 4K 一个目标和评分规则。先固定两条 W8A8 路径，测试后不调整层、阈值或窗口。使用新种子编号 24–119，分成三批，各 32 条。三批分别在单板双 die 0/1、6/7、14/15 上运行。每条请求的三个版本同板，新增请求不参与性能统计。所有 120 条输入的 token 摘要均不同。

| 路径 | 独立 96 条顺序命中 | 忽略顺序 | 8 项全对 | 含首批 120 条顺序命中 |
|---|---:|---:|---:|---:|
| 官方 BF16 | 652/768（84.90%） | 653/768 | 61/96 | 834/960 |
| 冻结 W8A8 | 650/768（84.64%） | 658/768 | 59/96 | 826/960 |
| 第 45 层保护 | 636/768（82.81%） | 643/768 | 53/96 | 809/960 |

独立集相对冻结 W8A8为 -1.82 个百分点。以 96 条请求为单位做 5,000 次配对重采样，95% 区间为 [-5.47, +1.43] 个百分点。7 条命中数增加、12 条减少、77 条相同。

独立集相对官方 BF16为 -2.08 个百分点。以 96 条请求为单位做 5,000 次配对重采样，95% 区间为 [-5.86, +1.30] 个百分点。9 条命中数增加、16 条减少、71 条相同。

这些小样本用于暴露风险。检索按记录顺序和六位数字同时判定，不符合格式仍计为错误。不能据此直接认定标准长序列任务得分提高。

### 安全性检查和适用范围

- `layout:relay` 检查 72 组样本的三种物理地址安排，包括把首个或末个逻辑页放到物理页 257，输出逐位一致。`causal:relay` 在两处扰动未来 token，144 次检查均未改变前缀输出，同时都实际影响了后面的输出。
- `range:long` 和 `range:mid` 合计 12 组极端分数试验。只触发预期的两个查询块重算，缺失页面时 256 个查询块全部走重算，恢复正常数据后结果恢复。折中版另取自身的整模输入，在 8 组样本上重复三种布局和两种因果扰动，再在 6 组样本上做异常检查，全部通过。完整单算子另有强制重算检查。实际模型测速未触发重算。
- 上述专项压力测试针对底层实现，具体层和配置由各 JSON 记录给出。没有据此声称覆盖任意模型、任意页长和任意输入分布。本批仍是 W8A8 研究结果，未验证 4 bit 模型、标准长序列任务得分或五芯最终验收。

## 这次具体改了哪些计算

模型为 Qwen3-30B-A3B-Instruct-2507。W8A8 权重、QKV 投影、逐 token 逐头的 INT8 Q/K/V 与 FP32 尺度、物理页表、MoE 和 Decode 保持交接版约定。单板双 die，TP=2。每个 rank 每层处理 8,192 个新 token、16 个查询头、2 个 KV 头、头维 128，页长 128。

1. 本地 Q 的码按 `[2,8192,8,128]` 分组。K/V 码的逻辑视图均为 `[物理页,128,2,128]`。生产 V 使用转置存储，页内步长为 `(1,16384,128)`。K 和 V 的尺度都按 `[物理页,128,2]` 读取。暂存阶段把逻辑页排成连续块，V 每页每头为 `[通道,token]`，同时生成页偏置和保护页用的 FP16 V。为了能在同一段调用里重算，还暂存 BF16 V。缓存本身未复制成第二套持久化 KV。
2. 每个线程块处理同一 KV 头的 64 个 token × 8 个查询头。QK 采用 INT8×INT8 → INT32，乘 Q/K 尺度、注意力缩放和 `log2(e)` 后在 FP32 上计算 `w = exp2(s)`。仅最后一个可见页需要因果遮罩。每行分母始终累加原始浮点权重。主路径没有逐页更新 running max，遇到极值时由冻结在线核重算。
3. 首 2 页和最新若干页走 FP16 PV。窗口随每个查询块的因果末页移动，包含该末页，重叠时只算一次。每行每页取 `f = max(sum(w), 1e-30)/1024`，将 `w/f` 与还原的 V 转成 FP16 做 PV，乘回 f 后累加。层号从 0 开始，混合路径上，0–41 层保留末 2 页，42–47 层保留末 16 页。`wide45` 另外让后两块的第 45 层完整执行在线 FP16 PV。页数用 128 token 为单位。
4. 其他页把 V 的逐 token 尺度并入 P。对同一行同一页，定义 `t_j=w_j*sV_j`、`a=max(max(t),1e-30)/255`、`d_j=16*((5*j)%16)+8`。整数码为 `u_j=floor(roundEven(256*t_j/a+d_j)/256)`。页内各列循环使用 16 个阈值，同一小概率附近的尾部值会落在不同的舍入区间。硬件通过一次 FMA 和取第 2 字节生成有符号码 `u_j-128`。零权重的码恒为 0。
5. 内页执行 `INT8(u−128) @ INT8(V码)`。INT32 初始累加值为 `128*sum(V码) − roundEven(sum((d−128)*V码)/1024)`。前项精确补回零点，后项抵消四分之一的确定性列偏移，属于经验修正。两项合并后在页准备时计算一次。每页结果乘 a 加入 FP32 分子，末尾除以浮点分母。整模输出为 BF16 `[8192,16,128]`，独立 FP16 输入基准输出为 FP16。全程没有写出 8192×32768 的概率矩阵。
6. 天垓的双缓冲实现复用 64 KiB 片上共享空间，两个槽位各放 16 KiB 的 K 和 16 KiB 的 V。线程束内交换恢复尺度，不另起 kernel。优化版在原来交换尺度的位置使用 ALU 屏障，页交替时仍保留等待和线程块同步。调度只作用于这些 Triton kernel 的局部 LLVM IR，依赖固定镜像的指令形式和寄存器布局。模板不匹配时中止运行，不改系统编译器。

### 保护和适用范围

稳定性保护分两层。页缺失、数值范围检查失败时整批重算。正常情况下检查每个查询块的浮点分母，某行超出安全区间就只重算对应查询块。重算使用带 running max 的原浮点 PV，成本计入计时。`fast` 是提前预取的在线 FP16 路径，沿用短块的数值规则。

该实现依赖天垓 BI-V150、页长 128、完整 8K 查询块、16 个本地查询头和 2 个本地 KV 头。脚本仅接管这条固定形状的 Prefill 路径。暂未验证并发请求、不同分块、其他模型或在其他芯片上复用本调度。所有层的策略在启动前固定，推理时不读取参考输出。

## 三种精度读法

- 同合同实现误差比较实际输出和独立 PyTorch 参考。参考从采集的码及尺度重建 PV，使用相同保护页、舍入和补偿规则。逐份要求相对 L2 小于 1%。完整单算子还会从原始投影输入单独验证量化及页布局。
- PV 数值误差固定真实 Q/K/V 码和尺度，用 FP32 权重、V 还原、PV 和归一化作为高精度参考。候选与冻结版均按实际 BF16 输出比较。汇总用 `sqrt(Σ误差平方/Σ参考平方)`。高能量层的影响更大，另报逐份变好数和单份最大误差。该指标不覆盖 Q/K/V 自身的量化误差。
- 整模分布比较在相同输入和前缀计算 `KL(BF16 || 候选)`、总变差距离与 Top-1 一致数。固定输出的计时轮次不能用于判断答案质量。独立质量轮次单独收集模型采样前的 logits，两个 rank 都要一致。续写测试使用已知的后续 token，另算每 token 负对数似然和困惑度。这些是局部诊断，无法替代任务书规定的长序列任务得分。

## 计时边界

| 测试 | 计入 | 限制 |
|---|---|---|
| 厂商 FP16 与自研单算子 | 投影后输入、Q 定标、当前块 KV 写页、布局整理、读取历史、Attention、保护和输出 | 同一组合成输入，按 48 层真实策略顺序重放图。7 个循环分别除以 48 后取中位数。历史页已建好 |
| 实机逐层回放 | 已有 Q/K/V 码与页表开始，包含暂存、偏置、保护和输出 | 不含投影后定标和本块写页。每个上下文 48 层 × 2 个 rank，按层与 rank 平均每份计时中位数 |
| 整模 | 32,768 输入、128 输出，4 个 8,192-token 分块，包含实际前后处理和 Decode | vLLM 0.24.0 的 `FULL_DECODE_ONLY`。每 rank 重放 127 次 Decode 图，Prefill 分块未录入该图。整请求独立取中位数，不把分项中位数直接相加 |

官方 BF16 走交接版 `bf16-prefill`。冻结 W8A8 和候选在同一引擎按轮次正反顺序交替请求，额外的平衡复测使用四种顺序轮换。BF16 需要另加载权重，在同板单独测。每次请求核对两个 rank 的实际层名、执行计数、生成代码标识和回退计数。早期探索日志只含计数，最终整模使用同时核对层名的版本。


## 在同一环境复跑

需要天垓交接服务器的镜像、驱动、模型、overlay 和包含冻结提交的 Git 仓库。冻结提交为 `3a9fe8294e7a8cf4093a332083e8f65a12136090`。脚本只在私有临时目录导出该提交和应用测试补丁。每次启动都检查卡是否空闲，运行前根据 `ixsmi` 选择一对空闲 die。保持一组对照在同一物理板上。

进入研究分支的 `research/pv_quant`。如果只复制了实验文件，把 `PV_REPO` 指向已有冻结提交的本地仓库。CPU 复核脚本需要可访问同一批激活的 PyTorch，既可用服务器 Python，也可在镜像里仅挂载数据目录和脚本并隐藏 GPU。以下示例在 Bash 执行。

```bash
export FLAGOS_T150_ROOT=/data1/flagos-qwen3-tiangai150
export PV_REPO="$(git rev-parse --show-toplevel)"
export FLAGOS_T150_DEVICES=0,1
export PV_DIE=2

# 先跑整模。固定轨迹只用于测速，两种 W8A8 及对照同引擎交替。
bash replay_online.sh bf16 8
bash replay_online.sh model frozen,full_guarded,full_edges,full_pilot,full_wide,full_wide45 10
PV_WILLIAMS=1 bash replay_online.sh model frozen,full_pilot,full_wide,full_wide45 12
bash replay_online.sh bf16 8

# 单算子厂商 FP16 对照独立生成输入，包含写页与保护。
bash replay_online.sh boundary pilot,wide,wide45,edges

# 一次采集所有 4 个上下文。选择 benchmark、records、sql 或 source。
bash replay_online.sh capture benchmark
```

每次采集会打印 `DATA_DIR`。完整输入包含所有层的 Q/K/V、尺度和抽样输出，保存在服务器上。把 `PV_INPUTS` 设置为刚才的绝对路径后执行以下命令。`capture benchmark` 生成的是 archive 组。若使用早期分开采集的目录，请分别给 `first`、`mid` 和 `all` 设置对应目录，三者依次覆盖 8K、16K、24K 加 32K。

```bash
export PV_INPUTS=/absolute/path/to/capture
bash replay_online.sh time long,pilot,edges,wide
bash replay_online.sh verify pilot
bash replay_online.sh verify wide
bash replay_online.sh verify wide45
bash replay_online.sh ablate
bash replay_online.sh layout pilot
bash replay_online.sh causal pilot
bash replay_online.sh range pilot
```

输出分布比较与测速分开。先记录官方 BF16 概率和轨迹，再用同一套输入重放。参数 4 对应四组开发输入，8 对应另一组八条合成长请求，24 对应镜像内 Python 3.12.11 标准库中互不重叠的代码续写片段。最后一组强制输入原文后续 128 个 token，其余两组强制输入 BF16 的逐步贪心输出。两侧输入和输出 token 的摘要都要一致。

```bash
bash replay_online.sh teacher 8
export PV_TEACHER_DIR=/absolute/path/from/teacher/DATA_DIR
PV_LIVE_ARMS=full_pilot,full_wide bash replay_online.sh diagnostic frozen,full_edges,full_pilot,full_pilot45,full_wide,full_reach,full_mid,repeat 8
# 对每条路径第一次真实调用的输入回放，核对完整输出散列。
PV_INPUTS=/absolute/path/from/diagnostic/DATA_DIR/pilot bash replay_online.sh verify pilot
PV_INPUTS=/absolute/path/from/diagnostic/DATA_DIR/wide bash replay_online.sh verify wide
# 额外的 45 层对照只在诊断期间另存激活。
PV_LIVE_ARMS=full_wide45 bash replay_online.sh diagnostic frozen,full_pilot,full_wide,full_wide45,repeat 8
export PV_INPUTS=/absolute/path/from/second/diagnostic/DATA_DIR/wide45
bash replay_online.sh verify wide45
bash replay_online.sh layout wide45
bash replay_online.sh causal wide45
bash replay_online.sh range wide45
python3 cpu_spot.py "$PV_INPUTS" wide45
unset PV_TEACHER_DIR

bash replay_online.sh teacher 24
export PV_TEACHER_DIR=/absolute/path/from/teacher24/DATA_DIR
bash replay_online.sh diagnostic frozen,full_edges,full_pilot,full_pilot45,full_wide,full_reach,repeat 24
bash replay_online.sh diagnostic frozen,full_pilot,full_wide,full_wide45,repeat 24
# 下面的 CPU 核验仅在有 PyTorch 并能读取 teacher 目录的环境中执行。
python3 check_continuations.py "$PV_TEACHER_DIR"
unset PV_TEACHER_DIR
```

自然检索独立运行。将 24 个不同的 32K 合成表格分别交给官方和 W8A8 的候选生成答案，输入、目标数值和位置按条逐一核对。各层使用相同的计数和保护检查。推理按贪心选择直到 128 个 token，评分仅取第一个结束标记之前的部分。下面两条命令需使用同一块空闲板。

```bash
bash replay_online.sh recall-bf16
bash replay_online.sh recall frozen,full_pilot,full_wide,full_wide45,repeat

# 独立 96 条，分三批。每批两个命令均在同一物理板上运行。
for group in 1 2 3; do
    PV_RECALL_SUITE=$group bash replay_online.sh recall frozen,full_wide45
    PV_RECALL_SUITE=$group bash replay_online.sh recall-bf16
done
```

启用 `PV_LIVE_ARMS` 会在服务器的诊断目录为每个方案额外写入约 11 GiB 的激活。正式计时禁止开启。代码续写的 NLL 在 CPU 上按 FP32 log 概率逐项求和。该镜像早期检查中，设备端把全 1 的 128 个 FP32 数转换成 FP64 后求和返回 0，原 FP64 损失统计作废。修正后重新运行，独立 CPU 读取 BF16 概率文件逐项核对 24 条记录，最大 NLL 差为 0。

每次测试打印独立的 `RUN_DIR`。将对应目录下的 `result.jsonl` 交给 `summarize_online.py`。每个参数的左端写测试类型和自定名称，右端指向文件。同策略的四份全量验证以 `_archive`、`_records`、`_sql`、`_source` 结尾时会自动汇总。汇总必须开启 Python 断言。

```bash
python3 summarize_online.py --out report.json \
    model:bf=BF_RUN/result.jsonl model:ab=AB_RUN/result.jsonl \
    boundary:tail=BOUNDARY_RUN/result.jsonl \
    verify:pilot_archive=VERIFY_RUN/result.jsonl \
    diagnostic:teacher=TEACHER_RUN/result.jsonl diagnostic:extra=DIAGNOSTIC_RUN/result.jsonl
python3 -m unittest discover -s . -p test_online.py
```

入口与证据对应关系见下表。

| 文件 | 用途 |
|---|---|
| [pv_policy.py](pv_policy.py) | 每一档的层、分块、页窗口与实际乘法类型 |
| [online.py](online.py) 和 [short.py](short.py) | 内页 INT8、边界浮点、浮点对照和短块在线 PV |
| [schedule.py](schedule.py) | 共享空间、预取、尺度交换、屏障及 IR 形状校验 |
| [pv_runtime.py](pv_runtime.py) 和 [inject_ab.py](inject_ab.py) | 只在独立导出副本中切换 Prefill，按层和 rank 核实命中 |
| [verify_online.py](verify_online.py) 和 [ablate.py](ablate.py) | PyTorch 同合同参考、高精度参考和误差拆分 |
| [full_boundary.py](full_boundary.py) | 单算子 FP16 基线、全边界计时、压力重算和 48 层顺序回放 |
| [layout_check.py](layout_check.py)、[causality.py](causality.py)、[range_check.py](range_check.py) | 页地址、未来泄漏、极端分数和重算后状态恢复 |
| [quality.py](quality.py) 和 [holdout.py](holdout.py) | 相同前缀的输出分布及已知后续 token 比较 |
| [recall.py](recall.py) | 32K 八项检索的合成输入、真实贪心采样和结果解析 |
| [cpu_spot.py](cpu_spot.py) | CPU 独立抽查 18 个位置和 FP64 参考 |
| [check_continuations.py](check_continuations.py) | 独立在 CPU 读取 BF16 概率、目标 token 和两个 rank 的日志并复算 NLL |
| [online_results.json](online_results.json) | 已核验的统计量、分轮时延、命中计数及二进制标识 |
