# 首周交付：910C Prefill Attention（zw）

基线 tag `qwen3-30b-910c-baseline-20261202`，个人分支 `backend/910c-zw-prefill-attn-opt`。
只新增文件，没改现有分支和别人的产物。

这份报告改过一次。首版有几条结论在 leader 反馈后重测被推翻了，第八节逐条列出，
正文已经按实测改写。

## 先说口径

正式基线是 INT8 QK + 浮点 Softmax + 浮点 PV。INT8 PV 是搁置中的实验路线，它的精度
压力来自相对浮点的量化损失，不是相对同实现 PyTorch 参考的误差。

第一到第五节量的是 INT8 PV 实验路线，不是正式基线。第六节才是正式基线。首版没分
这两者，这是最主要的一处更正。

## 一、复跑基线

单卡双 die。原归档脚本把卡号写死在 1 号，但那张卡被 `w4a4-h64-a3-1202` 和
`compressor-v2-npu-180-*` 占着，改用了 NPU 4（`board-die.txt` 是 `4 0 8`）。
芯片型号容器内实测 `Ascend910_9382`，和 `attention.py` 快速路径的硬编码条件一致。

编排脚本 `replay32k_zw.sh` 照搬归档 `tools/replay-32k.sh`，只改两点：三段输入用
`cp -a` 而不是 `ln -s`，这样才能在副本里改卡号而不碰原件；卡号 1 改 4。共享锁
`logs/ascend-baselines.lock` 原样留着。

vLLM 配置沿用基线没改：`max_model_len` 32896、`block_size` 128、`enforce_eager`
false、图模式 `FULL_DECODE_ONLY` + capture `[1]`。`aclgraph.txt` 记到 `Replaying`，
图是复用不是重新捕获。

| 项 | 本次 | 归档 | 差异 |
| --- | --- | --- | --- |
| BF16 Prefill | 2099.6 ms | 2095.85 ms | +0.18% |
| BF16 Decode | 1547.1 ms | 1579.46 ms | -2.0% |
| W8A8 Prefill | 1738.1 ms | - | 1.21x |

Decode 和整请求按封存的 arg_cache 档：Decode 999.04 ms（1.549x），整请求
2739.58 ms（1.333x）。首版写的 1068.2 ms / 1.45x 取的是 stock 档，口径不对。

基线走的是不是候选实现，用日志确认的。`TLEAttentionBackend` 只在设了
`FLAGOS_TLE_ATTENTION_BITS` 时才接管，而且每次调用都打日志，所以不用改代码，
grep bf16 段的 worker.log 看那个字串出不出现就行：

    grep -c FLAGOS_TLE_ATTENTION <run>/bf16-after/default/worker.log

返回 `0`、退出码 1，文件读到了且零匹配。反过来测候选时这行必现，还自带
`phase=prefill` / `phase=decode`，正好满足分别记录。

整模正确性没用 L2，用了更硬的判据：两侧各 128 个输出 token 的
`output_token_sha256` 完全相同（`cf938f7a...`），18 轮全中。

## 二、分段 profile（INT8 PV 实验路线）

形状固定 8K 新 token、32K 总 KV。

五段融在一个 kernel 里，靠 `cv.sync_block_set/wait` 乒乓（信号 4/5、8/11、9/10），
拿掉任何一段都死锁，所以阶段消融做不了；`torch.npu.Event` 也够不到 kernel 内部。
最后用 `torch_npu.profiler` 的 Level2 加 `aic_metrics` PipeUtilization 取计数器
中位数，再靠「两个只差一项的配置做差分」拆开合并的计数器。

A 配置，单次 launch，墙钟 16864.2 us：

| 段 | 计数器 | 耗时 (us) | 占墙钟 |
| --- | --- | --- | --- |
| 读页（K/V GM->L1） | aic_mte2_time | 1187.4 | 7.0% |
| QK | aic_mac_time（差分解出） | 436.9 | 2.59% |
| 在线 Softmax + P 重量化 | aiv_vec_time | 14729.9 | 87.3% |
| PV | aic_mac_time（差分解出） | 437.9 | 2.60% |
| 交接 · Cube 侧 | aic_fixpipe_time | 2002.4 | 11.9% |
| 交接 · Vector 侧 | aiv_mte3_time | 406.9 | 2.4% |

各 pipe 并发，这一列不构成墙钟的划分。

QK 和 PV 是这么拆开的。B 和 C 唯一的差别是 `pv_int8`，QK 两边都是
int8xint8->int32：

    mac_B = QK + PV(int8) = 874.834 us
    mac_C = QK + PV(fp16) = 1226.287 us

设 `r = PV(fp16)/PV(int8)`，则 `PV = (mac_C - mac_B) / (r - 1)`。r 是 Cube 的精度
吞吐比，硬件属性，不受流水重叠影响，可以单独测。

微基准 `macrate.py` 每次 launch 跑 32 个 128x128x128 的 `tl.dot`，每次喂不同的
tile，防止循环被折叠，也让搬运落在 `aic_mte2` 不污染 `aic_mac`。实测 int8 5.671 us、
fp16 10.222 us 每 32 次，r = 1.8025。代回去：

    PV(int8) = 351.453 / 0.8025 = 437.9 us
    QK       = 874.834 - 437.9  = 436.9 us

两者差 0.24%。形状和精度一样，MAC 时间本来就该相等，但这是两个独立实测量算出来的，
完全可能不吻合。

P 重量化也是差分出来的。`_probability` 里那轮 `floor(weighted * inverse + 0.5)`
加 clamp 加编码，和 Softmax 融在同一段 `aiv_vec_time` 里，单个配置切不开。B 是
9445.5、C 是 5755.0，差 3690.5 us/launch，和此前端到端推断的 3675 us 差 0.4%。

## 三、probability_rows 的 A/B

首版这节写反了，这里按真实输入重测后改写。

用 C 配置（逐头 V 定标 + FP16 PV），固定真实 8K 新 query / 32K 总 KV、真实页表和真实
逐头 V 标度，只改 `probability_rows`。输入取 `qk-prefill-real-tail-capture` 的
`rank0-layer2.pt`，对应 `model.layers.2.self_attn.attn`。`low_bit_paged_attention`
不转发这个参数，按 `ab_rows.py` 的办法 monkeypatch `attention_ascend.npu_paged_prefill`
注进去。

| | rows=64（默认） | rows=32 |
| --- | --- | --- |
| 完整 Attention 时延 | 27.72 ms | 77.5 - 81.5 ms |
| 主核 Duration | 6650 us | 19077 - 20069 us |
| aiv_vec（生成 P） | 5755.0 us | 7206 - 7229 us |
| aic_scalar | 5177 - 5188 us | 8466 - 9762 us |
| aic_mte2 | 1627 - 1632 us | 4045 - 4908 us |
| aiv_mte2 | 1360 - 1405 us | 4572 - 5369 us |
| aiv_mte3 | 503 - 513 us | 1527 - 1800 us |
| aic_fixpipe | 2395 - 2404 us | 4591 - 5457 us |
| aic_mac | 1226.3 us | 1226.5 us |
| aiv_icache_miss_rate | 0.0 | 0.154 - 0.157 |

64 行更快，大约 2.8 到 2.9 倍。跑了两遍，rows=64 是 27.7246 和 27.7247 ms，重复性
很好；rows=32 是 81.47 和 77.45 ms，差 5%，所以倍数给区间不给单值。

代价不在 P 生成这一步。`aic_mac` 两档一模一样，算术量没变；`aiv_vec` 只涨 25%。
涨得凶的是控制和搬运——scalar、`aic_mte2`、`aiv_mte2`、`aiv_mte3` 都是两到三倍，
指令 cache 缺失率还从 0 升到 0.155 左右。行数减半让 Vector tile 翻倍，循环和控制
跟着翻，指令也开始装不下。

两档的相对 L2 完全相同（0.00021059546270407736），说明这个参数只影响分块不影响数值。

饱和点这个问题不存在。补测 128、96、48 三档时全部被校验拒掉，
`quant_attention/attention_ascend.py:391` 要求 `expected 32 or 64 probability rows per
Vector pass`，合法值就这两个，都测过了。首版写的「很快饱和」没有依据，本来也画不出曲线。

log2 的归因也站不住。代码关 log2 默认 64 行、开 log2 默认 32 行，但开 log2 同时还
改了概率计算方式、禁用了 P 打包路径。现有实验只确认这套配置更慢，三项变化没拆开，
首版归因到行数是不成立的。

## 四、PV 阶梯（INT8 PV 实验路线）

`npu_paged_prefill` 的校验链让四个旋钮严格嵌套：`carry_pv` -> `paired_pv` ->
`running_max` -> headwise + FP16 PV + rows=64。

| 配置 | 单算子 | 单步 | 对 A | 对 CANN FP16 | L2 |
| --- | --- | --- | --- | --- | --- |
| A 行间量化 | 67.99 ms | - | 1.000x | 5.53x 慢 | 5.77e-03 |
| C headwise + FP16 PV | 27.44 ms | -59.6% | 0.404x | 2.24x 慢 | 2.67e-04 |
| D + running_max | 26.91 ms | -1.9% | 0.396x | 2.16x 慢 | 2.88e-04 |
| E + paired_pv | 22.79 ms | -15.3% | 0.335x | 1.85x 慢 | 2.88e-04 |
| F + carry_pv | 19.21 ms | -15.7% | 0.283x | 1.56x 慢 | 1.65e-03 |

全栈 A 到 F 快 3.54x。`running_max` 是使能项不是优化项，自己只省 1.9%，但
`paired_pv` 强制要它；`carry_pv` 是阶梯上唯一真正拿精度换速度的一级。

这条阶梯不是新优化。生产的 `hybrid_attention.py:597` 已经把四个旋钮全开，C 是子集。

中间少了个 B，因为 B 被证伪了。B = headwise + INT8 PV，实测 L2 1.56e-02，超 1%
预算 56%，不能单独落地，必须跟着 FP16 PV。归档
`reports/.../headwise-prefill-vllm-v2` 跑的正是 B，`proof.txt` 四行全是 `pv=int8`，
但它只 grep 了 dispatch 和完成，没有精度断言。它证明的是这条路能跑通，不是能用。

阶梯跑下来瓶颈换了位置：

| 指标 | A (token_prefill) | F (token_prefill_carried) |
| --- | --- | --- |
| 墙钟/launch | 16748.0 us | 4177.9 us |
| aiv_vec_ratio | 0.881 | 0.569 |
| aic_scalar | 21.5% (3604 us) | 83.5% (3489 us) |

`aic_scalar` 绝对值几乎没动，占比从 21.5% 升到 83.5%。整条阶梯把 kernel 压掉 4 倍，
一次都没碰到它。首版据此写了「墙钟已经逼在它这条地板上」，这句超出了证据：占用率
高不等于暴露在关键路径上。见第六节。

## 五、正确性怎么做到同精度同实现

`attention_reference` 没有 `value_head_scales` 参数，它读 `v.scales`。但
`quantize_qkv_to_paged` 的 docstring 指明：固定 V 标度为正、有限、该层所有 page 共享，
把标度随每行 code 一起写回以兼容既有 cache 格式。于是 headwise 在 cache 里表现成
「同一 head 内恒定的行间标度」，参考实现一行不用改。仓库一行未改。

脚本把这个前提做成了断言，`v_scale_is_constant_per_head` 在 B、C 上都是 `true`。
参考输入的 Q/K/V 从 cache 读回重组，不重新实现量化器，免得自己验自己。

## 六、正式基线的实测

这节是 INT8 QK + 浮点 Softmax + 浮点 PV 在真实 8K/32K 下的实测，和前五节不是同一条路。

封存的 profiling 走图捕获执行，AIV 的 PMU 没被编程，`aiv_*` 全是 0，Vector 侧取不到。
复跑时没改二进制也没改输入，只把送进 `profile_graph` 的对象从捕获后的 graph 换成未
捕获的 eager 调用，计时仍走捕获的 graph。验证：复跑 ready 9.519 / complete 9.791 ms，
封存是 9.511 / 9.751，差 0.08% 和 0.4%。

主核 `token_prefill_carried`，墙钟 9440.7 us：

| 段 | 计数器 | 耗时 (us) | 占用率 |
| --- | --- | --- | --- |
| Cube 标量 | aic_scalar | 9242.2 | 0.987 |
| 交接 · Cube 侧 | aic_fixpipe | 8815.8 | 0.941 |
| 在线 Softmax | aiv_vec | 6721.2 | 0.715 |
| QK + PV | aic_mac | 4635.5 | 0.495 |
| 读页 | aic_mte2 | 4103.9 | 0.438 |
| Vector 标量 | aiv_scalar | 2358.9 | 0.251 |
| 交接 · Vector 侧 | aiv_mte3 | 2257.9 | 0.240 |

`aiv_time` 9403.6 和 `aic_scalar` 9242.2 都约等于墙钟，两个核基本全程满载，Cube 内部
是标量顶格。和 INT8 PV 路线完全不是一回事——那边 `aiv_vec` 87.3% 一家独大，这边主角
是 Cube 的标量和 fixpipe。

搬运量上，`aic_L0C_to_GM` 7.41 GB 和 `aiv_UB_to_GM` 7.41 GB 几乎相等。按 128 个 query
tile x 64 行 x 平均可见 28704 key x 16 head x 2 字节算是 7.5 GB，对得上。所以 score
以 BF16 写进主存、Vector 读回做 Softmax、P 再写回主存、Cube 再读进来做 PV，QK 到 PV
的交接走的是 HBM 不是片上。Cube 那 18.45 GB 主存读里 P 读回约占四成。

FP16 回退在正常路径下一次都没命中（rejected=0，bitwise 相同）。三个回退 kernel 每轮
照样跑约 39 us，占 ready 边界的 0.41%，是护栏开销。尾部四个 kernel 合计 58 us，主核
占 99.4%。

同一口径下 CANN FP16 是 12.346 ms，生产 s8 是 9.511 ms，生产比 CANN 快 1.30 倍。第四
节那个「慢 1.56 倍」量的是独立入口对单算子 CANN 调用，和这里不可比。

Scalar 是否暴露在关键路径上，用另一组 metric 补了一次。同一回放换成
`ResourceConflictRatio` 和 `ArithmeticUtilization` 重跑，ready_s8 9.514 ms，和封存的
9.511、上一次的 9.519 一致，被测对象没变。

`ArithmeticUtilization` 给出 Cube 的 MAC 忙碌占 50.9% 的周期（fp16 0.324 + int8 0.185），
和 `PipeUtilization` 的 `aic_mac` 0.495 差 2.8%，两组 metric 互相印证。`aic_scalar`
占用率 0.987，空闲 1.3%。MAC 空闲 49.1%，标量空闲最多 1.3%，所以标量忙且 MAC 空闲的
周期至少占 47.8%，也就是 MAC 空转的时间里至少 97.35% 标量在忙。

这是目前能给出的最强结论：标量覆盖了算术单元几乎全部的空转时间。但它是占用率的交叠
下界，不是因果——区分不了「标量挡住了 MAC」和「MAC 在等别的东西、标量恰好也在忙」。
反过来看 `p_split_early` 那个扰动，标量多 1760 us 而墙钟多 4218 us，斜率 2.4，墙钟
显然不是标量的纯函数。核内时间线没做出来，所以到此为止。

`ResourceConflictRatio` 在这颗芯片上只给 Vector 侧：`aiv_vec_bank_cflt_ratio` 0.084、
`aiv_vec_bankgroup_cflt_ratio` 0.024，Cube 的指令队列计数器没有，问不到更细的。

顺着这条能给出 Cube 真正空等的上界。墙钟 9440.7 us 减 `aic_scalar` 的 9242.2 us 是
198.5 us；标量在忙的时候 Cube 核一定在做事，所以核完全空转的时间不会超过这 198.5 us，
摊到 128 个 query tile 上是每个 tile 最多 1.55 us。Cube 在 P 等待点上的空等不是时间的
去处，时间花在标量本身。

核内时间线做不出来，不是没试。Triton 在这套栈上没有 clock 或 cycle 原语，
`triton.language` 里没有相关符号；项目里 614 个 .cce 文件没有一个定义 `token_prefill`，
生产主核是 Triton 生成后封存的 .o，插不了时间戳；op 级 trace 里的 `NOTIFY_WAIT` 是
host 侧事件，够不到核内。所以 Vector 写完 P、Cube 到达等待点、P 读入完成、PV 开始这
四个时刻的标注，用现有工具链拿不到，只能给上面那个上界。

预读重叠这个方向已经被证伪了。封存 `c8-probability-half-replay-v2` 测过
`p_split_early`，也就是在 Vector 生成右半页的同时提前读左边 32 KiB 的 P。32K 下
13.700 ms 对基线 9.532 ms，慢 4.17 ms，24 轮 `faster_pairs` 全是 0。而
`p_split_late`（在原就绪事件之后再拆）基本持平。拆分本身免费，贵的是提前读。看流水
更清楚：多出来的 4218 us 里，mac、fixpipe、mte1 的绝对耗时几乎没变甚至略降，mte2
只多 154 us，标量多 1760 us，剩下约 2460 us 是纯停顿，没有任何流水在忙。

## 七、口径与限制

1. 第一到五节量的是 INT8 PV 实验路线，不是正式基线。
2. 单算子对照表量的是非生产配置。自源码编出的 `token_prefill` 默认不带 per-head
   V scale，归档 s8 二进制带。两组数字不能直接相除。
3. 归档脚本的卡号元数据失真。`physical_devices = [2, 3]` 和 `die = 2` 是写死的字面量，
   下游 `assert` 对本批数据恒真，保护失效。凭证以 `board-die.txt` 为准。回放脚本的
   `proc-mem` 占卡检查也只看进程，看不到另一个容器挂住同一个 die。
4. 阶段消融做不了，见第二节的 cv 信号乒乓，这是方法层面的硬约束。
5. 真实输入的实测只覆盖 `model.layers.2`、rank 0 一层，别的层没验。
6. 标量暴露用的是占用率交叠下界，不是核内时间线。它说明标量覆盖了 MAC 的空转时间，
   不能证明标量就是 MAC 空转的原因。
7. 核内时间线这套工具链拿不到，原因写在第六节末尾。Cube 的等待只有上界，没有逐 tile
   的实测值。

## 八、首版被推翻的结论

| 首版写的 | 实测 |
| --- | --- |
| probability_rows 越小越快 | 反了，64 行快约 2.8-2.9 倍 |
| 收益很快饱和 | 无依据，合法值只有 32 和 64，没有饱和曲线可言 |
| log2 慢是因为强制拉高行数 | 三项变化没拆开，归因不成立 |
| 整模 Decode 1.45x | 口径错，按 arg_cache 是 999.04 ms / 1.549x |
| 单算子比 CANN 慢 1.56 倍 | 同口径下生产 s8 比 CANN 快 1.30 倍 |
| 墙钟已逼在 aic_scalar 这条地板上 | 占用率 0.987 成立，MAC 空转时间里至少 97.35% 标量在忙；但这是交叠下界不是因果 |
| 真实 V 有离群通道，比值可能到 10-100，会侵蚀 C | 中位 2.202、最大 4.814；C 的 L2 是 2.11e-04，比 randn 的 2.67e-04 还低 |

最后一条展开说一下。首版说精度数字只在 `torch.randn` 上成立，还推测真实 V 会更差。
实测第 2 层真实 V 的 head 标度除以行标度，min 1.000、中位 2.202、均值 2.247、
p99 3.506、max 4.814，典型损失 1.14 bit；randn 那组是中位 1.836、max 3.042、典型
0.88 bit。真实数据确实略差，但远没到推测的 10-100 倍，而且 C 配置在真实输入上的
相对 L2 是 2.11e-04，比 randn 的 2.67e-04 还低。这条限制可以关掉。

顺带一个交叉验证：封存标定的逐头标度 `[0.0010842, 0.00099963]` 和从张量直接算出的
`[0.0010919, 0.0010150]` 差 0.7% 和 1.5%，口径一致。

## 九、实测指向哪里

四个 PV 旋钮生产里已经全开，距 1.5x 的剩余空间不在 PV 阶梯上。正式基线下按绝对耗时
排，剩下的都是搬运和控制，不是算术：Cube 标量 9242 us、交接 Cube 侧 8815 us、
读页 4104 us。

已经排除的方向：headwise 单独落地（精度不够）、P 提前读重叠（慢 4.17 ms）、log2 路径
（更慢，但归因还没拆开）。

## 产物与脚本

| 文件 | 用途 |
| --- | --- |
| `replay32k_zw.sh` | 32K 整模复跑编排（md5 `4fb45280d1df730860f632a9732f846a`） |
| `headwise_validate.py` | headwise 正确性，从 cache 读回参考输入 |
| `pv_ladder.py` | PV 阶梯 A/C/D/E/F 计时与 L2 |
| `pv_profile.py` | A 与 F 的 pipe 占用对照 |
| `qk_pv_split.py` | B/C 差分，供 QK/PV 分离 |
| `macrate.py` | Cube int8/fp16 MAC 率微基准，测 r |
| `stage_profile.py` | 五段 pipe 计数器 |
| `ab_rows.py` | probability_rows A/B（合成输入，首版） |
| `ab_knobs.py` | 旋钮消融 |
| `real_v_scales.py` | 真实 V 的 head 标度与行标度之比，产出 `real-v-scales.json` |
| `real_rows.py` | 真实输入下 rows=64/32 的 A/B，产出 `real-rows.json` |
| `real_rows_sweep.py` | 补测 128/96/48，产出 `real-rows-sweep.json` 和 `sweep.log` |
| `critical-path.json` | 正式基线的 ResourceConflictRatio 与 ArithmeticUtilization 计数器 |
| `REPORT.md` | 英文精简版 |
