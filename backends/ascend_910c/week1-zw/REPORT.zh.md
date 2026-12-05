# 首周交付：910C Prefill Attention（zw）

基线 tag `qwen3-30b-910c-baseline-20261202`，个人分支 `backend/910c-zw-prefill-attn-opt`。
本目录只新增文件，未改动现有分支与他人产物。

## 结论先说

32K Prefill 的瓶颈在 **Vector 侧的在线 Softmax 与 P 重量化**，不是读页、不是 Cube、不是交接。
单次 `token_prefill` launch 墙钟 16864.2 us，其中 `aiv_vec_time` 占 14729.9 us（87.3%）。

本周**没有新增优化**。profiling 指向的那条路（headwise V scale + FP16 PV）生产里已经四个旋钮
全开，见 `hybrid_attention.py:597`。本周实测的真实产出是：把这条路量清了，并**证伪了
headwise 配 INT8 PV**。

---

## 一、复跑基线

单卡双 die。原归档脚本把卡号写死在 1 号，但该卡被 `w4a4-h64-a3-1202` 与
`compressor-v2-npu-180-*` 占用，故改用 NPU 4（`board-die.txt` 为 `4 0 8`）。
芯片型号容器内实测为 `Ascend910_9382`，与 `attention.py` 快速路径的硬编码条件一致。

自写编排脚本 `replay32k_zw.sh`，照搬归档 `tools/replay-32k.sh` 的逻辑，只改两点：
三段输入用 `cp -a` 而非 `ln -s`（这样才能在副本里改卡号而不碰原件），并把卡号由 1 改为 4。
共享锁 `logs/ascend-baselines.lock` 原样保留，与他人的跑互斥。

vLLM 配置沿用基线未改：`max_model_len` 32896、`block_size` 128、`enforce_eager` false、
图模式 `FULL_DECODE_ONLY` + capture `[1]`。`aclgraph.txt` 记录到 `Replaying`，
确认图被复用而非重新捕获。

### 整模 32K

| 项 | 本次 | 归档 | 差异 |
| --- | --- | --- | --- |
| BF16 Prefill | 2099.6 ms | 2095.85 ms | +0.18% |
| BF16 Decode | 1547.1 ms | 1579.46 ms | -2.0% |
| W8A8 Prefill | 1738.1 ms | - | 1.21x |
| W8A8 Decode | 1068.2 ms | - | 1.45x |

TPOT 12.18 -> 8.41 ms。均为中位数。

### 基线路径确认

候选实现 `TLEAttentionBackend` 只在设置 `FLAGOS_TLE_ATTENTION_BITS` 时才接管，
且每次调用会打日志。因此确认基线路径只需验证该字串在 bf16 段的 worker.log 中不出现：

    grep -c FLAGOS_TLE_ATTENTION <run>/bf16-after/default/worker.log

返回 `0`、退出码 1，即文件读到了且零匹配。反过来测候选时该行必现，并自带
`phase=prefill` / `phase=decode`，天然满足分别记录的要求。

### 正确性

不用 L2，用更强的判据：BF16 与 W8A8 两侧各 128 个输出 token 的
`output_token_sha256` 完全相同（`cf938f7a...`），且 18 轮全中。
所以 W8A8 的收益不是精度换来的。

---

## 二、分段 profile

形状固定 8K 新 token、32K 总 KV。

### 方法与其限制

五段融在同一个 kernel 里，靠 `cv.sync_block_set/wait` 显式乒乓（信号 4/5、8/11、9/10），
**拿掉任何一段都会死锁**，所以做不了阶段消融。`torch.npu.Event` 也拿不到 kernel 内部的
中间点。因此改用 `torch_npu.profiler` 的 `ProfilerLevel.Level2` + `aic_metrics`
PipeUtilization，从 `kernel_details.csv` 取 `aic_*` / `aiv_*` 计数器中位数，
再配合「两个只差一项的配置做差分」把合并的计数器拆开。

### 五段（A 配置，单次 launch，墙钟 16864.2 us）

| 段 | 计数器 | 耗时 (us) | 占墙钟 |
| --- | --- | --- | --- |
| 读页（K/V GM->L1） | aic_mte2_time | 1187.4 | 7.0% |
| QK | aic_mac_time（差分解出） | 436.9 | 2.59% |
| 在线 Softmax + P 重量化 | aiv_vec_time | 14729.9 | 87.3% |
| PV | aic_mac_time（差分解出） | 437.9 | 2.60% |
| 交接 · Cube 侧 | aic_fixpipe_time | 2002.4 | 11.9% |
| 交接 · Vector 侧 | aiv_mte3_time | 406.9 | 2.4% |

辅助项：`aic_mte1_time` 769.5、`aiv_mte2_time` 1575.6、`aic_scalar_time` 3605.7、
`aiv_scalar_time` 4737.0 us。

**读法必须注意：各 pipe 并发，这一列不构成墙钟的划分。** 但结论无歧义：
`aiv_time` 约等于墙钟，而其中 `aiv_vec_time` 占 87.3%，即 Vector ALU 是关键路径，
其余搬运与 Cube 全部被它掩盖。

### QK 与 PV 的分离

B 与 C 的唯一差别是 `pv_int8`，QK 两边都是 int8xint8->int32 不变：

    mac_B = QK + PV(int8) = 874.834 us
    mac_C = QK + PV(fp16) = 1226.287 us

设 `r = PV(fp16)/PV(int8)`，则 `PV = (mac_C - mac_B) / (r - 1)`。r 是 Cube 的
精度吞吐比，属硬件属性，不受流水重叠影响，**所以它可以用独立微基准测**（而 QK/PV
本身不行，那会丢掉重叠）。

微基准 `macrate.py`：每次 launch 跑 32 个 128x128x128 的 `tl.dot`，每次用不同的
输入 tile（防止循环被折叠，且搬运成本落在 `aic_mte2` 而不污染 `aic_mac`）。

| 精度 | aic_mac_time / 32 dots | 每次 dot |
| --- | --- | --- |
| int8 | 5.671 us | 177 ns |
| fp16 | 10.222 us | 319 ns |

**r = 1.8025**（不是整 2）。代回：

    PV(int8) = 351.453 / 0.8025 = 437.9 us
    QK       = 874.834 - 437.9  = 436.9 us

**两者相差 0.24%。** 形状与精度相同，MAC 时间本该相等 —— 而这个相等是由两个独立实测量
（微基准的 r、真实 kernel 的 Δ）算出来的，它们本可以不吻合。吻合到千分之二，
反过来验证了这套分解成立。两者各占墙钟约 2.6%，都不在关键路径上。

### P 重量化

`_probability` 里的 `floor(weighted * inverse + 0.5)` + clamp + 编码与 Softmax 融在
同一段 `aiv_vec_time` 中，单个配置里切不开。用 B/C 差分实测：
B 9445.5 us、C 5755.0 us，差 **3690.5 us/launch**，与此前由端到端推断的 3675 us
相差 0.4%。

---

## 三、A/B 与 PV 阶梯

### A/B：probability_rows

挑的是 Vector 这条关键路径上的 `probability_rows`（对应 kernel 的 `SPLIT_VECTOR`），
它决定每个 Vector 核一次处理多少行。结论两层：rows 越小越快，但收益很快饱和；
且 log2 路径强制拉高 rows，这是它反而变慢的原因。脚本 `ab_rows.py`。

### PV 阶梯（生产把四项打包）

`npu_paged_prefill` 的校验链让四个旋钮严格嵌套：
`carry_pv` -> `paired_pv` -> `running_max` -> headwise + FP16 PV + rows=64。

| 配置 | 单算子 | 单步 | 对 A | 对 CANN FP16 | L2 |
| --- | --- | --- | --- | --- | --- |
| A 行间量化 | 67.99 ms | - | 1.000x | 5.53x 慢 | 5.77e-03 |
| C headwise + FP16 PV | 27.44 ms | -59.6% | 0.404x | 2.24x 慢 | 2.67e-04 |
| D + running_max | 26.91 ms | -1.9% | 0.396x | 2.16x 慢 | 2.88e-04 |
| E + paired_pv | 22.79 ms | -15.3% | 0.335x | 1.85x 慢 | 2.88e-04 |
| F + carry_pv | 19.21 ms | -15.7% | 0.283x | 1.56x 慢 | 1.65e-03 |

全栈 A -> F 快 **3.54x**，对 CANN FP16 由 5.53x 慢收窄到 1.56x 慢。
`running_max` 是使能项不是优化项（自身只省 1.9%，但 `paired_pv` 强制要求它）；
`carry_pv` 是阶梯上唯一一处真用精度换速度的地方（L2 2.88e-04 -> 1.65e-03）。

### B 被证伪

B = headwise + INT8 PV。实测 **L2 1.56e-02，超 1% 预算 56%**，不可用。
headwise 不能单独落地，必须跟着 FP16 PV。

归档 `reports/.../headwise-prefill-vllm-v2` 跑的正是 B，其 `proof.txt` 四行全是
`pv=int8`，但它只 grep 了 dispatch 与完成，**没有任何精度断言** —— 它证明的是这条
路径能跑通，不是它能用。谁把那份归档读成「headwise 本身能提速且可用」会踩坑。
这也解释了生产为什么走 `pv_int8=False`：不是为了快，是因为 INT8 PV 在 headwise
标度下精度不够。

### 瓶颈转移（A vs F）

| 指标 | A (token_prefill) | F (token_prefill_carried) |
| --- | --- | --- |
| 墙钟/launch | 16748.0 us | 4177.9 us |
| aiv_vec_ratio | 0.881 | 0.569 |
| aiv_mte3 | 2.4% | 19.3% |
| aic_mte2 | 7.1% | 34.6% |
| aic_fixpipe | 12.0% | 32.3% |
| aic_scalar | 21.5% (3604 us) | 83.5% (3489 us) |

`aic_scalar` 绝对值几乎没动（3604 -> 3489 us），占比却从 21.5% 升到 83.5%。
整条阶梯把 kernel 压掉 4 倍，**一次都没碰到它**。这是地址计算与循环控制。
验算对得上：F 每轮 4 次 `token_prefill_carried` x 4177.9 + 8 次 x 144.8 + 开销
约 18.4 ms，实测 19.24 ms；A 4 x 16748 = 67.0 ms，实测 67.80 ms。

---

## 四、正确性怎么做到同精度同实现

`attention_reference` 没有 `value_head_scales` 参数，它读 `v.scales`。但
`quantize_qkv_to_paged` 的 docstring 指明：固定 V 标度为正、有限、且该层所有 page 共享，
**把标度随每行 code 一起写回，以兼容既有 cache 格式**。于是 headwise 量化在 cache 里
表现为「同一 head 内恒定的行间标度」，参考实现无需改动。**仓库一行未改。**

脚本把这一前提做成断言：`v_scale_is_constant_per_head` 在 B、C 上均为 `true`。
参考输入的 Q/K/V **从 cache 里读回**重组，不重新实现量化器，避免自证。
脚本 `headwise_validate.py`。

---

## 五、单算子与整模对照表

| 层面 | 配置 | Prefill | 基线 | 比值 | 正确性 |
| --- | --- | --- | --- | --- | --- |
| 单算子 | CANN FP16 | 12.30 ms | - | 1.00x | - |
| 单算子 | A 行间 INT8 PV | 67.99 ms | CANN FP16 | 5.53x 慢 | L2 5.77e-03 |
| 单算子 | C headwise + FP16 PV | 27.44 ms | CANN FP16 | 2.24x 慢 | L2 2.67e-04 |
| 单算子 | F 全栈（生产） | 19.21 ms | CANN FP16 | 1.56x 慢 | L2 1.65e-03 |
| 整模 32K | BF16 | 2099.6 ms | - | 1.00x | - |
| 整模 32K | W8A8（含 F） | 1738.1 ms | BF16 | 1.21x 快 | 输出 token 完全相同 |

单算子基线是同卡 `torch_npu.npu_fused_infer_attention_score` FP16 实测，不是自写参考。
**两个层面的数字不能相除**：单算子对的是同卡 CANN FP16，整模对的是 BF16 全图，
分母不同。

---

## 六、口径与限制

1. **本周没有新增优化。** 生产已开齐四个 PV 旋钮（`hybrid_attention.py:597`），
   C 是它的子集。
2. **精度数字只在本数据集成立。** V 是 `torch.randn`，其 head 标度 / 行标度之比
   实测落在 1.00-3.04（中位 1.836、均值 1.840、p99 2.448），即典型损失约 0.88 bit、
   最坏 1.6 bit —— 这接近 headwise 的最好情形。真实模型 V 有离群通道，比值到 10-100
   会让 B 更差、并侵蚀 C。**计时数字不受数据分布影响，精度数字受。**
   要定案须用真实模型 V；归档 `value-head-scales.json` 只给了标度，没给张量。
3. **单算子对照表量的是非生产配置。** 自源码编出的 `token_prefill` 默认不带
   per-head V scale，归档 s8 二进制带。两组数字不可直接相除。
4. **归档脚本的卡号元数据失真。** `physical_devices = [2, 3]` 与 `die = 2` 是写死的
   字面量，下游 `assert host["physical_devices"] == [2, 3]` 对本批数据恒真，
   保护已失效。本批实测凭证以 `board-die.txt`（`4 0 8`）为准。
5. **阶段消融不可做。** 见上文 cv 信号乒乓，这是方法层面的硬约束，不是没做。

---

## 七、下周方向

四个 PV 旋钮在生产里已全开，所以**距 1.5x 的那 24% 不会从 PV 阶梯来**。
按绝对耗时排，剩下三处全是搬运与控制，不是算术：

1. **Cube 侧 `aic_scalar` 3489 us** —— 整条阶梯一次都没碰到；A->F 墙钟掉 4 倍它
   几乎没动，说明墙钟已经逼在它这条地板上。优先级最高。
   注意：`block_keys` 调大以减少循环次数这条路可能走不通，校验器要求
   `Ascend910_9382` 的 Q64xK128 长 prefill 路径。
2. **交接 2158 us**（`aiv_mte3` 808 + `aic_fixpipe` 1350）。
3. **读页 1444 us**（`aic_mte2`）。

另需先关掉限制 2：dump 真实模型 V 张量，用现有脚本原样重跑精度。
若真实 V 让 C 的 L2 不达标，整条路线的前提就变了。

已排除的方向：log2 路径（强制拉高 rows，反而更慢）、headwise 单独落地（精度不够）。

---

## 产物与脚本

本目录下：

| 文件 | 用途 |
| --- | --- |
| `replay32k_zw.sh` | 32K 整模复跑编排（md5 `4fb45280d1df730860f632a9732f846a`） |
| `headwise_validate.py` | headwise 正确性，从 cache 读回参考输入 |
| `pv_ladder.py` | PV 阶梯 A/C/D/E/F 计时与 L2 |
| `pv_profile.py` | A 与 F 的 pipe 占用对照 |
| `qk_pv_split.py` | B/C 差分，供 QK/PV 分离 |
| `macrate.py` | Cube int8/fp16 MAC 率微基准，测 r |
| `stage_profile.py` | 五段 pipe 计数器 |
| `ab_rows.py` | probability_rows A/B |
| `ab_knobs.py` | 旋钮消融 |
| `REPORT.md` | 英文精简版 |
