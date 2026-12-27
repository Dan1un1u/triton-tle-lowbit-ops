# BW1000 下一轮 PV 与数据流实验

本目录的 [HANDOFF.md](HANDOFF.md) 与 [REPORT.md](REPORT.md) 描述冻结版。后续实验独立维护在 `research/bw1000-pv-next`，起点为 `handoff/bw1000-kernels` 的 `dfea887`。代码与证据按 [实验记录](EXPERIMENTS.md) 对应，研究问题见 [CHALLENGES.md](CHALLENGES.md)。

## 当前结论

[S150 已完成原 384 题同卡比较](next_evidence/n150/summary.json)。官方 BF16 6.163431 s，S150 3.262241 s，整请求约 1.889×。原生 W8A8 正确 196 题，S150 正确 199 题。后续候选仍需更大范围的独立验证。

S186 采用 `next_run.py --arm panel --gate pack4_kn --policy carry --page serial`。原 384 题、同卡自然生成。1119 为 2.307124 / 1.160441 / 3.471753 s，S186 为 2.139406 / 1.030301 / 3.173834 s。整请求净省 297.92 ms，配对 95% 区间 [291.49,308.95] ms。答对 204 与 200 题，变化 −1.04 个百分点，区间 [−3.39,1.30]。同板 AITER BF16 为 4.283224 / 1.859417 / 6.146807 s，整请求 1.93671×，配对区间 [1.93589,1.93753]。BF16 预填与解码图分别核对 192 和 48 个 AITER 位置。原生 W8A8 为 5.733215 s，196 题正确，与 S186 比的差值为 +1.04 个百分点，区间 [−1.30,3.65]。[五组原题已归档](next_evidence/n186/summary.json)，原自研浮点 PV 为 4.079369 s，答对 202 题。最后一步旧宿主机缺少 NumPy，五份自然生成均已完成，改在本地离线汇总。独立 384 题仍封存。

[S187 整模交叉](next_evidence/s187cross/panel_cross.json)中先换 Gate 再换 Attention 分别省 52.91 和 37.79 ms Prefill。[S190](next_evidence/s190pv/panel_cross.json) 在相同 146 个位置、相同短指数、相同分母与双面板循环下改 PV 格式，整模 Prefill 省 302.05 ms。单面板另省 70.37 ms。保持独立归因，不能把不同对照的增益累加。

[S187 真实轨迹](next_evidence/s187live/checked.json)的同合同最差层块 0.08783%，最差头的 PV 单项 0.85686%。联合最差头为第 42 层首块第 20 头，1.00488%。B202 分解后，分数项和 PV 项几乎正交。已以 `--policy guarded` 在第 0、42 层加强保护，检查 12 条开发轨迹。候选 `--policy issue` 保留 146 个位置的范围，依靠 1246 缩短 P 和 K 活跃区间。S201 单独检查 Decode 专家选择与 Gate 的融合，P212 检查 8K 投影后的头分组。复核所有已归档证据可运行 `python -B research/bw1000_pv/next_check.py`。

## 判定顺序

1. 同卡固定 32,768 输入、128 输出、8,192 分块、TP=1、单请求、无前缀复用、FULL_DECODE_ONLY。确认每次 Prefill 四块各 48 层、Decode 图重放 127 次、官方 BF16 命中 AITER。单算子用厂商 FP16，同场记录就绪与从编码写页至输出的完整计时。
2. 在相同容器镜像和同一块卡上与 1119 配对，独立核对源码、真实加载的二进制与派发。诊断变体不进入生产评测。先算整模跨越 1.80×、1.85×、1.90× 所需净时间，再用无 profiler 的配对整模确认。
3. 分开报告 PyTorch 同合同全量 L2、相同分数下仅 PV 引入的误差、下游自然生成。实现必须小于 1%，PV 偏差目标小于 1%，追踪最差层、头、保护与重算。阶段评测复用 384 题并补独立留出样本，以原生 W8A8 作精度对照，逐任务配对统计。

不要把不同卡、不同时间、固定输出轨迹与自然生成请求相混。个人输出目录、模型、题目、原始激活与 SSH 凭据留在各自的受控环境，仓库仅收录可复核代码和脱敏记录。

## 近期接续位置

- [S201](next_evidence/s201suite/summary.json) 的原题同场 1119 为 3452.85 ms，合并 Decode 路由与专家后为 3143.73 ms，净省 309.12 ms。S186 与 S204 补 A/B/C 及相同位置浮点对照。S210 复核逆序。
- [S221 真实轨迹](next_evidence/s221live/checked.json) 使用 `--arm panel --policy guarded --gate pack4_kn --page serial --rank-gate 87 --qkv-layout q32_vec2_rcp`。48 层 × 4 个位置同合同最坏头 0.165%，PV 项最坏头 0.825%，联合误差最坏头 0.906%。交叉实验的序列化修正由 S235 完整复跑。
- [S230](next_evidence/s230fixed/solo.json) 另加 `--page flip8 --o-rows`。固定轨迹中位数为 2116.35 / 976.64 / 3097.35 ms。12 条开发轨迹补查第 0、1、22、23、33、42、43、45 层，另做同卡消融。S233 从提交 `652887c` 干净编译复查，准备[正式验证](QUALIFICATION.md)。独立组仍隔离。
- [B232](next_evidence/b232/both.json) 固定 P 网格有时延收益但偏差过大。[B236](next_evidence/b236/control.json) 12 层抽样支持相邻两组联合峰值，不能仅由前一组预测。单独探索实际流水，不并入正式验证。
