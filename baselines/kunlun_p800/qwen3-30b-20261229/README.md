# P800 交接版本验证

从[交接手册](../../../docs/p800-owner-quickstart.md)复跑。本版本使用 Qwen3-30B-A3B-Instruct-2507，单卡、TP=1、并发 1、32,768 个输入、128 个输出，vLLM 引擎按 8,192 分块，图模式为 `FULL_DECODE_ONLY`。每请求四块 Prefill、127 次 Decode 图重放。环境沿用[原始资产清单](../qwen3-30b-20261211/baseline.json)与[新增输入](shared-assets.sha256)。旧自研整模已停用。

## 版本边界

- [权重加载修复](https://github.com/Dan1un1u/triton-tle-lowbit-ops/pull/13)先独立复制 Gate/Up 和 Down 的原始权重步长。厂商原参数乘 127 后，逐层检查存储及单位。研究分支上曾观测首层 MoE 输出范数约为原生的 212 万倍，修复后降到 0.99574 倍。见[原始定位](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5bee917fda8745bde48a2ceafe88a931126ede39/research/pv_p800/REPORT.md#L228)。
- 复现研究分支的 `prefix-live-local`。前两块使用早期 KV、局部重排和直接 Q 标定。后两块用 K640、策略 29 和受保护混合 PV。Decode 按活动页调度，每次复用两页的 QK，保持 INT8 × INT8 → INT32。详见[量化合同](../../../docs/qwen3-w8a8-contract.md)。
- 历史同题消融仅开关 PV，384 题平均整请求净省 12.31 ms，约 0.284%。整体提速还包括先前的调度、前缀流水、Decode、投影和专家路径优化。见[原消融](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5bee917fda8745bde48a2ceafe88a931126ede39/research/pv_p800/consumer_study/PAIRED.md)。

## 两组自然生成

旧开发组在[研究记录](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/5bee917fda8745bde48a2ceafe88a931126ede39/research/pv_p800/prefix_study/RESULTS.md)中有完整的四种长度。32K 共 384 题，官方 BF16 为 196，原生 W8A8 为 195，自研为 207。该组曾用于方案选择，与本次独立评测分开列示。

新题组在推理前冻结，[选题代码](../../../benchmarks/kunlun_p800/evaluation/holdout_prepare.py)与[完整清单摘要](../../../benchmarks/kunlun_p800/evaluation/holdout.sha256)均可核对。使用 [HotpotQA distractor dev](https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json) 和 [SQuAD v2 dev](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json)。保留原 32K 拼接和判分规则，各排除原始批及后续批合计 1,024 个问题，排除相同 ID、忽略大小写与空白差异的重复问题和重复的题目原配段落。查表使用索引 1,000,000 至 1,000,095。新旧 384 个输入 token 序列的 SHA-256 交集为空。题目和输入独立，基础语料、干扰段落或题型可以重合。该评测使用项目改造后的长上下文任务。

三路生成均不强制 token，贪心生成 128 个 token，只评分首个 EOS 之前的回答。HotpotQA 和 SQuAD 用规范化精确匹配，查表题须精确恢复全部八个六位数及顺序。报告总命中数、三项精确匹配率等权平均及相对同题对照的差值。区间按题型分层，配对重采样 10,000 次，只反映本组题目的抽样不确定性。未设正式非劣界。
