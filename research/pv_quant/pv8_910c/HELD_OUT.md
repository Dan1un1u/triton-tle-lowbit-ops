# 固定标定的 W8A8 新问题验证

[开发集表的四路实验](CALIBRATED.md)表明，K/V 标定可以影响回答。原有一部分题目用于发现问题，静态表的离线标定使用的是独立开发长文。为了检查端到端收益在不同问题上是否保持，这里增加一次**不再改表、按部署方式仅在启动时装入一次**的复核。下列规则在运行新增问题、查看其成绩前固定。保留先前数据，不用本次结果替换先前的任务成绩。

## 固定比较

- 原生 W8A8 与当前研究候选使用同一 INT8 检查点，Qwen3-30B-A3B-Instruct-2507，单板双 die、TP=2，每题 32,768 个输入、128 个输出。使用相同分词器和评分规则。原生入口保留厂商 Attention 和 BF16 KV。新题不运行全模型 BF16。
- 同时在同一个自研进程内比较同表 C8 浮点 PV 和分层 INT8 PV，答题时各自向下传播，轮换先后。首块 8K、三个分块的 QK、原有图与 Decode 算法不动。按[固定标定](STATIC_KV.md)复用开发长文预先生成的两张逐层、逐头、逐通道 K/V 静态表。两条路径使用同一地址的同一组尺度，开始与结束均核对两个 rank 的 48 层。保留[原分层名单](diagnostics/mixed/plan.json)。
- 原生与自研分别独立启动。每题额外在同表浮点 PV 传递的激活上核对 16K、24K、32K 的 288 个完整张量，检查核内误差与回退。该遍不参与计时、答题或样本数。本文不重复调整内核，也不引入新的逐题派发。

## 固定取题和指标

使用[原短答案方法](SHORT_QA.md)的两份开发集。每个来源将原先的候选池按原来的哈希排序，跳过先前的 512 道，再依次取 512 道。去掉与旧批次或本批已选题目在同一数据集中题目文本重复的候选，比较前统一大小写和空白。记录两个集合的题号及输入摘要是否有交集。SQuAD 仍是每段最多一题。文章标题和填充段落可以与先前出现过的相同，HotpotQA 的背景段落也可能重复。本次检验的是新问题，不能解读为新的领域或语料来源。

全部 1,024 道题按原顺序每 64 道组成一个批次。SQuAD 和 HotpotQA 分别给出严格匹配和词级 F1。先比较分层版与原生 W8A8，再看只替换 PV 的差值。报告同题的答对变化、分数差和 5,000 次配对重抽样双侧 95% 区间。SQuAD 按原文、HotpotQA 按问题重抽样。保留全部错误与未解析输出。这里沿用任务精度以原生 W8A8 持平为目标的口径，不因差异不显著就宣称等效。

## 已固定的输入

选题规则见提交 `5757784`。[清单](diagnostics/fresh/manifest.json)在新题开始答题前生成。SQuAD 从 1,204 个有答案段落的候选中取后续 512 道，分属 35 篇文章。HotpotQA 从 7,405 个问题中取后续 512 道。两组都没有遇到需要跳过的文本重复题。与原集合对照，题号、按空白和大小写规范化的问题、完整输出给模型的输入 token 摘要均无交集。填充文本和部分背景知识可重复。

## 复现步骤

复用[原短答案](SHORT_QA.md)的 `short_assets`、`short_inputs`、`image` 和[分层版](MIXED.md)的三个编译目录。按[运行手册](RUNBOOK.md)设置 `out` 和 `run_case` 等环境。把开发集 K/V 表放在[固定标定对照](STATIC_KV.md)的同一目录。以下每个运行目录首次建立，用新的私有目录复跑，避免覆盖记录。数据构造只使用 CPU。

```bash
python3 -B stage_short_qa.py "$out/fresh_runner"
python3 -B stage_fresh.py "$out/fresh_runner"
python3 -B stage_native.py short "$out/fresh_runner" "$out/fresh_native"
docker run --rm --runtime=runc --network none --pull=never --ipc=private --cpus 1 --memory 6g \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$project/models/int8/tokenizer.json,target=/tok.json,readonly" \
  -v "$PWD:/src:ro" -v "$out/short_assets:/assets:ro" \
  -v "$out/short_inputs:/first:ro" -v "$out:/out:rw" \
  -w /src --entrypoint /usr/bin/nice "$image" -n 15 python3 -B -u fresh_inputs.py \
  /assets /tok.json /first /out/fresh
cmp "$out/fresh/manifest.json" diagnostics/fresh/manifest.json

for start in 0 8; do
    blocks=()
    for ((i=start;i<start+8;i++)); do
        blocks+=("$(printf 'block%02d.json' "$i")")
    done
    tag="fresh_native_$start"
    run_case "$tag" "$out/fresh_native/native_w8.py" "$out/fresh/manifest.json" \
        --board "$board" --only "${blocks[@]}"
    control=$(field PAIRED "$tag")/native.json
    for ((i=start;i<start+8;i++)); do
        tag="fresh_$i"
        run_case "$tag" "$out/fresh_runner/fresh_live.py" \
            "$out/key_trial/dev_k.json" "$out/value_trial/dev_scale.json" \
            primary "$three" "$six" --mid "$middle" --board "$board" --no-expand \
            --rounds 0 --natural --longbench "$out/fresh/${blocks[i-start]}"
        python3 -B fresh_audit.py --folder "$out/fresh" --block "$i" \
            --native "$control" --candidate "$(field PAIRED "$tag")/c8-result.json"
    done
done
python3 -B fresh_audit.py --folder "$out/fresh"
```

离线复核需有原始 1,024 题的匿名 [W8A8 对照](NATIVE.md)和[固定表摘要](diagnostics/calibrated/fixed.json)，用来检查题目集合互斥、尺度完全一致。运行 `python3 -B fresh_audit.py` 时按两组分别还原统计。这里的 `c8` 采用开发集标定，`native` 采用原生 W8A8，两者都没有改成全模型 BF16。

## SQuAD 后续 512 道新题

[原生记录](diagnostics/fresh/squad.json)和[同题自研结果](diagnostics/fresh)使用 35 篇来源文章。题号和问题未用于此前的精度诊断。各项时延是 512 题的中位数，单位 ms。原生另起进程，速度归因只在同进程两个自研版本之间做。

| 版本 | 严格匹配 | 词级 F1 | Prefill | Decode | 整请求 |
|---|---:|---:|---:|---:|---:|
| 原生 W8A8 | 313/512 | 77.17% | 2,045.03 | 2,126.96 | 4,175.00 |
| 同表 C8 浮点 PV | 318/512 | 77.58% | 1,723.01 | 997.81 | 2,725.94 |
| 分层 PV | 307/512 | 76.26% | 1,605.33 | 997.18 | 2,608.09 |

| 分层 PV 对比 | 新答对 / 新答错 | 严格匹配变化与 95% 区间，百分点 | 词级 F1 变化与 95% 区间，百分点 |
|---|---:|---:|---:|
| 原生 W8A8 | 10 / 16 | −1.17 [−3.23, +0.82] | −0.91 [−2.56, +0.67] |
| 同表 C8 | 13 / 24 | −2.15 [−4.84, +0.43] | −1.32 [−3.37, +0.67] |

同表只切换 PV 后，Prefill 中位数之比 1.073×，全部请求更快。整请求中位数之比为 1.045×，508 题更快。逐题相减后净省时间的中位数为 117.84、−0.01 和 118.08 ms，分别对应 Prefill、Decode 和整请求。任务分数仍低于原生，尤其是相对同表浮点 PV 的严格匹配题数少了 11 题。

每题重新核对两条自研路径的 288 份整层输出。147,456 份的合并 L2 为 0.35506%，最大 0.75740%，没有达到 1% 的张量。累计 760 个块回退，两条路径回退标记一致。最大值在第 02 批、批内索引 15、rank 1、层 0、32K，索引从 0 开始。复核用 `python3 -B fresh_audit.py --mode squad`。

## HotpotQA 后续 512 道新题

[原生记录](diagnostics/fresh/hotpot.json)对应第 08–15 批自研结果。每个问题是一组独立抽样单位。以下按与 SQuAD 相同的方式对齐，单位 ms。

| 版本 | 严格匹配 | 词级 F1 | Prefill | Decode | 整请求 |
|---|---:|---:|---:|---:|---:|
| 原生 W8A8 | 243/512 | 61.49% | 2,041.02 | 2,106.04 | 4,149.31 |
| 同表 C8 浮点 PV | 238/512 | 60.24% | 1,722.64 | 995.38 | 2,720.49 |
| 分层 PV | 236/512 | 59.90% | 1,604.99 | 995.45 | 2,603.83 |

| 分层 PV 对比 | 新答对 / 新答错 | 严格匹配变化与 95% 区间，百分点 | 词级 F1 变化与 95% 区间，百分点 |
|---|---:|---:|---:|
| 原生 W8A8 | 10 / 17 | −1.37 [−3.32, +0.59] | −1.58 [−3.48, +0.24] |
| 同表 C8 | 14 / 16 | −0.39 [−2.54, +1.56] | −0.34 [−2.44, +1.73] |

只切换 PV 后，Prefill 为 1.073×，全部请求更快。整请求为 1.045×，505/512 题更快。按题配对，Prefill、Decode、整请求节省时间的中位数分别为 117.64、−0.07、117.33 ms。与原生 W8A8 相差的 7 题里，同表 C8 的答对数已比原生少 5 题。分层版再少 2 题。三者有答对和答错互换，这些净差不对应固定的七道题。

147,456 份输出合并 L2 为 0.34686%，最大 0.58070%，无张量达到 1%。556 个块回退，回退标记一致。最大值在第 14 批、索引 38、rank 1、层 0、32K。复核用 `python3 -B fresh_audit.py --mode hotpot`。

## 两组新题结论

分层版在两组新题上的严格匹配率和词级 F1 都略低于原生 W8A8，差值约为 0.91–1.58 个百分点。配对区间包含零，也容许一定幅度的退化。算子精度和 Prefill 改善可复现，尚不能据此确认任务表现与原生 W8A8 等效。相同标定下，SQuAD 的分数变化更集中在 PV 这一步，HotpotQA 的差异更多出现在更换 PV 之前。后者涉及缓存、其他算子和跨进程差异，不能由该对照进一步定位。
