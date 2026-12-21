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
