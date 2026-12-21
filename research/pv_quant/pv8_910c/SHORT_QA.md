# 32K 短答案补充验证

## 目的与顺序

LongBench v2 适合检查长文理解，但部分自由生成结果在 128 个 token 之内尚未写到选项。为判断精度变化是否也出现在一次就能回答的问题上，在检查了六页版首轮和反序复测之后，再另取两组独立数据。分层规则只用一篇未计分的文章校准。整理这套补充协议时，尚未在这些问题上比较任何候选。两组问答分别给分，保留原先的 LongBench v2 主结果。

最初按固定六页版设计补充验证。分层版通过长文逐层检查后也纳入对照，沿用固定名单。两次 W8A8 比较各有同进程的 C8 对照，两版不得混用对照时延。禁止根据单个问题、答案或分数切换路径。主比较使用同板相同请求的冻结 C8 与新 PV，原始 BF16 在同板独立运行。每个请求均独立贪心生成 128 个 token，计分截到第一个消息结束符。两个 W8A8 分支交替改变先后次序。每道题还做一次同输入逐层检查，覆盖 48 层 × 2 个 rank × 3 个长度，向下一层传递冻结输出。

## 数据与构造

选用 [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) 和 [HotpotQA](https://hotpotqa.github.io/) 公开开发集，参考 [RULER 的长文问答构造](https://github.com/NVIDIA/RULER/blob/main/scripts/data/synthetic/qa.py)。本实验的选择、上下文长度、提示与评分在本项目内定义，分数不对应上述项目的官方榜单。两份原始数据的下载来源见 [RULER 下载脚本](https://github.com/NVIDIA/RULER/blob/main/scripts/data/synthetic/json/download_qa_dataset.sh)。保留各数据集的许可与署名要求，仓库只收录代码和不含问题、原文及回答的统计。

- SQuAD 选取有答案的问题。先按固定哈希每段取一题，再按另一固定哈希取 512 个不同段落。每题保留原段落和全部标注答案。同一篇文章可能多次出现。32K 输入含 174 至 205 个完整段落，中位数 187。
- HotpotQA 从带干扰段落的开发集按固定哈希取 512 题，保留题目对应的所有原始段落，包括干扰信息。32K 输入含 214 至 269 个完整段落，中位数 243。
- 从同一数据集的其他标题中取段落填充，每个问题使用单独且确定的乱序。必要时只截断最后一个填充段落，题目和全部原始段落完整。原始段落起始位置的中位数分别为 16,125 和 16,221。问题在末尾，提示要求只给简短答案。段落按模型分词后拼接，共 32,768 个 token，未向模型提供标准答案。
- 批次文件按每组 64 题、总计 16 组固定，记录生成脚本、词表、原数据与每个输入文件的摘要。生成清单 SHA-256 为 `3003f4f2990d754d8529595b9eb136f01e23d1280a24d8e903938a163a65b9b1`。

## 评分

严格匹配 EM 与词级 F1 同时报。先将回答和参考转为小写，去掉英文标点、冠词，合并空白。完整规范化回答需要与某个参考相同才算答对。多参考各自取最高分，重复词按重合次数计算。若 yes、no、noanswer 之一与参考不一致，F1 记零。不会因为回答里刚好含有答案子串就算对，不裁掉解释。方法参考 [HotpotQA 评测代码](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)，这里只看回答，不评价支持句定位。

比较同题配对得分之差，做 5,000 轮有放回抽样，报告双侧 95% 百分位区间。SQuAD 以文章为单位整组抽样，共 35 组。HotpotQA 以题目为单位抽样。合计分对两组等权，每次抽样也保持同样的权重。区间描述此协议下的样本不确定性，不能覆盖所有长文分布或证明严格等效。重复出现的填充段落可能引入额外相关性。

## 实机复跑

在 [RUNBOOK](RUNBOOK.md) 已准备好的同一 Bash 会话中执行。使用不同的空目录保存新结果。运行前保留 Python 断言。使用系统 Python 负责准备任务，在已有的隔离容器中构造输入。如果前面的手册没有定义 image，请在下方使用同一个已核验镜像。三页和六页对应的运行目录 three、six 与 middle 见[分层版](MIXED.md)。

```bash
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
mkdir -m 700 "$out/short_assets"
# 将以下两个文件放入 short_assets 并按旁边的名称保存，脚本检查内容摘要
# https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json   squad.json
# https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json   hotpot.json
python3 -B stage_short_qa.py "$out/short_runner"
docker run --rm --runtime=runc --network none --pull=never --ipc=private \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$project/models/int8/tokenizer.json:/tok.json:ro" \
  -v "$PWD:/src:ro" -v "$out/short_assets:/assets:ro" -v "$out:/out:rw" \
  -w /src --entrypoint /usr/bin/nice "$image" -n 15 python3 -u prepare_short_qa.py \
  /assets /tok.json /out/short_inputs
run_short="$out/short_runner"
data_short="$out/short_inputs"
bfs=()
pv=()
mx=()
for file in "$data_short"/block*.json; do
    key="short_$(basename "$file" .json)"
    run_case "bf_$key" "$run_short/float_control.py" "$data_short/manifest.json" \
      --board "$board" --only "$(basename "$file")"
    bfs+=("$(field PAIRED "bf_$key")/bf16.json")
    run_case "$key" "$run_short/live.py" "$tail_work" --mid "$mid_work" \
      --board "$board" --no-expand --rounds 0 --natural --longbench "$file"
    pv+=("$(field PAIRED "$key")/c8-result.json")
    run_case "mix_$key" "$run_short/mixed_depth.py" primary "$three" "$six" --mid "$middle" \
        --board "$board" --no-expand --rounds 0 --natural --longbench "$file"
    mx+=("$(field PAIRED "mix_$key")/c8-result.json")
done
python3 -B short_audit.py --manifest "$data_short/manifest.json" --bf "${bfs[@]}" \
  --pv "${pv[@]}" --out "$out/short_results/short"
python3 -B short_audit.py --manifest "$data_short/manifest.json" --bf "${bfs[@]}" \
  --pv "${mx[@]}" --out "$out/short_results/layerqa" --mixed
python3 -B short_pairs.py --root "$out/short_results" --bf "${bfs[@]}" \
  --six "${pv[@]}" --mixed "${mx[@]}"
```

`--longbench` 只借用原有的固定长度多任务入口。新建的私有目录使用短答案的输入检查和评分函数，模型、C8 与候选计算保持原样。结果汇总使用 Python 3.10 及以上和 NumPy。在已有证据目录上复核可直接用 `python3 -B short_audit.py`。若更换编译产物、设备编号或版本，需要先按复跑方法生成同一批实验的 `evidence/run.json`，不能把本次记录当成新的校验对象。

## 原进程标定下的分层版

[首轮匿名短答](diagnostics/layerqa/score.csv)对应[原生 W8A8 的首轮对照](NATIVE.md)。同一个自研进程内由冻结 C8 向下传播的[逐层误差](diagnostics/layerqa/layers.csv.gz)覆盖两个 rank、48 层和三个上下文。每个任务组各有 147,456 份完整张量。

| 题库 | 同进程 C8 正确数 | 分层 PV 正确数 | 新答对 / 新答错 | 合并相对 L2 | 最大张量 L2 |
|---|---:|---:|---:|---:|---:|
| SQuAD | 268 | 273 | 20 / 15 | 0.3577% | 0.6476% |
| HotpotQA | 224 | 230 | 14 / 8 | 0.3475% | 0.5289% |

全部 294,912 份都低于 1%，合并 L2 为 0.3525%。最大值出现在第 00 组索引 28、rank 1、层 0 的 32K 尾块。候选有 1,678 个块触发异常回退，和对照的标记一致。两组匹配率变化的配对区间都跨零。检查这份证据时，执行 `python3 -B short_audit.py --out diagnostics/layerqa`。

## 固定六页和分层方案的配对复核

[固定六页版](diagnostics/short/score.csv)在 16K 保护三页，24K 和 32K 均保护六页。分层版仅在部分层保护六页。两次运行均按各自进程的原标定执行。每个进程内的 C8 和候选按同一题配对。两个启动之间只比较各自的加速效果，不能把正确题数的差异全归于保护页数。

| 方案 | SQuAD 严格匹配，C8 → 候选 | HotpotQA 严格匹配，C8 → 候选 | 最大张量 L2 | Prefill 配对净省 | 整请求配对净省 |
|---|---:|---:|---:|---:|---:|
| 长段固定六页 | 275 → 277 | 230 → 231 | 0.6145% | 100.20 ms | 100.03 ms |
| 按层三页或六页 | 268 → 273 | 224 → 230 | 0.6476% | 118.13 ms | 118.03 ms |

每行独立检查 294,912 份张量，越过或达到 1% 的数量均为零。每次运行的 1,024 题 Prefill 都比各自的 C8 更快。分层版的 Prefill 中位数由 1,724.30 ms 降到 1,606.24 ms，整请求由 2,728.38 ms 降到 2,611.15 ms，1,009/1,024 题整请求更快。Decode 配对净省中位数为 0.14 ms。

[同题核对表](diagnostics/layerqa/paired.csv)显示，即使两次都只看原标定的 C8，也只有 833/1,024 题的答案摘要相同，65 题严格匹配的判断发生变化。两个进程各自内部换用候选时则均有 57 题判断变化。这里的跨进程差异足以影响对两个候选的排序。后续用[同一静态表](STATIC_KV.md)隔离 PV 的影响，以[同检查点原生 W8A8](W8A8.md)评价整体任务表现。

复核固定六页与两轮配对可在本目录依次执行 `python3 -B short_audit.py` 和 `python3 -B short_pairs.py`。
