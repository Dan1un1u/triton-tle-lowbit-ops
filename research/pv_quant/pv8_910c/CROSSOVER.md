# 固定分层 PV 下同时更换 K、V 静态尺度

[同题 K 对照](KEY.md)复用了发现差距的 SQuAD 子集。这里另外指定一组此前未用于本项选择的问题，检查两张尺度表一起更换后，模型在新输入上能否保留答题和速度。这是探索性补充。原分层方案在全部 1,024 道短答上的主要结果照常计分。

## 预先指定的比较

- 从短答的 HotpotQA 部分选第 11 组（`block11.json`），即按组号 08–15 排列的第 4 组，共 64 题。保留全部问题。选择时尚未获取该组模型的输出。前面的 SQuAD 和 HotpotQA 第 08 组结果已知，不能将整套实验当作盲测。
- `stock_kv` 和 `dev_kv` 都用同一套分层 PV、同一套 INT8 QK、同一份 W8A8 权重与 Decode 图。前者用进程启动时获得的 K、V 尺度，后者用同一篇独立开发长文产生的两张表。每请求先同步，切换原位置上的两张表，使用前后核对相同地址和实际数值。两表作用于当前请求的 Prefill 和 Decode。量化机制、布局和恢复方法不变。
- 每条输入用预定顺序交替跑两次自然生成，按与[主短答测试](SHORT_QA.md)相同的规则对比严格匹配率、词级 F1 和同题翻转。以问题为单位配对重抽样 5,000 次。每个 rank 可核查三段合计 144 次派发和 127 次图重放。只报告请求计时，切表开销与第三次逐层检查都在计时外。
- 第三次将开发集表同时给冻结浮点 PV 和分层 PV，固定同层输入，检查每题 288 个完整输出，各自与浮点 PV 输出比较。逐层门槛为相对 L2 小于 1%。此项不比较两张表本身，也不代替真实任务质量。

## 复跑

沿用 [短答](SHORT_QA.md)、[V 标定](CONTROLS.md)、[K 标定](KEY.md)的环境和目录。

```bash
run_case both11 "$run_short/both_live.py" "$out/key_trial/dev_k.json" \
  "$out/value_trial/dev_scale.json" primary "$three" "$six" --mid "$middle" \
  --board "$board" --no-expand --rounds 0 --natural --longbench "$data_short/block11.json"
python3 -B both_audit.py --out "$out/both_scale.json" --manifest "$data_short/manifest.json" \
  --candidate "$(field PAIRED both11)/c8-result.json" --bf16 "${bfs[11]}"
```

额外对照只使用上述两张固定表，不读取评测数据拟合新尺度。保留压缩的统计和表摘要，不包含实机激活或原始文本。
