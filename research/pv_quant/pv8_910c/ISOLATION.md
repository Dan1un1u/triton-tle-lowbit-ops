# 单独检查 Prefill Attention 对答题的影响

前 384 道 SQuAD 长文短答中，原始 BF16、原生 W8A8、冻结 C8、分层 PV 分别答对 252、250、206、208 道。新 PV 的净差远小于 C8 与原生 W8A8 的差距。本检查是在看到这些结果后增加的诊断。选取[上游对照](CONTROLS.md)中 SQuAD 的首组和末组，每组 64 道，全部保留，不按正误、长度或波动挑题。

## 固定输入和解码

每道题在同一进程交替跑四路。保留同一 W8A8 权重、C8 的投影、MoE、缓存准备、采样、arg_cache、两个 rank 的 127 次 Decode 图重放和每层的原始 8K 输出。每次运行都产生自己的上游状态和回答。分数的参考另取[原生对照](NATIVE.md)及原始 BF16 的同题首轮。

| 路径 | 16K、24K、32K 三段交给下一层的 Attention 输出 |
|---|---|
| c8 | 冻结 C8 的 INT8 QK、浮点 Softmax 和 BF16 PV |
| bf | 由相同投影重新计算浮点 Q/K Norm、RoPE，使用原始 BF16 Q、K、V 调用原生 Attention |
| k | 同 bf，仅把 K 换成从 C8 页面的 INT8 码和逐通道尺度恢复的 BF16 |
| kv | 同 k，V 也从 C8 的 INT8 缓存恢复 |

三条诊断路径仍运行冻结 C8，并使用独立的原生 BF16 缓存做第二次 Attention。为保证历史页一致，首 8K 在诊断时另做一次写页，保留真正的首块输出。Decode 使用各自运行中由 C8 按相同规则生成的 INT8 缓存。后续层会收到变化的隐藏状态，缓存的实际数值可以变化。**这组重复计算的时延不作性能比较。**

同进程 bf 和 c8 的差异反映三段 Prefill Attention 整体替换。k 对 bf、kv 对 k 检查沿用相同浮点算术时引入 K、V 恢复误差的影响。c8 对 kv 仍然包含 Q 的生成和量化、QK 的实际计算与定标、Softmax、PV、在线归约等，不能单独归因给其中任何一步。跨进程原生 W8A8 与 bf 仍有投影、路由、缓存、Decode 等多项差别。

## 对照与核验

四题预试中三种替换各核对 18 份探针，抽检误差最大为 0.1732%。正式运行前用这次代码生成物的摘要固定四个文件。预试不计入正式结果。

每组的第一道题分别在层索引 0、2、47，两个 rank、三个长度、三种替换方式采样。每份检查块内第 0、4095、8191 行，覆盖全部查询头，在 CPU 用 PyTorch FP32 按因果范围重算后转 BF16。它用于确认替换的算术和缓存可见性，不能代替对分层 PV 的全张量检查。两组正式结果不重复计入试运行。每题每个实现都核对全部 48 层、四个分块的控制记录和两个 rank 的 127 次图重放。统计以原文为单位整组重抽样 5,000 次。

在短答及原生 W8A8 的同一复跑会话中，沿用 [CONTROLS](CONTROLS.md) 生成的独立三页副本和 `old_middle`。离线核验用 `python3 -B isolation_audit.py`。

```bash
isolate=()
for n in 0 7; do
    k=$(printf '%02d' "$n")
    run_case "iso_$k" "$run_three/prefill_isolation.py" "$three" --mid "$old_middle" \
        --board "$board" --no-expand --rounds 0 --natural --longbench "$data_short/block$k.json"
    isolate+=("$(field PAIRED "iso_$k")/c8-result.json")
done
python3 -B isolation_audit.py --out "$out/isolation.json" --native "$(native_file native_short_a)" \
    --bf16 "${bfs[0]}" "${bfs[7]}" --runs "${isolate[@]}"
```
