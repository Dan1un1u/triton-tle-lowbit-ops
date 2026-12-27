# P800 独立上下文验证

先读 [研究报告](../REPORT.md) 和 [P800 交接手册](../../../docs/p800-owner-quickstart.md)，复用仓库的工作负载、镜像、单卡、模型和设备检查。这里测试的是与 32K 同一份图和 KV 池的 1、2、3、4 个完整 8K 块。每个请求独立完成 128 个输出，不能从一次 32K Prefill 截取时间代替短请求。最大模型长度固定 32,896，页长 128，物理容量 260 页，并发 1，关闭前缀缓存，TP=1，vLLM FULL_DECODE_ONLY。Prefill 按块执行，Decode 每条请求重放 127 次图。

## 输入与计时

- 固定轨迹先核对每个前缀 token 的 SHA-256，强制同一条 128 token 轨迹，核对图重放、调度次数和实调算子。每轮四档各一条，轮换起点、轮换顺序，九轮取中位数。自研额外运行路由 stock，比较 Attention 必须使用独立目录中各自的 candidate。
- 自然生成采用天垓的 Hotpot、SQuAD 和多字段检索题，比例 2:1:1。所有题先固定选择再运行。保留全部源文档、文档相对顺序、问题和答案，按固定优先级减少干扰文档。只允许截短末尾用于填充的干扰文档，检索题的八个位置随总长度等比例缩放。32K 版本逐题与原 384 个输入哈希对齐。生成固定 128 步，评分只到首个 EOS，不强制输出。四个长度回答同一题应视为配对样本。不得将 384 题的四个版本当成 1,536 道独立新题。
- 计时和完整 logits 验证分开进程执行。固定轨迹的输出 token 相同只证明轨迹一致。跨二进制数值等价还要逐请求核对物理页序、全部 128 行 logits 散列及分支覆盖。比较自然生成时，报告逐任务命中率的等权宏平均、每题得分变化和预填充、解码、整请求的各自均值。
- XProfiler 在独立进程采集。按实际顺序定位每一层的 Attention。窗口中硬件事件有交叠就拒收，未覆盖时间单列。对调度或等待的归因还需要进一步的因果对照。

## 复跑方式

先在本地准备与 [主试验](../REPORT.md) 相同的环境变量，包括 `PV_PAGES_DIR`（实机页快照）和 `PV_CASES`（题集与天垓评分脚本）。所有候选目录必须是该操作者的新目录，同一对照内的所有组必须选同一张空闲物理卡。每次运行先完成独立 prepare 和原口径 32K 复跑。示例中的路径变量 `OUT` 指向本轮个人目录。

```bash
set -euo pipefail
R=research/pv_p800
S="$R/prefix_study"
export P800_TIMEOUT_SECONDS=14400
for arm in bf16 w8a8 early-flags prefix-stream; do
    python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" prepare
    python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" fixed
    if [[ $arm == early-flags || $arm == prefix-stream ]]; then
        python3 -B "$R/replay_case.py" "$arm" "$OUT/$arm" boundary
    fi
    bash "$S/lengths.sh" "$OUT/$arm" length_fixed 9
done
```

所有额外试验使用唯一的 length_ 开头标签，保留原 run/results。命令末尾参数可选择单独的 profile、logits 或自然生成的每档题量（48、96、192、384）。固定轨迹与自然生成的原始结果不混合。

```bash
for arm in early-flags prefix-stream; do
    bash "$S/lengths.sh" "$OUT/$arm" length_check 1 logits
done
python3 -B "$S/prefix_logits.py" compare "$OUT/early-flags/run/results/length_check.json" "$OUT/prefix-stream/run/results/length_check.json"
for arm in bf16 w8a8 prefix-stream; do
    bash "$S/lengths.sh" "$OUT/$arm" length_qa 1 384
done
```
