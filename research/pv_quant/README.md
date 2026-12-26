# 天垓 150 的 Prefill PV 量化实验

**当前版本为 `full_block127`。** 阅读[天垓负责人手册](../../docs/tiangai150-owner-quickstart.md)、[384 题同板对照](STAGE_32K.md)及[动态 KV 与中心化](BLOCK_V.md)。封存复跑与开发分别使用 `bash research/pv_quant/stage_run.sh reproduce` 和 `develop`。

下文及 [full_select 实验](WINDOWS.md) 保留旧路线，旧版实验名称不代表当前开发基线。

[第一阶段实验](ONLINE_PV.md) 介绍保护页、INT8 内页、预取和归一化。[replay_online.sh](replay_online.sh) 从冻结代码导出独立副本进行验证。

## 早期实验 · 2026-12-17

基于天垓冻结交接提交 `3a9fe8294e7a8cf4093a332083e8f65a12136090`。保持 Qwen3-30B-A3B-Instruct-2507 W8A8 的逐 token、逐头 INT8 Q/K/V 及其 scale，不改 Decode。结果在 [measurements.json](measurements.json)。暂留 BF16 PV。

## 测了什么

* 原版在一板两 die 0、1 上采集。TP=2，输入 32768，8K 分块，输出 128。vLLM FULL_DECODE_ONLY，两轮各 rank 都重放 127 次 Decode 图。Prefill 为 4.310 s，Decode 为 1.843 s，整请求为 6.163 s。24K 和 32K 每个 rank 各命中 48 层且零回退。这组数据只核对冻结路径。
* 在验证请求中保存分组后的 Q、分页后 K/V、尺度和冻结版抽样输出。每个 rank 每层保留 18 个 query 位置，7 层另存完整的 8192 个 query。主核实用 Q512×K128，Q512 含同一 KV 头下 64 个 token 的 8 个查询头。冻结版的主核输出在每份回放的 18 个位置均与采集值逐位一致。
* 独立图回放在同一个空闲 die 2 上串行重放两份 rank 数据。输入从已按逻辑页摆好的 Q/K/V 开始，包含 QK、定标、浮点指数与分母、PV、归一化、BF16 输出和回退检查及重算入口。任何触发重算的样本都需另做参考。本轮均未触发。两边均排除 Q/K/V 写页、整理和范围门限的生成。BF16 V 的展开、INT8 V 的页和与偏置预计算也在图外。不能直接比较历史全边界 14.542 ms，不能从这里推算整模收益。
* 每配置预热 4 轮，每配置计时 16 次，逐轮反转执行顺序，用设备事件取中位数。下表的 14 份输入覆盖层 0、8、16、24、32、40、47 和两个 rank。报告这 14 个中位数的中位数。

|32K 尾块，8192 新 query|耗时 ms|相对冻结版|编译器 n_spills|
|---|---:|---:|---:|
|冻结 BF16 PV|20.226|1.000×|0|
|每页 256 码，FMA 取整，行重排|23.920|0.846×|35|
|再将零点补偿作为 INT32 初始累加值|23.446|0.863×|32|

## 计算合同和误差

令 w 为完成因果遮罩后、归一化前的指数权重，V = V8 × sV。保留浮点分母 sum(w)。对每个查询行、每 128 个 key，计算 t = w × sV，步长 a = max(max(t), 1e-30) / 255。P 码为 round(t/a) − 128，实际矩阵乘使用有符号 INT8 × INT8。以 128 × sum(V8) 初始化每页 INT32 累加值，乘积转 FP32 乘 a 后累加，最后除分母并写 BF16。尾页 mask 的权重为 0，编码后为 −128，补偿包含尾页全部位置。

* 同实现检查用 PyTorch 和相同的量化输入、页尺度与取整规则。用等价的无符号码乘 V8，FP32 足以精确表示该页的整数积和，最终转 BF16。每份 18 个位置 × 16 头，14 份抽样相对 L2 最高 0.0116%。尚未全量对拍 PyTorch。
* 另比较 14 份完整输出与冻结 BF16 PV，按平方误差与参考能量汇总的相对 L2 为 0.675%，单份最高 1.061%（层 16，rank 0）。这是算法差异，与上述实现校验分开。没有测试模型任务得分。
* CPU 扫描使用稳定浮点 Softmax 和原始 INT8 Q/K/V 恢复的浮点 V 作为算法对照。7 层选前 9 个采样位置，余下 41 层选另外 9 个位置。32K 的 41 层共 11808 行，旧三页探测加固定 127 码方案保留原 KV 时为 47.58%，每页折入 V 尺度并用 256 码为 0.637%，后者行误差 P99 为 2.12%。24K 对应为 0.633%。历史旧版重编码 K/V 的模拟只作归因，未逐位模拟旧版融合指令。
* 32K 另给每行峰值最高的若干页独立尺度，其余页共享一个尺度。在预知准确峰值及排序的条件下，0、8、16、32、64 个例外页的误差依次为 20.47%、2.43%、1.54%、1.07%、0.81%。这些数字只评估数值，没有计时。

## 决策依据

层 16 两份 32K 回放中，整行共享尺度、推迟到末尾统一恢复时，重排 P 的 16 行内顺序，匹配第二次矩阵乘，主核从 23.52–23.53 ms 降至 14.57 ms，n_spills 从 22 降至 0。整行峰值由额外一次遍历提前给出，计时排除了这一步。即使如此，完整输出相对冻结版仍偏离 21.53% 和 30.99%。这个对照仅证明布局和延迟恢复值得关注。逐页版需要同时保持每页 INT32 积和跨页 FP32 累加，重排后仍有溢出。Q256 虽消除溢出却增至约 36 ms。不能把全部损失归因于寄存器。

下一步优先尝试按页峰值的数量级共享少量尺度，比较每行所需的累加器数、寄存器溢出和实际时延。进入整模前还需补齐页整理与偏置生成开销。

## 复跑

在天垓宿主机上将本目录的脚本拷贝到新的空目录。使用原交接镜像与 overlay。先确认卡空闲。采集脚本默认从旧验证仓库导出冻结提交，路径可按宿主机调整。已有采集数据时直接执行后面的步骤。

```bash
FLAGOS_T150_DEVICES=0,1 bash capture.sh
# 新采集时将下面两个变量改为本轮导出路径与脚本打印的 capture 路径
export PV_SOURCE=/data1/flagos-qwen3-tiangai150/reports/pvshare-PQSdSMCb/repo
export PV_INPUTS=/data1/flagos-qwen3-tiangai150/reports/pvshare-pqsdsmcb-capture
for f in screen exceptions; do
  docker run --rm --pull=never --network none --cpus=8 --shm-size 1g \
    -v "$PWD:/job:ro" -v "$PV_INPUTS:/fixtures:ro" --entrypoint python3 \
    f7ca2198aa97 -u /job/$f.py > "$f.log"
done
export PV_DIE=2
args=()
for layer in 16 0 8 24 32 40 47; do
  args+=(32768,0,$layer 32768,1,$layer)
done
bash trial.sh verify "${args[@]}" > verify.log
for suite in graph oracle perm; do
  bash trial.sh "$suite" 32768,0,16 32768,1,16 24576,0,16 24576,1,16 > "$suite.log"
done
bash trial.sh tiles 32768,0,16 32768,1,16 > tiles.log
```

`trial.py` 只在临时容器内基于上述冻结源码生成变体。graph 是基础精度对照，tiles 改分块和加载，oracle 预给整行峰值，perm 检查行排列，verify 为扩大样本后的逐页对照。宿主机 reports 下本轮各目录后缀分别是 pvshare-bTEF88r9、pvshare-2PyDtI3H、pvshare-q0Zgt2jt、pvshare-Sxj0m1Gf、pvshare-Wrhk6tgU。CPU 两组在 pvshare-mabvfgJO 与 pvshare-Qwhd5sp5。原始模型激活仅留在服务器。
