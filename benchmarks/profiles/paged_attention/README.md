# 分页 Attention 调优配置升级

这两份配置用于 Qwen3 的通用分页 Prefill。每块有 8,192 个新 query，块末的 KV 长度分别为 8,192、16,384、24,576、32,768。两端复用各自历史实验的数值合同，BF16 输出，计时从投影后 QKV 的定标与写页到 Attention 输出。

| 配置 | 数值与布局 |
| --- | --- |
| [昇腾 910C](ascend_910c.json) | 实验性 INT8 PV，128 个 key 一组定标，复用 V 的分块求和 |
| [天垓 150](tiangai150.json) | 浮点 PV，V 使用逐 token 尺度 |

配置只在通用 Attention 的匹配分支使用。昇腾 C8 的封存整模采用专用路径。S5000 的正式 8K chunk 复跑脚本会清除该环境变量。此处记录的图重放时延对应表中的独立算子实验。[S5000 封存启动配置](https://github.com/Dan1un1u/triton-tle-lowbit-ops/blob/1f351d74bddf686d84781c1a196fc4a698fc8122/backends/mthreads_s5000/tools/replay-8k.py)

## 升级已有服务

更新代码后，旧文件的源码指纹会失效。指定了配置的进程第一次遇到目标不匹配时会报告文件名和变更字段，并沿用调用方传入的分块。指纹会统一 Windows 与 Linux 的换行格式。目标匹配但尚未测过的形状也会沿用调用方的分块。

从与所装 wheel 对应的 Git 提交取出本目录的 JSON，选对设备后只读挂入容器，把 `FLAGOS_TLE_PAGED_TUNING` 设为**容器内绝对路径**。设备型号、软件版本或 kernel 指纹发生变化时，在目标容器重新调优。进程会缓存读取过的配置；更换配置后请重启 worker 并重新捕获图，已捕获的图会继续使用原先的分块。

## 在目标卡复跑

从仓库根目录执行。选对应平台的一行设置设备和搜索参数，给输出文件使用新路径。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# 910C
device=npu:0; opts=(--block-queries 64 --block-keys 128 --reuse-value-sums)
# 天垓 150
# device=cuda:0; opts=(--block-queries 128 --block-keys 64 --fp16-pv)

common=(--device "$device" --operator attention --paged --graph --queries 8192 --keys 32768 --include-kv-update)
profile="$PWD/prefill-tiles-new.json"
python3 -m lowbit_ops.validation.attention_benchmark "${common[@]}" "${opts[@]}" \
  --autotune --tune-contexts 32768 8192 16384 24576 --warmup 2 --repeats 9 --output "$profile"

python3 -m lowbit_ops.validation.attention_benchmark "${common[@]}" "${opts[@]}" \
  --verify-tuning "$profile" --full-reference --warmup 3 --repeats 11 --output "$PWD/verified32k.json"
```

第二条命令通过公共入口加载配置，捕获两张图，交替重放调用方默认分块与已选分块。它检查捕获时传给 Attention 的七项启动参数，记录实际发射的 Triton kernel、Q/K 分块、KV 分段和流水级数，核对输出与显式使用同一分块的结果逐项一致，并对全量 PyTorch 同合同参考检查相对 L2 < 1%。配置失配或未命中形状会导致验证失败。

## 32K 尾块的图重放实测

同一张卡上预热 3 轮，再交替重放两张图各 11 次。下表为中位数。输入已完成投影，计入 Q 定标、KV 写页和 Attention 输出。

| 平台 | 捕获的 Q × K 分块 | 调用方分块 | 加载配置 | 全量相对 L2 |
| --- | --- | ---: | ---: | ---: |
| 昇腾 910C | 64 × 128，1 级流水 | 111.34 ms | 111.35 ms | 0.01819% |
| 天垓 150 | 256 × 128，1 级流水 | 150.17 ms | 42.67 ms | 0.00543% |

天垓的已选配置还在一组 8 个 query 头间复用 KV，每 8,192 个 key 分一段。两端均在图捕获时确认所选 kernel 的实际启动参数，并验证重放输出与显式选用相同 tile 的输出逐项一致。[两端原始重放记录](../../../docs/validation/paged-prefill-32k-20261211.json)
