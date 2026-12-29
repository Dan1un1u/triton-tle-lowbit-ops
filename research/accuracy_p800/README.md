# 昆仑芯 P800 整模精度归因

实验基点为 [54aa4872](https://github.com/Dan1un1u/triton-tle-lowbit-ops/commit/54aa487248797be5b281862ea83fb8459fafc0c9)，仅新增研究目录。沿用[正式交接手册](../../docs/p800-owner-quickstart.md)选择一张空闲卡、核对设备文件与物理卡、配置环境并复跑三套固定轨迹。以新目录保存 `bf16`、`w8a8`、`custom` 的结果。若设备实际发生变化，整组重做。[诊断设计](PROTOCOL.md)列出预先约定的指标和排除规则。

## 处理组

| 代号 | 权重与前向路径 | Attention 与用途 |
|---|---|---|
| A | 厂商整模，BF16 | 厂商 BF16 |
| X | 厂商 W8A8 投影及配套输入 Norm，路由专家和算子恢复 BF16 | 厂商 BF16 |
| Y | 厂商 W8A8 路由专家，投影、输入 Norm 和相应算子恢复 BF16 | 厂商 BF16 |
| H / O | 厂商仅保留 W8A8 的 QKV 与配套输入 Norm，或仅保留 W8A8 的 O 投影 | 厂商 BF16 |
| J / K | 在 H / O 基础上把专家也换成厂商 W8A8 | 厂商 BF16 |
| B | 厂商原生 W8A8 | 厂商 BF16 |
| N | 自研 Norm、RoPE、路由和运行框架，官方 W8A8 投影及专家 | 厂商 BF16，Prefill 和 Decode |
| M | 相对 N 恢复自研 W8A8 投影 | 厂商 BF16，Prefill 和 Decode |
| C | 自研专家、Norm、投影与派发 | 厂商 BF16，Prefill 和 Decode |
| P | 同 C | 厂商 BF16 Prefill，自研 Decode |
| V | 同 P | 仅 Prefill V 换为自研实际 KV 缓存展开值，保留厂商浮点矩阵乘 |
| Q | 同 P | 在 V 的基础上，使用 Q/K 量化再恢复的值，仍为厂商浮点矩阵乘。仅测输入表示误差 |
| D | 同 P | 自研实际 INT8 QK，分段稳定浮点 Softmax，FP16 PV |
| E | 同 P | 生产指数实现、保护和归并，P127 面板数清零 |
| F | 同 P | 原样 prefix-live-local 和混合 PV |

N、M、C、P、V、Q、D 是数值干预。它们保留生产路径作为影子计算以保留图、路由与缓存，然后用对照输出覆盖 Attention。它们的运行时间包含双重计算，不能作为候选时延。Q 到 D 还改变 QK 的矩阵计算、分段和 PV 精度。D 到 E 包含分段、归一化、保护和矩阵写回变化。须结合相同激活的数值回放解释，不能直接把差值都记到 exp 或 QK 头上。X、Y 是替换一组权重与该组官方算子后的反事实。配对估计可以看条件效应及交互。

## 诊断集复跑

在项目根目录运行。使用 Python 3.10 及以上，实验结果仅写入个人目录。将 `run` 设为已过正式验证的目录。下面的路径名同时是检查日志时的约定。已存在的目录不会被覆盖。

~~~bash
set -euo pipefail
umask 077
b=benchmarks/kunlun_p800
u=research/accuracy_p800
bash "$b/quality.sh" prepare "$inputs/qa" "$run/diag"
bash "$u/assembly.sh" "$run/custom" "$run/asm"
bash "$u/run.sh" "$run/custom" "$run/ef" "$run/diag" EF --repeat 8 --rotate 8 >"$run/ef.log" 2>&1
for arm in A B X Y C P V Q D; do
    src=custom
    case "$arm" in A) src=bf16 ;; B|X|Y) src=w8a8 ;; esac
    bash "$u/run.sh" "$run/$src" "$run/$arm" "$run/diag" "$arm" >"$run/$arm.log" 2>&1
done
bash "$u/zero_tail.sh" "$run/custom" "$run/zero"
python3 -B "$u/export.py" "$run/diagnostic" "$run/custom" "$run"/{ef,A,B,X,Y,C,P,V,Q,D}
python3 -B "$u/analyse.py" "$run/diagnostic"
~~~

`--n 4` 用于快速联通检查。`--ids 路径` 指定诊断索引列表，四个一组，顺序必须保留物理页位置。日常检查还可运行 `python3 -B "$u/stats.py"` 查看 20261229 逐题翻转。分析脚本需要 NumPy，可在本机对脱敏后的结果运行。原始权重、题目、token、激活、硬件 UUID 和 Docker 日志保留在服务器私有目录。发布 CSV 仅含匿名序号、摘要、低维评分与计时。
