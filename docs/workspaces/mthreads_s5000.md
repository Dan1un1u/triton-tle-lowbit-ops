# S5000 · R44 Attention

A 和 B 分别是 `--baseline` 和 `--develop` 导出目录。无 Git 的服务器仅省略 `src/.git`，不要漏掉隐藏文件或转换换行。`ARCHIVE.md` 用于查询依赖和正式评测，无需重新检出旧分支。

在主仓 `src/lowbit_ops/backends/mthreads_s5000/r44` 修改 `generate.py` 和相关生成器。若更改名称，stage 时附加 `--variant 完整名称`，如在 R44 名称中的 `-k3-v3-` 后追加已支持的 `kfence2-`。当前 join 模板要求 K 和 V 流水级数相同，`k3-v2` 会在编译时触发断言。它只改变 FP8 主臂和对应的显式同步对照，保留 double、FP16 和旧对照。保留 vendor 和 epi-g1x0 契约，不依赖外部环境变量选库。

按 ARCHIVE.md 准备资产。使用绝对路径，GPU 选同一张空闲卡。下面的示例给出完整的候选名，改动生成逻辑但沿用原名时省略 `--variant`。

```bash
v=e4-burst-eanchor-vendor-wide-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp-pad10w2-pvec-k3-v3-kfence2-twin-bypass-epi-g1x0
python3 -B benchmarks/pipeline.py stage mthreads_s5000 attention ../B --develop --variant "$v"
```

每组新建独立的 PV_RUN 小写短名和 PV_SCRATCH 目录。先令 J 为 A，第二次改为 B。

```bash
set -eu
export FLAGOS_S5000_ROOT GPU PV_INPUTS PV_RUN PV_SCRATCH
mkdir -m 700 "$PV_SCRATCH"
run() { python3 -B "$J/run.py" "$@"; }
run --check
python3 -B "$J/src/research/s5000_pv/check_inputs44.py" "$PV_INPUTS" --out "$PV_SCRATCH/input-check.json"
run build
run --check-build
for step in ir test-old test-old-fp seal-old; do run "$step"; done
if [ -z "${PV_FIXTURES:-}" ]; then
  for step in capture capture-guard capture-qa; do run "$step"; done
else
  : "${PV_GUARD_FIXTURES:?}" "${PV_QA_FIXTURES:?}"
  export PV_FIXTURES PV_GUARD_FIXTURES PV_QA_FIXTURES
fi
for step in writer-main writer-guard writer-qa writer-seal test-pv test-fp test-double seal op reference routes smoke; do run "$step"; done
```

`--check-build` 从固定源包重新生成主核，核对源码与本次编译库。对比两组打印的主核 SHA-256。再核对 `verified-smoke.json`，确认每条请求的库、分块派发及保护路径一致。核对 IR、同合同参考、`op.json`、`routes-summary.json` 和 smoke 的实际构建摘要。固定轨迹只用于接线检查。正式成绩另跑独立引擎自然生成和任务质量。
