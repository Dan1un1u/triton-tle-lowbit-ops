# 海光 M260 写回策略开发

本页是开发版说明。封存复跑使用 `stage --baseline`，日常 TopK 改动使用普通 `stage`。两者继续使用原来的 Gate 和 Down 校验器。仅在研究新访存策略时启用开发版。

```bash
python -B benchmarks/pipeline.py stage hygon_bw1000 moe ../M260-dev --develop
```

在新目录核对 `receipt.json`。应有 `mode=candidate`、`development=true` 及五个文件，包括新策略校验、Gate 和 Down 两个装配入口。目录下的 GUIDE.md 后半部分来自实测快照。先按其中的说明准备独立目录、S296 参照和四份真实输入，运行到 `moe capture`。随后用下面的命令替换原手册的 `moe proof`、`moe fixed` 和 `moe screen`。保留同一会话。每个新组合都用独立的工作目录。

```bash
# 原手册 moe 函数先给默认项，末尾显式选项覆盖本轮的 Gate 和 Down
trial() { moe "$@" --gate-schedule write_g --down-schedule write_g; }
trial --print-only proof
trial proof
trial fixed
trial screen
python3 -B "$m/issue_receipt.py" "$root/loads.json" \
    "$root/jobs/m260op" "$root/jobs/m260ab" "$root/jobs/m260nat"
```

- 两个投影可以分别选择 `write_g`、`write_gs`、`x_gs`、`weight_gs` 或封存的 `write_s`。新增同类策略请在主线个人分支的 `src/lowbit_ops/backends/hygon_bw1000/m260/ffn_hcu_hints.py` 中为 MODES 增加独立名称并提交，再从头导出。不要复用封存名称。新增映射文件也须同步更新芯片配方和实际导入点。
- 开发版只开放原有访存指令修饰符。控制 ISA、计算、舍入、布局、寄存器、LDS 和调度结构继续受检。改动这些约定须先扩展开发合同和验证。开发版首次编译生成新对象，不能使用另一候选的证明。四处输入均须对拍，整模还要核对已验证的二进制、源码、实际加载的指令、图重放和下游结果。
- 开发候选只用于研究，不更新封存摘要。新策略的性能单独报告。对照时保留 S296 的完整 Attention 和 Decode 配置，先验证固定轨迹，再用 16 道开发题做回归。正式晋级另行评审。
