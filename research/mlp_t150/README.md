# 天垓 150 · Qwen3 MoE 实验

在单板双 die、TP=2、32,768 输入和 128 输出上，锁定后的四臂 384 题复测为 **1.723× BF16**。相对冻结版节省 415 ms/请求。改动限于 MoE。Attention、PV 和 KV 管理保持原样。

| 希望确认的内容 | 入口 |
|---|---|
| 当前配置、依赖、选择空闲板、复跑命令 | [STATUS](STATUS.md) |
| 正式对照、置信区间和两 rank 的热区 | [RESULTS](RESULTS.md) |
| 具体尝试、失败条件、原始数字 | [EXPERIMENTS](EXPERIMENTS.md) |
| 可迁移的设计依据 | [CHALLENGES](CHALLENGES.md) |
| 原始冻结版 | [天垓交接手册](../../docs/tiangai150-owner-quickstart.md) |

## 实际执行链

入口是 [run.py](run.py) 的 `overlay` 和 `check`。导出的对照始终走冻结树。候选从工作树覆盖 MoE 入口和显式依赖，同时校验两端实际加载的源码。向候选添加新文件时也要把它加进复制清单、编译检查和必要的派发计数。只修改旧 Attention 的 develop 清单不会改变这里的候选。

以下均为**一个 rank、一个 Prefill 分块**的逻辑形状。列通道表示该 rank 的切分，路由行没有占位专家。INT8 每码一字节，不存在半字节打包。

| 计算 | 程序 | 输入与输出、存放位置 |
|---|---|---|
| Router 和选择 | [decode_routing.py](decode_routing.py)、[router_split.py](router_split.py)、[top8.py](top8.py) | BF16 隐藏状态 [8192,2048]，路由分数 [8192,128]。浮点归一化，选择八个专家，保持编号和并列次序。每行在设备上留下 INT32 编号、FP32 路由权重 |
| 分组与分发 | [order.py](order.py)、[fanout.py](fanout.py) | 一份专家分组表同时给两次投影。源激活 INT8 [8192,2048]、FP32 行尺度各读一份，按八个位置写入设备内存的 [65536,2048] 和 [65536]，保持 K 连续 |
| Gate、Up 和激活 | [candidate.py](candidate.py)、[mlp_kernels.py](mlp_kernels.py) | 权重 INT8 [128,768,2048]，静态逐输出通道尺度。一个激活块参与 Gate 与 Up 两个 INT32 累加，逐项乘行尺度和列尺度。投影按 BF16 舍入，在片上做 FP32 SiLU 及乘法，再写 BF16 [65536,384]。原 [65536,768] 不再落到全局存储 |
| 行定标 | [mlp_kernels.py](mlp_kernels.py) 的 `_finish_packed` | 每行的三个 128 列分块一起求绝对值最大值，除以 127。原始负载按两个 BF16 共用一个 32 位字，输出 INT8 [65536,384]、FP32 [65536]，零行编码为零。相邻 INT8 合并写出，Down 继续读连续 384 个码 |
| Down | [down_store.py](down_store.py) | 权重 INT8 [128,2048,384]、逐通道静态尺度。INT32 收缩 384 维，再乘行列尺度恢复 BF16，散写到按原路由编号排列的 [8192,8,2048]。这一份 256 MiB 仍然存在 |
| 加权及 TP | [tp_path.py](tp_path.py)、[tp_float.py](tp_float.py) | 按指定顺序做八路浮点乘加，先得到 BF16 本地结果。可选 32 列共享阶码，把符号、7 位尾数、2 位相对阶码和每组 1 字节基准写入 20.5 MiB 缓冲。两端通过相同的模 256 字节和及本地码恢复对方码，分别解码后相加，输出 BF16 [8192,2048]。压缩有数值偏差 |

Decode 一次只处理一个 token 和八条路由，原部署配置捕获一张图，重复 127 次。路由投影保留原 K 维分段求和次序。[Decode 投影](decode_kernels.py) 中 Down 把 384 个整数收缩成 96 个四字节字，不补到 128 个字。激活采用 [rounding.py](rounding.py) 的精确指数版本。可选 [Decode 短消息](decode_packet.py) 在八路局部归并后将一个 BF16 值和 16 位轮次装进一个 32 位字，两端交替使用缓冲，读取方限次等待。此处没有对 BF16 有效位做截断。

## 哪些开关会改变数值

- `--tp-codec e2g32` 更改 Prefill 的 TP 传输表示。去掉后恢复原 BF16 格式，矩阵乘与动态量化两者都不变。
- `--decode-packet` 只在 Decode 图内替换通信。部署前必须核对同板进程间可见性、同步、原有乘加顺序、每层每次重放的交换次数与超时。其他后端需重新验证。
- `--act exact` 与 `--gate-silu boundary` 分别修改 Decode 与 Prefill 的浮点激活近似。后者依赖本次编译后端上对 BF16 输入的枚举。更换数学库后需重新执行 [边界实验](boundary_test.py)。若追求与冻结版逐位一致，保留原激活选项并查阅结果里的同合同版本。
- 正确性对拍使用 [reference.py](reference.py) 的独立投影、激活、定标和 [tp_reference.py](tp_reference.py) 的独立通信参考。数值误差、与冻结路径的偏差，以及自然生成的评分是三项独立检验。

## 快速排查

1. 看运行目录中的 `manifest.json`，确认本次提交、板卡、输入摘要以及启动次序。检查候选目录中的 `mlp.json` 和 `dispatch.json`，两端实际读取的文件必须与导出清单相同。比较的是编译出的内核、运行条件和时延，不能只按目录名识别版本。
2. 在未插桩的正式臂，每 rank 的 Prefill 热身有 192 次投影派发，Decode 图中每个关键算子有 48 次捕获。正式请求须完成 127 次重放。图捕获次数与实际执行次数分开记录。
3. 输入摘要出错、未按预期命中候选、跨进程超时或图降级时本次结果作废。保留失败诊断，修复后在新目录复跑。
4. 仅有历史记录时也可以用 [analysis.py](analysis.py) 重算统计。读者可在含 NumPy 的 Python 环境执行 `python3 -B research/mlp_t150/robustness.py --git` 核查原始 384 题及锁定提交。
