# Triton-TLE W4A8 迁移

首个实现是 Llama 3.2 3B Instruct 无旋转的 `down_proj`。H100 和昇腾从同一份 Triton-TLE 源码编译，验收项为 FP32 投影输出相对 PyTorch 同精度参考的 L2 误差严格低于 1%。

## 数值约定

- 输入激活为行优先 U8 矩阵 `[M, K]`，沿用 HTP 的静态仿射 scale 和零点。
- 每个输出通道有一个 FP32 权重 scale。权重以有符号 INT4 存储，每字节沿 K 存两项，偶数项在低四位。
- kernel 在 tile 内读取和解包权重，将 U8 激活减 128 后转为 INT8。INT32 累加后补偿同样平移过的零点，再恢复激活和权重的尺度，输出 FP32。
- PyTorch 参考从未打包的 INT4 码和同一份 U8 激活直接计算。FP64 矩阵乘精确表示此处的整数累加，再按同一约定转换为 FP32。

误差为 `||Y - Y_ref||₂ / ||Y_ref||₂`。参考范数为零时，输出全零记作误差 0。

## 验证

在已配置相应 FlagTree 和 PyTorch 的单卡环境中运行。昇腾环境同时需要 torch-npu 和 CANN。

~~~bash
python validate.py --device cuda
python validate.py --device npu
~~~

基础用例覆盖 M/N/K 尾块、INT4 符号边界、非零激活零点和零输出。在本地模型库中找到已验证的 HTP 无旋转权重包后，可从其中一层导出测试数据。

~~~bash
mkdir -p .artifacts
python tools/export_htp_fixture.py \
  --layer-dir "$HTP_PACKAGE/payload/layer0" \
  --model-package "$HTP_PACKAGE_ID" \
  --output .artifacts/llama3-down.npz

python validate.py --device cuda --fixture .artifacts/llama3-down.npz
~~~

导出脚本读取 HMX 打包权重、逐通道尺度和 `middle` 激活的量化参数。默认生成固定种子的 U8 激活；已有匹配的行优先激活时，可传入 `--activation-u8`。模型权重和测试数据存放在 Git 忽略的 `.artifacts/`。

量化格式和权重布局参照 [htp-research Down8 数值参考](https://github.com/Dan1un1u/htp-research/blob/064cd2d2/htplab/llama_down8_reference.py)。

## 2026-11-27 实测

两端分别使用 FlagTree `0.7.0+git317a0249`（H100）和 `0.6.1+ascend3.5`（昇腾 910C）。分块 `(BLOCK_M, BLOCK_N, BLOCK_K)` 分别为 `(32, 32, 64)` 和 `(16, 32, 32)`。昇腾通过较小分块降低片上统一缓冲区的占用。

| 用例 | `(M, N, K)` | H100 相对 L2 | 昇腾 910C 相对 L2 |
| --- | --- | ---: | ---: |
| 三维尾块与符号边界 | `(37, 45, 79)` | 0 | 0 |
| 零参考输出 | `(37, 45, 79)` | 0 | 0 |
| Llama 3.2 3B 第 0 层 `down_proj` | `(1, 3072, 8192)` | 0 | 0 |
| Llama 3.2 3B 第 0 层 `down_proj` | `(64, 3072, 8192)` | 0 | 0 |

模型用例使用已核验的 HTP 模型包 `43714b129853478d26ee8665763e29b3e7eb1e7aa5a95f7fe7589658a326aac9`。第 0 层使用真实 INT4 权重和量化参数，激活由固定种子 `20261127` 生成。激活 scale 为 `0.02821405790746212`，零点为 `192`。

- 两端实测 kernel 源码的 SHA-256 为 `56ab8a78ba8a91e291082c969c7bdf81db0b0749b602500ba01b3c2a131b1c02`。
- 两端实测数据文件的 SHA-256 为 `849da5d8c4dea4fdddda02db469b34f0a6c770753f656f2bf20c213b583b2f5e`。
