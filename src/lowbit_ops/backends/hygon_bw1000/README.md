# 海光 BW1000

本目录维护海光分页 Attention、行算子、图模式所需 HIP 源码和生产 worker 的计算依赖。冻结启动器使用指定的 ROCm/海光镜像和外部编译产物，路径见交接手册。

使用 [M260 复跑流程](../../../../docs/integration-start.md#海光-m260-复跑)开发 MoE。这里先迁入 [Gate/Down 写回策略](m260/ffn_hcu_hints.py)和 [TopK 路由](m260/ffn_top8.hip)。文件内的 M253、M141 是功能引入时的实验编号。M260 使用两个投影的 `write_s` 策略。通过 `stage hygon_bw1000 moe` 把已提交的文件装入实测版本的 `research/moe_bw1000/`，其余构建依赖和模型入口由该版本提供。Attention 仍从独立的 [S296](s296/) 入口接续。

[整模接入](../../integrations/vllm/README.md) · [平台基线登记](../../../../baselines/qwen3_30b_w8a8.json)
