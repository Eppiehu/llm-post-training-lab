# 大模型后训练实践：GRPO 与多步 agent 的 SFT + DPO

两个小规模、可复现的后训练项目。核心损失函数（GRPO、DPO）为手写实现，并与 trl 的实现做了数值对齐；所有数字都能对应到 `results/` 下的日志。

| 项目 | 内容 | 主要结果 |
|---|---|---|
| [`proj1_grpo/`](proj1_grpo/) | Qwen2.5-1.5B-Instruct + LoRA，在程序生成的算式题（Countdown）上做拒绝采样 SFT 与 GRPO | 测试正确率 3.5% → 68.5%（2 个种子，66.4–70.6%）；未训练过的更难题目 0.8% → 30.3% |
| [`proj2_agent/`](proj2_agent/) | 自建多步制作任务环境，按"状态是否仍可解"自动标注每步动作，做 SFT 与 DPO | 留出任务成功率 17.1% → 82.1% → 95.4%（2 个种子）；纯 DPO 会压低被偏好动作的概率，加交叉熵项后恢复 |

每个项目的阅读顺序：`README.md`（复现命令）→ `RESULTS.md`（结果与日志对应）→ `EXPLAIN_ZH.md`（方法讲解、踩坑记录、局限）。

`proj1_grpo/gsm8k_attempt/` 是最初在 GSM8K 上的一轮尝试（SFT 后正确率下降），作为失败记录保留。

## 说明
- 单个大于 2MB 的文件未上传：LoRA 权重（`adapter_model.safetensors`）和部分较大的逐条评测、偏好对 `jsonl`。
- 实验在单卡 GPU 服务器上运行，脚本中的路径（如 `/root/autodl-tmp/...`）需要按本地环境修改，见各项目的 `env.sh`。
