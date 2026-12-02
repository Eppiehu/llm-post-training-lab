# 项目二：多步制作环境 CraftLite 上的 agent 后训练（SFT + DPO）

模型：Qwen2.5-1.5B-Instruct + LoRA（rank 32，全部线性层）。环境：`env.py`（从 `rollback/env.py` 原样拷贝，`extra_steps=6`）。
模型每一步输出一行 `craft X`，环境执行并返回新库存，直到合成出目标物品（成功）、步数用完或进入无解状态。

结果见 `RESULTS.md`，讲解见 `EXPLAIN_ZH.md`，简历草稿见 `RESUME_BULLETS.md`。

## 文件
| 文件 | 作用 |
|---|---|
| `env.py` | CraftLite 环境（未改动），含精确的可解性判定 `solvable()` 和最短计划 `_plan()` |
| `common.py` | 任务划分（训练/验证/留出种子区间不重叠）、动作分类（推进/白耗/致命）、求解器轨迹、多轮 vLLM rollout、失败类型判定、汇总 |
| `eval.py` | 评测：每个任务跑 4 次（temp 0.7），输出 `evals/<tag>_<split>.json(l)` |
| `sft.py` | SFT（自己写的训练循环，只在 assistant 回合上算损失）；`--source solver` 用求解器最优轨迹，`--source self` 用原始模型自采的成功轨迹 |
| `build_pairs.py` | 用 SFT 模型在训练任务上的 rollout + 环境可解性判定构造偏好对（onpolicy / waste / random 三类） |
| `dpo.py` | DPO（自己实现损失和训练循环），可选 chosen 上的 NLL 项（`--sft_alpha`），以及只训 NLL 的对照（`--dpo_weight 0`） |
| `check_dpo_vs_trl.py` | 在 2 对数据上把自己的 logp、损失、梯度和 trl 1.18 `DPOTrainer._compute_loss` 对比 |
| `analyze.py` | 汇总表格与曲线，输出 `analysis/tables.md`、`analysis/*.png` |
| `pipe2.sh` | 全流程调度脚本（每个实验的命令都在里面，带注释） |
| `env.sh` | 服务器环境变量 |

## 环境
- 服务器：AutoDL，RTX 4080 SUPER（nvidia-smi 显示 31.47 GiB 显存），单卡。
- conda 环境 `grpo`（与项目一共用）：Python 3.11，torch 2.14.0+cu130，transformers 5.20.2，peft 0.21.3，vllm 0.33.0，trl 1.18.0（只用于数值对照）。
- 模型通过 hf-mirror 下载到 `$HF_HOME`。

## 复现
```bash
source env.sh                      # 进入 code 目录并设置 PROJ2_ROOT 等
bash pipe2.sh                      # 全流程：基线 → 自采 → SFT×2 来源×2 种子 → 偏好对 → DPO 各变体 → β 与来源对比
python analyze.py                  # 生成 analysis/tables.md 和图
```
单步命令示例：
```bash
python eval.py --split held --tag base                                    # 原始模型基线
python eval.py --split train --tag base_pool --keep_msgs                  # 原始模型在训练任务上自采
python sft.py --source self --pool ../evals/base_pool_train.jsonl --seed 0 --tag sft_self_s0
python eval.py --model ../runs/sft_self_s0/merged --split train --tag sft_self_s0_pool --keep_msgs --limit 2000 --seed 0
python build_pairs.py --pool ../evals/sft_self_s0_pool_train.jsonl --out ../data/pairs_s0 --seed 0
python dpo.py --init ../runs/sft_self_s0/merged --pairs ../data/pairs_s0_onpolicy.jsonl ../data/pairs_s0_waste.jsonl \
              --n_pairs 3000 --beta 0.1 --sft_alpha 1 --seed 0 --tag dpo_b0.1_all_nll1_s0
python eval.py --model ../runs/sft_self_s0/merged --lora ../runs/dpo_b0.1_all_nll1_s0/adapter --split held --tag dpo_b0.1_all_nll1_s0
python check_dpo_vs_trl.py --pairs ../data/pairs_s0_onpolicy.jsonl --n 2
```

## 耗时与显存（实测，见各 `runs/*/config.json`）
| 阶段 | 耗时 | 训练峰值显存 |
|---|---|---|
| 留出评测（300 任务 × 4 次） | 约 20–60 秒 | vLLM 占用 85% 显存 |
| 原始模型自采（3000 训练任务 × 4 次） | 几分钟 | 同上 |
| SFT solver（3000 条轨迹，2 轮，376 步） | 807 / 809 秒 | 9.07 / 9.08 GB |
| SFT self（1300 个任务的成功轨迹，2 轮，234 步） | 736 / 736 秒 | 12.77 / 12.81 GB |
| DPO（3000 对，1 轮，94 步） | 820–954 秒 | 5.5–5.7 GB |

DPO 参考策略 = 关掉 LoRA 的 SFT 模型，参考 logp 在训练前一次算好，所以显存只有一份模型。

## 本地目录
本地保存代码、`results/`（评测 json、训练日志、分析表和图、偏好对统计）和 LoRA adapter；合并后的完整模型没有拷回（可由 adapter 重建）。
