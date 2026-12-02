# 项目一：Countdown 算式题上的 RFT → GRPO（自己实现）

模型：Qwen2.5-1.5B-Instruct + LoRA（rank 32，全部线性层）。

**任务**：给出 2 或 3 个数（1–30）和一个目标数（1–200），用 + − × ÷ 和括号、每个数恰好用一次，写出等于目标的算式。

**判分**：
- 只看 `<answer>` 里的算式；
- 用 AST 解析加分数（Fraction）精确计算；
- 数字的多重集合必须与题目一致。

**评测设置**：贪心解码，最长 1024 token。

结果见 `RESULTS.md`，讲解见 `EXPLAIN_ZH.md`，简历草稿见 `RESUME_BULLETS.md`。

最初在 GSM8K 上做过一轮（SFT 让正确率下降），代码和记录在 `gsm8k_attempt/`，只作为踩坑经验写进 EXPLAIN，不用于简历。

## 文件
| 文件 | 作用 |
|---|---|
| `common.py` | 题目生成、数据划分、判分。<br>划分：train 8000 / val 300 / test 1000，2、3 个数混合，按（数字多重集合, 目标）去重。<br>判分：失败类型分为 no_answer / truncated / unparsable / wrong_numbers / wrong_value。 |
| `make_hard.py` | 生成难测试集 `test_hard`：4 个数、1–50、500 道，与训练集不重复。只用于评测。 |
| `difficulty_sweep.py` | 开工前的难度扫描：原始模型在不同（数的个数, 范围）下的正确率，用来定任务难度。 |
| `eval.py` | vLLM 评测，输出逐条结果 `evals/<tag>_<split>.jsonl` 和汇总 `.json`。<br>`--n 8 --temp 1.0` 用于拒绝采样。 |
| `sft.py` | RFT：在拒绝采样得到的正确回答上做 SFT（手写训练循环），训练后合并 LoRA。 |
| `grpo.py` | GRPO（手写）。vLLM 采样，HF/peft 算梯度，LoRA 通过 /dev/shm 同步给 vLLM。 |
| `check_vs_trl.py` | 与 trl 1.18 `GRPOTrainer._compute_loss` 对数值。 |
| `analyze.py` | 汇总表格、训练曲线、零信号比例、4096 补充评测表，输出到 `analysis/`。 |
| `loop_check.py` | 统计 4096 上限下仍被截断的回答里重复循环的比例。 |
| `pipe_cd.sh` → `pipe_cd2.sh` | 实验流水线。<br>`pipe_cd.sh`：拒绝采样、RFT。<br>`pipe_cd2.sh`：调整顺序后的 GRPO 部分。 |
| `pipe_eval_extra.sh` | 难测试集评测。 |
| `pipe_len4k.sh` | 生成上限 4096 的补充评测。 |
| `server_setup.sh` / `env.sh` | 服务器环境安装 / 每次运行前加载。 |

## 环境
- AutoDL，RTX 4080 SUPER（nvidia-smi 显示 31.47 GiB），CUDA 驱动 13.0。
- Python 3.11，torch 2.14.0+cu130，vLLM 0.33.0，transformers 5.20.2，peft 0.21.3，trl 1.18.0（只用于对照）。

## 复现
```bash
bash server_setup.sh                                        # 装环境、下模型（约 20 分钟）
source env.sh
python -c "from common import make_splits; make_splits()"   # 生成 train/val/test
python make_hard.py                                         # 生成 test_hard
python eval.py --split test --tag base                      # 基线
python check_vs_trl.py                                      # 实现校验
bash pipe_cd.sh                                             # 拒绝采样 → RFT ×2 种子 → GRPO
python analyze.py
```

### 关键命令
```bash
python eval.py --split train --n 8 --temp 1.0 --tag rft_pool                 # 拒绝采样：每题 8 个回答
python sft.py --pool ../evals/rft_pool_train.jsonl --seed 0 --tag rft_s0       # 每题最多 2 个正确回答，2 轮
python grpo.py --tag grpo_rft_s0 --init ../runs/rft_s0/merged --seed 0         # RFT → GRPO
python grpo.py --tag grpo_base_s0 --seed 0                                     # 原始模型 → GRPO（对照）
python eval.py --model ../runs/rft_s0/merged --lora ../runs/grpo_rft_s0/adapter --split test --tag grpo_rft_s0
```

### GRPO 默认超参
| 参数 | 值 |
|---|---|
| 每步题数 B | 16 |
| 每题回答数 G | 8 |
| 采样温度 | 1.0 |
| 学习率 | 2e-5 |
| KL 系数 β | 0.04 |
| 剪切 ε | 0.2 |
| minibatch | 32 条（每步更新 4 次） |
| 总回答数 | 19200（150 步） |
| 最长生成 | 1024 token |

## 耗时与显存（实测）
| 阶段 | 耗时 | 训练峰值显存 |
|---|---|---|
| 测试集评测（1000 题，贪心） | 约 1 分钟 | vLLM 85% |
| 拒绝采样（8000 题 × 8） | 654 秒 | 同上 |
| RFT（2878 条，360 步） | 592 / 549 秒 | 12.41 GB |
| GRPO 从 RFT（150 步） | 8975 / 8856 秒（约 2.5 小时） | 19.95 GB |
| GRPO 从原始模型（150 步） | 7941 / 7867 秒 | 19.95 GB |

GRPO 每步约 9 秒生成、50 秒训练。

## 本地目录
本地保存代码、`results/` 和 LoRA adapter。合并后的完整模型没有拷回，可由 adapter 重建。
- `results/` 内容：评测 json、训练日志、分析表和图。
