#!/bin/bash
# 项目二完整流程。等项目一（含难测试集评测）跑完再开始，避免两边抢显存。
source /root/autodl-tmp/proj2/code/env.sh
L=../logs; mkdir -p $L ../data
until [ -f /root/autodl-tmp/proj1cd/logs/eval_extra.done ]; do sleep 60; done
while pgrep -f '^python (sft|eval|dpo)\.py' >/dev/null && [ -n "$WAIT_RUNNING" ]; do sleep 30; done   # 重启调度时等正在跑的任务结束
ev () { [ -f ../evals/$2_$3.json ] || python eval.py $1 --split $3 --tag $2 ${4:-} > $L/eval_$2_$3.log 2>&1; }
# 1. 基线
ev "" base held; ev "" base val
# 2. 原始模型在训练任务上自采（给 sft_self 用）
ev "" base_pool train "--keep_msgs"
# 3. SFT：两种数据来源 × 2 种子
for src in solver self; do for s in 0 1; do
  tag=sft_${src}_s$s
  [ -f ../runs/$tag/config.json ] || python sft.py --source $src --pool ../evals/base_pool_train.jsonl --seed $s --tag $tag > $L/$tag.log 2>&1
  ev "--model ../runs/$tag/merged" $tag val; ev "--model ../runs/$tag/merged" $tag held
done; done
# 4. DPO 起点：原计划按验证集成功率在两种 SFT 里选；实测 sft_solver 在验证集上 100%、留出 99.9%，
#    几乎不犯错，造不出"模型自己犯错"的偏好对，DPO 没有可学的东西。改为固定从 sft_self 出发（见 EXPLAIN_ZH.md）。
SRC=self
python -c "
import json
for s in ('solver','self'):
    print(s, [round(json.load(open(f'../evals/sft_{s}_s{k}_val.json'))['success'],4) for k in (0,1)])" > $L/dpo_init_choice.txt
echo "DPO 起点数据来源：$SRC（sft_solver 几乎不犯错，没有 on-policy 偏好对）" >> $L/dpo_init_choice.txt
# 5. 每个种子：SFT 模型在训练任务上 rollout，构造偏好对，DPO（β=0.1）。实验记录（都保留）：
#    v1 dpo_b0.1_on_*        ：只用"把任务做死的那一步"的 onpolicy 对（689 对），成功率下降；
#    v2 dpo_b0.1_all_s0      ：onpolicy + waste 取 NP 对，纯 DPO，似然偏移、格式崩坏，成功率大降；
#    v3 dpo_b0.1_all_nll1_*  ：同 v2 的数据，加 chosen 上的 NLL 项（α=1）—— 主实验。
NP=3000
for s in 0 1; do
  I=../runs/sft_${SRC}_s$s/merged
  ev "--model $I" sft_${SRC}_s${s}_pool train "--keep_msgs --limit 2000 --seed $s"
  [ -f ../data/pairs_s${s}_waste.jsonl ] || python build_pairs.py --pool ../evals/sft_${SRC}_s${s}_pool_train.jsonl --out ../data/pairs_s$s --seed $s > $L/pairs_s$s.log 2>&1
  tag=dpo_b0.1_on_s$s
  [ -f ../runs/$tag/adapter/adapter_config.json ] || python dpo.py --init $I --pairs ../data/pairs_s${s}_onpolicy.jsonl --beta 0.1 --seed $s --tag $tag > $L/$tag.log 2>&1
  ev "--model $I --lora ../runs/$tag/adapter" $tag held
  tag=dpo_b0.1_all_nll1_s$s
  [ -f ../runs/$tag/adapter/adapter_config.json ] || python dpo.py --init $I --pairs ../data/pairs_s${s}_onpolicy.jsonl ../data/pairs_s${s}_waste.jsonl --n_pairs $NP --beta 0.1 --sft_alpha 1 --seed $s --tag $tag > $L/$tag.log 2>&1
  ev "--model $I --lora ../runs/$tag/adapter" $tag val; ev "--model $I --lora ../runs/$tag/adapter" $tag held
  # 对照：同样的 NP 对，只训练 chosen 上的 NLL（去掉 DPO 项）= 在同样的状态上做 SFT
  tag=nllonly_all_s$s
  [ -f ../runs/$tag/adapter/adapter_config.json ] || python dpo.py --init $I --pairs ../data/pairs_s${s}_onpolicy.jsonl ../data/pairs_s${s}_waste.jsonl --n_pairs $NP --beta 0.1 --sft_alpha 1 --dpo_weight 0 --seed $s --tag $tag > $L/$tag.log 2>&1
  ev "--model $I --lora ../runs/$tag/adapter" $tag val; ev "--model $I --lora ../runs/$tag/adapter" $tag held
done
# 6. 数值对照
[ -f $L/check_dpo_vs_trl.log ] || python check_dpo_vs_trl.py --pairs ../data/pairs_s0_onpolicy.jsonl > $L/check_dpo_vs_trl.log 2>&1
# 7. 分析（种子 0，均为 NP 对、α=1）：偏好对来源（模型自己的错 vs 随机构造的致命动作）与 β
I=../runs/sft_${SRC}_s0/merged
tag=dpo_b0.1_random_nll1_s0
[ -f ../runs/$tag/adapter/adapter_config.json ] || python dpo.py --init $I --pairs ../data/pairs_s0_random.jsonl --n_pairs $NP --beta 0.1 --sft_alpha 1 --seed 0 --tag $tag > $L/$tag.log 2>&1
ev "--model $I --lora ../runs/$tag/adapter" $tag held
for b in 0.03 0.3 1.0; do
  tag=dpo_b${b}_all_nll1_s0
  [ -f ../runs/$tag/adapter/adapter_config.json ] || python dpo.py --init $I --pairs ../data/pairs_s0_onpolicy.jsonl ../data/pairs_s0_waste.jsonl --n_pairs $NP --beta $b --sft_alpha 1 --seed 0 --tag $tag > $L/$tag.log 2>&1
  ev "--model $I --lora ../runs/$tag/adapter" $tag val; ev "--model $I --lora ../runs/$tag/adapter" $tag held
done
echo DONE > $L/pipe2.done
