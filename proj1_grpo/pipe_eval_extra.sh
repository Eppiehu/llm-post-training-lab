#!/bin/bash
# 主流程（pipe_cd.sh）跑完后，所有模型在难测试集（4 个数、1–50）上评测。只评测，不训练。
source /root/autodl-tmp/proj1cd/code/env.sh
L=../logs; B=Qwen/Qwen2.5-1.5B-Instruct
until [ -f $L/pipe_cd.done ]; do sleep 60; done
ev () { [ -f ../evals/$2_$3.json ] || python eval.py $1 --split $3 --tag $2 > $L/eval_$2_$3.log 2>&1; }
ev "" base test_hard
for s in 0 1; do ev "--model ../runs/rft_s$s/merged" rft_s$s test_hard; done
for s in 0 1; do ev "--model ../runs/rft_s$s/merged --lora ../runs/grpo_rft_s$s/adapter" grpo_rft_s$s test_hard; done
# grpo_base 的难集评测移到 pipe_cd2.sh 末尾
echo DONE > $L/eval_extra.done
