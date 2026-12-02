#!/bin/bash
# 补充评测（只评测）：生成上限从 1024 放到 4096，看截断对正确率的影响。主表仍用 1024。
source /root/autodl-tmp/proj1cd/code/env.sh
L=../logs; B=Qwen/Qwen2.5-1.5B-Instruct
until [ -f $L/pipe_tail.done ]; do sleep 60; done
ev () { [ -f ../evals/$2_$3.json ] || python eval.py $1 --split $3 --tag $2 --max_tokens 4096 --max_model_len 4608 > $L/eval_$2_$3.log 2>&1; }
for sp in test test_hard; do
  ev "" base_len4k $sp
  for s in 0 1; do
    ev "--model ../runs/rft_s$s/merged" rft_len4k_s$s $sp
    ev "--model ../runs/rft_s$s/merged --lora ../runs/grpo_rft_s$s/adapter" grpo_rft_len4k_s$s $sp
    ev "--lora ../runs/grpo_base_s$s/adapter" grpo_base_len4k_s$s $sp
  done
done
echo DONE > $L/len4k.done
