#!/bin/bash
# 阶段 2：SFT 两个种子 + GRPO 速度冒烟测试，然后评测 SFT 模型
source /root/autodl-tmp/proj1/code/env.sh
L=../logs
python sft.py --seed 0 --tag sft_s0 > $L/sft_s0.log 2>&1 &
python grpo.py --tag smoke --budget 1280 --eval_every 100000 --gpu_mem 0.3 > $L/smoke.log 2>&1
wait
python sft.py --seed 1 --tag sft_s1 > $L/sft_s1.log 2>&1
for s in 0 1; do
  for sp in val test; do
    python eval.py --model ../runs/sft_s$s/merged --split $sp --tag sft_s$s > $L/eval_sft_s${s}_$sp.log 2>&1
  done
done
echo PIPE_DONE > $L/pipe_sft.done
