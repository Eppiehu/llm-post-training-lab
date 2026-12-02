#!/bin/bash
# Countdown 完整流程：拒绝采样 -> RFT（SFT，2 种子）-> GRPO（从 RFT 起点 / 从原始模型，各 2 种子）。每个模型跑完在 val、test 上评测。
source /root/autodl-tmp/proj1cd/code/env.sh
L=../logs; B=Qwen/Qwen2.5-1.5B-Instruct
ev () { [ -f ../evals/$2_$3.json ] || python eval.py $1 --split $3 --tag $2 > $L/eval_$2_$3.log 2>&1; }
[ -f ../evals/base_val.json ] || python eval.py --split val --tag base > $L/eval_base_val.log 2>&1
[ -f ../evals/rft_pool_train.json ] || python eval.py --split train --n 8 --temp 1.0 --tag rft_pool > $L/rft_pool.log 2>&1
for s in 0 1; do
  [ -f ../runs/rft_s$s/config.json ] || python sft.py --pool ../evals/rft_pool_train.jsonl --seed $s --tag rft_s$s > $L/rft_s$s.log 2>&1
  for sp in val test; do ev "--model ../runs/rft_s$s/merged" rft_s$s $sp; done
done
run () {  # tag init extra-args...
  tag=$1; init=$2; shift 2
  [ -f ../runs/$tag/adapter/adapter_config.json ] || python grpo.py --tag $tag --init $init "$@" > $L/$tag.log 2>&1
  ev "--model $init --lora ../runs/$tag/adapter" $tag test
}
for s in 0 1; do run grpo_rft_s$s ../runs/rft_s$s/merged --seed $s; done
for s in 0 1; do run grpo_base_s$s $B --seed $s; done
echo DONE > $L/pipe_cd.done
