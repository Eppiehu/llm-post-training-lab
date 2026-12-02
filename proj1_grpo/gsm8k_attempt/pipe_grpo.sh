#!/bin/bash
# 阶段 3-5：GRPO 主实验、动态采样对照、组大小对比。按重要性排队，依次运行；每个跑完立刻在 test 上评测。
# 所有实验的采样预算相同：19200 条回答（每步 128 条，150 步）。
source /root/autodl-tmp/proj1/code/env.sh
L=../logs
B=Qwen/Qwen2.5-1.5B-Instruct
run () {  # tag init extra-args...
  tag=$1; init=$2; shift 2
  [ -f ../evals/${tag}_test.json ] && return
  python grpo.py --tag $tag --init $init --micro 8 "$@" > $L/$tag.log 2>&1
  python eval.py --model $init --lora ../runs/$tag/adapter --split test --tag $tag > $L/eval_${tag}_test.log 2>&1
}
for s in 0 1; do
  run grpo_base_s$s $B --seed $s
  run grpo_sft_s$s ../runs/sft_s$s/merged --seed $s
  run grpo_dyn_base_s$s $B --seed $s --dynamic
done
run grpo_G4_base_s0  $B --seed 0 --G 4  --B 32
run grpo_G16_base_s0 $B --seed 0 --G 16 --B 8
echo DONE > $L/pipe_grpo.done
