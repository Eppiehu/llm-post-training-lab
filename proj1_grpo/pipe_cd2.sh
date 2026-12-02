#!/bin/bash
# 调整顺序（原 pipe_cd.sh 父进程已停，正在跑的 grpo_rft_s0 训练不受影响）：
# 先完成 RFT→GRPO 两个种子并评测，写 pipe_cd.done（放行难测试集评测和项目二）；
# "原始模型直接 GRPO" 对照放到项目二之后。
source /root/autodl-tmp/proj1cd/code/env.sh
L=../logs; B=Qwen/Qwen2.5-1.5B-Instruct
ev () { [ -f ../evals/$2_$3.json ] || python eval.py $1 --split $3 --tag $2 > $L/eval_$2_$3.log 2>&1; }
run () {
  tag=$1; init=$2; shift 2
  [ -f ../runs/$tag/adapter/adapter_config.json ] || python grpo.py --tag $tag --init $init "$@" > $L/$tag.log 2>&1
  ev "--model $init --lora ../runs/$tag/adapter" $tag test
}
while pgrep -f "^python grpo.py --tag grpo_rft_s0" >/dev/null; do sleep 30; done
for s in 0 1; do run grpo_rft_s$s ../runs/rft_s$s/merged --seed $s; done
echo DONE > $L/pipe_cd.done
until [ -f /root/autodl-tmp/proj2/logs/pipe2.done ]; do sleep 60; done
for s in 0 1; do
  run grpo_base_s$s $B --seed $s
  ev "--lora ../runs/grpo_base_s$s/adapter" grpo_base_s$s test_hard
done
echo DONE > $L/pipe_tail.done
