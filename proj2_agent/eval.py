"""多轮 agent 评测 / 采样（vLLM）。每个任务跑 --runs 次（temp 0.7，随机策略）。
  python eval.py --split held --tag base
  python eval.py --split held --model ../runs/sft_solver_s0/merged --tag sft_solver_s0
  python eval.py --split held --model ../runs/sft_solver_s0/merged --lora ../runs/dpo_x/adapter --tag dpo_x
采样训练轨迹（给 SFT 自采数据 / DPO 偏好对用）：--split train --keep_msgs
结果：ROOT/evals/<tag>_<split>.jsonl（逐 episode）与 .json（汇总）。
"""
import argparse, json, os, time
from common import ROOT, BASE_MODEL, tasks, rollout, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--split", default="held")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep_msgs", action="store_true")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    a = ap.parse_args()
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    llm = LLM(a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=4096, seed=a.seed,
              enable_lora=a.lora is not None, max_lora_rank=64, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    tl = tasks(a.split)
    if a.limit:
        tl = tl[:a.limit]
    t0 = time.time()
    res = rollout(llm, tok, tl, a.runs, a.temp, LoRARequest("a", 1, a.lora) if a.lora else None, a.keep_msgs)
    s = summarize(res)
    s.update(tag=a.tag, split=a.split, model=a.model, lora=a.lora, runs=a.runs, temp=a.temp,
             seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.join(ROOT, "evals"), exist_ok=True)
    p = os.path.join(ROOT, "evals", f"{a.tag}_{a.split}")
    with open(p + ".jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    json.dump(s, open(p + ".json", "w"), indent=1)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
