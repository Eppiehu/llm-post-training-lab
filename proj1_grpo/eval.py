"""评测 / 采样（vLLM）。
评测：贪心解码，统计正确率、格式率、失败类型、平均长度、截断率。
  python eval.py --split test --tag base
  python eval.py --split test --model ../runs/rft_s0/merged --tag rft_s0
  python eval.py --split test --model <起点> --lora ../runs/grpo_x/adapter --tag grpo_x
采样（给拒绝采样 SFT 造数据）：--n K --temp 1.0，写出全部回答及判分。
  python eval.py --split train --limit 6000 --n 8 --temp 1.0 --tag rft_pool
结果：ROOT/evals/<tag>_<split>.jsonl（逐条）与 .json（汇总）。
"""
import argparse, json, os, time
from collections import Counter
from common import ROOT, BASE_MODEL, build_prompt, load_split, score, failure_type


def summarize(rows):
    n = len(rows)
    ft = Counter(r["fail"] for r in rows)
    return dict(n=n, acc=sum(r["correct"] for r in rows) / n,
                format_rate=sum(r["has_answer"] for r in rows) / n,
                mean_len=sum(r["n_tokens"] for r in rows) / n,
                truncated=sum(r["truncated"] for r in rows) / n,
                fail_types={k: v / n for k, v in sorted(ft.items())})


def run_eval(llm, tok, rows, max_tokens=1024, lora_request=None, n=1, temp=0.0, seed=0):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temp, max_tokens=max_tokens, n=n, seed=seed if temp > 0 else None)
    outs = llm.generate([build_prompt(tok, r) for r in rows], sp, lora_request=lora_request, use_tqdm=False)
    res = []
    for r, o in zip(rows, outs):
        for c in o.outputs:
            s = score(c.text, r); tr = c.finish_reason == "length"
            res.append(dict(id=r["id"], nums=r["nums"], target=r["target"], correct=s["correct"],
                            has_answer=s["has_answer"], expr=s["expr"], fail=failure_type(s, tr),
                            n_tokens=len(c.token_ids), truncated=tr, output=c.text))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=2048)
    a = ap.parse_args()

    from vllm import LLM
    from vllm.lora.request import LoRARequest
    llm = LLM(a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len, seed=0,
              enable_lora=a.lora is not None, max_lora_rank=64)
    tok = llm.get_tokenizer()
    rows = load_split(a.split)
    if a.limit:
        rows = rows[:a.limit]
    lr = LoRARequest("a", 1, a.lora) if a.lora else None
    t = time.time()
    res = run_eval(llm, tok, rows, a.max_tokens, lr, a.n, a.temp)
    s = summarize(res)
    s.update(tag=a.tag, split=a.split, model=a.model, lora=a.lora, n_samples=a.n, temp=a.temp,
             seconds=round(time.time() - t, 1))
    os.makedirs(os.path.join(ROOT, "evals"), exist_ok=True)
    p = os.path.join(ROOT, "evals", f"{a.tag}_{a.split}")
    with open(p + ".jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    with open(p + ".json", "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
