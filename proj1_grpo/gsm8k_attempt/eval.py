"""评测：vLLM 贪心解码，统计正确率、格式率、平均长度、截断率。
用法：
  python eval.py --split test --tag base
  python eval.py --split test --model runs/sft_s0/merged --tag sft_s0
  python eval.py --split test --model <基座> --lora runs/grpo_x/adapter --tag grpo_x
结果写到 ROOT/evals/<tag>_<split>.jsonl（逐条）和 .json（汇总）。
"""
import argparse, json, os, time
from common import ROOT, BASE_MODEL, build_prompt, load_split, extract, extract_lenient, is_correct


def summarize(rows):
    n = len(rows)
    return dict(
        n=n,
        acc=sum(r["correct"] for r in rows) / n,
        format_rate=sum(r["has_boxed"] for r in rows) / n,
        lenient_acc=sum(r["lenient_correct"] for r in rows) / n,
        mean_len=sum(r["n_tokens"] for r in rows) / n,
        truncated=sum(r["truncated"] for r in rows) / n,
    )


def run_eval(llm, tok, rows, max_tokens=1024, lora_request=None):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    prompts = [build_prompt(tok, r["question"]) for r in rows]
    outs = llm.generate(prompts, sp, lora_request=lora_request, use_tqdm=False)
    res = []
    for r, o in zip(rows, outs):
        text = o.outputs[0].text
        v, has = extract(text)
        res.append(dict(id=r["id"], gold=r["gold"], pred=v, correct=is_correct(v, r["gold"]),
                        has_boxed=has, lenient_correct=is_correct(extract_lenient(text), r["gold"]),
                        n_tokens=len(o.outputs[0].token_ids),
                        truncated=o.outputs[0].finish_reason == "length", output=text))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    a = ap.parse_args()

    from vllm import LLM
    from vllm.lora.request import LoRARequest
    llm = LLM(a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=2048, seed=0,
              enable_lora=a.lora is not None, max_lora_rank=64)
    tok = llm.get_tokenizer()
    rows = load_split(a.split)
    if a.limit:
        rows = rows[:a.limit]
    lr = LoRARequest("a", 1, a.lora) if a.lora else None
    t = time.time()
    res = run_eval(llm, tok, rows, a.max_tokens, lr)
    s = summarize(res)
    s.update(tag=a.tag, split=a.split, model=a.model, lora=a.lora, seconds=round(time.time() - t, 1))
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
