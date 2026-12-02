"""难度/提示词扫描（只用于选难度，题目用独立种子 9999 现场生成，不碰 train/val/test）。
对每个 (数字个数 N, 数字上限 HI, 提示词) 生成 200 题，测贪心正确率与 temp=1.0 下 8 次采样的 pass@8 / 单次正确率。
用法：python difficulty_sweep.py > ../logs/difficulty_sweep.log
"""
import json, random
import common
from common import BASE_MODEL, score

CONFIGS = [(4, 50), (4, 20), (3, 50), (3, 20), (3, 10)]
PROMPTS = {
    "direct": None,   # common.build_prompt 原样
    "think": ("Using the numbers [{nums}], create an equation that equals {t}. "
              "You can use +, -, *, / and parentheses, and each number must be used exactly once. "
              "First reason inside <think> </think> tags: try different combinations and compute each one "
              "until you find one that equals {t}. Then give only the final expression (without \"= {t}\") "
              "inside <answer> </answer> tags, for example <answer>(1 + 2) * 3</answer>."),
}


def prompt(tok, p, style):
    if PROMPTS[style] is None:
        return common.build_prompt(tok, p)
    q = PROMPTS[style].format(nums=", ".join(map(str, p["nums"])), t=p["target"])
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


def main():
    from vllm import LLM, SamplingParams
    llm = LLM(BASE_MODEL, gpu_memory_utilization=0.85, max_model_len=2048, seed=0)
    tok = llm.get_tokenizer()
    for n, hi in CONFIGS:
        common.NUM_HI = hi
        rng = random.Random(9999)
        probs = [common.gen_problem(rng, n) for _ in range(200)]
        for style in PROMPTS:
            ps = [prompt(tok, p, style) for p in probs]
            g = llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=1024), use_tqdm=False)
            s = llm.generate(ps, SamplingParams(temperature=1.0, max_tokens=1024, n=8, seed=0), use_tqdm=False)
            greedy = sum(score(o.outputs[0].text, p)["correct"] for o, p in zip(g, probs)) / len(probs)
            per = [[score(c.text, p)["correct"] for c in o.outputs] for o, p in zip(s, probs)]
            samp = sum(map(sum, per)) / (8 * len(probs))
            pass8 = sum(any(x) for x in per) / len(probs)
            zero = sum(all(x) or not any(x) for x in per) / len(probs)
            mlen = sum(len(c.token_ids) for o in s for c in o.outputs) / (8 * len(probs))
            print(json.dumps(dict(N=n, HI=hi, prompt=style, greedy=greedy, sample_acc=round(samp, 4),
                                  pass8=pass8, zero_signal_G8=zero, mean_len=round(mlen, 1))), flush=True)


if __name__ == "__main__":
    main()
