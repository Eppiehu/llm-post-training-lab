"""拒绝采样 SFT（RFT / STaR 思路，自己写训练循环，不用 Trainer）。
数据：原始模型在训练题上每题采 K 个回答（eval.py --n K），只保留判对的；同一题按算式去重，最多留 --per_q 条。
损失：只在回答 token 上的交叉熵，按整个 batch 的回答 token 数平均（提示部分 label=-100）。
训练完合并 LoRA，存成完整模型 runs/<tag>/merged，供 vLLM 评测与 GRPO 作起点。
用法：python sft.py --pool ../evals/rft_pool_train.jsonl --seed 0 --tag rft_s0
"""
import argparse, json, math, os, random, time
from collections import defaultdict
import torch
from common import ROOT, BASE_MODEL, build_prompt, load_split


def build_data(pool_path, per_q, seed):
    probs = {p["id"]: p for p in load_split("train")}
    by_q = defaultdict(list)
    for l in open(pool_path):
        r = json.loads(l)
        if r["correct"] and not r["truncated"]:
            by_q[r["id"]].append(r)
    rng = random.Random(seed); data = []
    for qid, rs in by_q.items():
        rng.shuffle(rs); seen = set()
        for r in rs:
            k = r["expr"].replace(" ", "")
            if k in seen:
                continue
            seen.add(k); data.append((probs[qid], r["output"]))
            if len(seen) >= per_q:
                break
    return data, len(by_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--per_q", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--rank", type=int, default=32)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    pairs, n_q = build_data(a.pool, a.per_q, a.seed)
    data = []
    for p, completion in pairs:
        pi = tok(build_prompt(tok, p), add_special_tokens=False)["input_ids"]
        ci = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"]
        data.append((pi + ci, [-100] * len(pi) + ci))
    print(f"SFT 数据：{len(data)} 条，来自 {n_q} 道有正确回答的题", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(data) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    step, t0 = 0, time.time()
    model.train()
    for ep in range(a.epochs):
        random.shuffle(data)
        for b in range(0, len(data), a.bs):
            batch = data[b:b + a.bs]
            n_tok = sum(sum(x != -100 for x in l) for _, l in batch)
            tot = 0.0
            for m in range(0, len(batch), a.micro):
                mb = batch[m:m + a.micro]
                L = max(len(x) for x, _ in mb)
                ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in mb]).cuda()
                lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb]).cuda()
                att = (torch.arange(L)[None] < torch.tensor([len(x) for x, _ in mb])[:, None]).cuda()
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                                                         ignore_index=-100, reduction="sum") / n_tok
                loss.backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0:
                log.write(json.dumps(dict(step=step, epoch=ep, loss=tot, lr=sched.get_last_lr()[0],
                                          sec=round(time.time() - t0))) + "\n"); log.flush()
    model.save_pretrained(os.path.join(out, "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(os.path.join(out, "merged")); tok.save_pretrained(os.path.join(out, "merged"))
    json.dump(dict(vars(a), n_examples=len(data), n_questions=n_q, steps=step, seconds=round(time.time() - t0),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    print("done", step, round(time.time() - t0))


if __name__ == "__main__":
    main()
