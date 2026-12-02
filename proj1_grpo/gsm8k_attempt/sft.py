"""监督微调（自己写的训练循环，不用 Trainer）。
损失 = 只在回答 token 上的平均交叉熵（提示部分 label 置 -100）。
训练完把 LoRA 合并进基座，存成完整模型 runs/<tag>/merged，供 vLLM 评测和 GRPO 作起点。
用法：python sft.py --seed 0 --tag sft_s0
"""
import argparse, json, math, os, random, time
import torch
from common import ROOT, BASE_MODEL, build_prompt, sft_target, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))

    # 构造样本：input_ids 与 labels（提示部分 -100）
    data = []
    for r in load_split("train"):
        p = tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]
        c = tok(sft_target(r["answer"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
        data.append((p + c, [-100] * len(p) + c))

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
            n_tok = sum(sum(x != -100 for x in l) for _, l in batch)  # 整个 batch 的回答 token 数
            tot = 0.0
            for m in range(0, len(batch), a.micro):
                mb = batch[m:m + a.micro]
                L = max(len(x) for x, _ in mb)
                ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in mb]).cuda()
                lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb]).cuda()
                att = (torch.arange(L)[None] < torch.tensor([len(x) for x, _ in mb])[:, None]).cuda()
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                # 逐 token 交叉熵求和，再除以整个 batch 的回答 token 数 -> token 平均
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                         lab[:, 1:].reshape(-1), ignore_index=-100,
                                                         reduction="sum") / n_tok
                loss.backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0:
                log.write(json.dumps(dict(step=step, epoch=ep, loss=tot, lr=sched.get_last_lr()[0],
                                          sec=round(time.time() - t0))) + "\n"); log.flush()
    model.save_pretrained(os.path.join(out, "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(os.path.join(out, "merged")); tok.save_pretrained(os.path.join(out, "merged"))
    json.dump(dict(vars(a), steps=step, seconds=round(time.time() - t0),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    print("done", step, round(time.time() - t0))


if __name__ == "__main__":
    main()
