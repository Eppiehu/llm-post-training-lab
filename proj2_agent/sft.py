"""多轮监督微调（自己写训练循环）。数据两种来源：
  --source solver ：求解器生成的最优轨迹（每个训练任务 1 条，最优动作中随机选，步数最少）
  --source self   ：原始模型在训练任务上自己采样出的成功轨迹（eval.py --split train --keep_msgs 的结果），
                    每个任务最多保留 --per_task 条；轨迹里无效的那几步不计损失。
损失：只在 assistant 回合的 token（动作 + <|im_end|>）上算交叉熵，按 batch 内这些 token 总数平均。
用法：python sft.py --source solver --seed 0 --tag sft_solver_s0
      python sft.py --source self --pool ../evals/base_pool_train.jsonl --seed 0 --tag sft_self_s0
"""
import argparse, json, math, os, random, time
from collections import defaultdict
import torch
from common import ROOT, BASE_MODEL, SPLITS, task, solver_episode


def encode(tok, msgs, train_mask):
    """把整段对话编码成 ids，并给需要训练的 assistant 回合打 label。train_mask[i] 对应第 i 个 assistant 回合。"""
    ids, lab = [], []
    k = 0
    for i in range(len(msgs)):
        if msgs[i]["role"] != "assistant":
            continue
        pre = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs[:i + 1], tokenize=False)
        # Qwen 模板：assistant 回合 = 生成提示 + 内容 + <|im_end|>\n；训练 内容 + <|im_end|>
        pi = tok(pre, add_special_tokens=False)["input_ids"]
        fi = tok(full, add_special_tokens=False)["input_ids"]
        assert fi[:len(pi)] == pi and len(pi) >= len(ids)
        ids_new = pi[len(ids):]
        lab += [-100] * len(ids_new); ids += ids_new
        resp = fi[len(pi):]
        if tok.decode(resp[-1:]) == "\n":   # 末尾换行不训练
            resp_train, tail = resp[:-1], resp[-1:]
        else:
            resp_train, tail = resp, []
        ids += resp_train + tail
        lab += (resp_train if train_mask[k] else [-100] * len(resp_train)) + [-100] * len(tail)
        k += 1
    return ids, lab


def build(source, pool, per_task, seed):
    rng = random.Random(seed)
    if source == "solver":
        return [(solver_episode(task(s), rng), None) for s in SPLITS["train"]]
    by = defaultdict(list)
    for l in open(pool):
        r = json.loads(l)
        if r["success"]:
            by[r["seed"]].append(r)
    out = []
    for s, rs in by.items():
        rng.shuffle(rs)
        for r in rs[:per_task]:
            out.append((r["msgs"], [st["valid"] for st in r["steps"]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["solver", "self"], required=True)
    ap.add_argument("--pool", default=None)
    ap.add_argument("--per_task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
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
    eps = build(a.source, a.pool, a.per_task, a.seed)
    data = []
    for msgs, vm in eps:
        n_as = sum(m["role"] == "assistant" for m in msgs)
        data.append(encode(tok, msgs, vm or [True] * n_as))
    n_tasks = len({m[1]['content'] for m, _ in eps})   # 按任务描述去重计数
    print(f"SFT 数据：{len(data)} 条轨迹，训练 token {sum(sum(x != -100 for x in l) for _, l in data)}", flush=True)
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
    json.dump(dict(vars(a), n_trajectories=len(data), n_tasks=n_tasks, steps=step, seconds=round(time.time() - t0),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    print("done", step, round(time.time() - t0))


if __name__ == "__main__":
    main()
