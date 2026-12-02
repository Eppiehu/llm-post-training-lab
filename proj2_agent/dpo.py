"""DPO（自己实现损失与训练循环，不用 DPOTrainer）。从 SFT 后的模型（merged）出发，新加 LoRA；
参考策略 = 关掉 LoRA 的同一模型（即 SFT 模型本身），参考 logp 在训练前一次算好。
损失（每对）：  -log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )
其中 log π(y|x) 是回答 token（动作文本 + <|im_end|>）的 logp 之和。
--sft_alpha α>0 时再加 α · NLL(chosen)（chosen 回答 token 的平均负 logp），即 RPO / "DPO+SFT"。
  原因：纯 DPO 实测出现似然偏移——chosen 的 logp 几乎不升，rejected 被一路压低，
  被挤出的概率流到格式外的输出（"obtain X"、"end"），成功率下降（见 EXPLAIN_ZH.md）。
用法：python dpo.py --init ../runs/sft_solver_s0/merged --pairs ../data/pairs_s0_onpolicy.jsonl --beta 0.1 --seed 0 --tag dpo_x
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
from common import ROOT


def encode_pair(tok, p):
    """-> (prompt_ids, chosen_resp_ids, rejected_resp_ids)"""
    pi = tok(tok.apply_chat_template(p["prompt"], tokenize=False, add_generation_prompt=True),
             add_special_tokens=False)["input_ids"]
    end = tok.convert_tokens_to_ids("<|im_end|>")
    c = tok(p["chosen"], add_special_tokens=False)["input_ids"] + [end]
    r = tok(p["rejected"], add_special_tokens=False)["input_ids"] + [end]
    return pi, c, r


def seq_logps(model, seqs, pad_id):
    """seqs: [(prompt_ids, resp_ids)]。左填充 + 显式 position_ids，只在最后 K 个位置算 logits（省显存）。
    返回每条序列回答部分的 logp 之和 [N]。"""
    L = max(len(p) + len(r) for p, r in seqs)
    K = max(len(r) for _, r in seqs)
    ids, att = [], []
    for p, r in seqs:
        x = p + r; pad = L - len(x)
        ids.append([pad_id] * pad + x); att.append([0] * pad + [1] * len(x))
    ids = torch.tensor(ids).cuda(); att = torch.tensor(att).cuda()
    pos = (att.cumsum(1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K + 1).logits[:, :-1].float()
    tgt = ids[:, -K:]                                     # 最后 K 个 token，由前一位置的 logits 预测
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None]).squeeze(-1)   # [N, K]
    mask = torch.zeros_like(lp)
    for i, (_, r) in enumerate(seqs):
        mask[i, K - len(r):] = 1
    return (lp * mask).sum(1)


def dpo_loss(pc, pr, rc, rr, beta):
    """pc/pr: 策略在 chosen/rejected 上的 logp 和；rc/rr: 参考策略的。返回 (逐对损失, 隐式奖励 chosen, rejected)。"""
    lc, lr_ = pc - rc, pr - rr
    loss = -F.logsigmoid(beta * (lc - lr_))
    return loss, beta * lc.detach(), beta * lr_.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="SFT 后的完整模型（也是参考策略）")
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--n_pairs", type=int, default=0, help="0 = 全用；>0 = 从各文件合并后随机取这么多")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32, help="每步多少对")
    ap.add_argument("--micro", type=int, default=4, help="每次前向多少对（= 2×序列）")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--sft_alpha", type=float, default=0.0, help="chosen 上 NLL 项的系数（0 = 纯 DPO）")
    ap.add_argument("--dpo_weight", type=float, default=1.0, help="DPO 项系数；0 = 只训练 chosen 上的 NLL（对照：等于在同样状态上做 SFT）")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.init)
    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    pairs = [json.loads(l) for f in a.pairs for l in open(f)]
    random.Random(a.seed).shuffle(pairs)
    if a.n_pairs:
        assert len(pairs) >= a.n_pairs, (len(pairs), a.n_pairs)
        pairs = pairs[:a.n_pairs]
    data = [encode_pair(tok, p) for p in pairs]
    print(f"DPO 偏好对：{len(data)}", flush=True)

    # 参考 logp：关掉 LoRA = SFT 模型，一次算好
    model.eval(); ref = []
    with torch.no_grad(), model.disable_adapter():
        for i in range(0, len(data), 16):
            ch = data[i:i + 16]
            v = seq_logps(model, [(p, c) for p, c, _ in ch] + [(p, r) for p, _, r in ch], tok.pad_token_id)
            ref += list(zip(v[:len(ch)].tolist(), v[len(ch):].tolist()))
    data = [d + rf for d, rf in zip(data, ref)]           # (prompt, chosen, rejected, ref_c, ref_r)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(data) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    step, t0 = 0, time.time()
    model.train()
    for ep in range(a.epochs):
        random.shuffle(data)
        for b in range(0, len(data), a.bs):
            batch = data[b:b + a.bs]; st = dict(loss=0.0, acc=0.0, rc=0.0, rr=0.0, nll=0.0)
            for m in range(0, len(batch), a.micro):
                mb = batch[m:m + a.micro]; n = len(mb)
                v = seq_logps(model, [(p, c) for p, c, *_ in mb] + [(p, r) for p, _, r, *_ in mb], tok.pad_token_id)
                rc = torch.tensor([x[3] for x in mb]).cuda(); rr = torch.tensor([x[4] for x in mb]).cuda()
                loss, wc, wr = dpo_loss(v[:n], v[n:], rc, rr, a.beta)
                nll = -v[:n] / torch.tensor([len(x[1]) for x in mb], device=v.device)   # 每对 chosen 的平均 token NLL
                ((a.dpo_weight * loss + a.sft_alpha * nll).sum() / len(batch)).backward()
                st["nll"] += nll.sum().item() / len(batch)
                st["loss"] += loss.sum().item() / len(batch); st["acc"] += (wc > wr).float().sum().item() / len(batch)
                st["rc"] += wc.sum().item() / len(batch); st["rr"] += wr.sum().item() / len(batch)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            log.write(json.dumps(dict(step=step, epoch=ep, **st, margin=st["rc"] - st["rr"], grad_norm=float(gn),
                                      lr=sched.get_last_lr()[0], sec=round(time.time() - t0))) + "\n"); log.flush()
            if step % 10 == 0:
                print(f"STEP {step}/{steps} loss {st['loss']:.4f} acc {st['acc']:.3f} margin {st['rc'] - st['rr']:.3f}", flush=True)
    model.save_pretrained(os.path.join(out, "adapter"))
    json.dump(dict(vars(a), n_pairs_used=len(data), steps=step, seconds=round(time.time() - t0),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    print("done", step, round(time.time() - t0))


if __name__ == "__main__":
    main()
