"""GRPO（自己实现），Countdown 任务。同一进程里：vLLM 负责采样，HF+LoRA 负责算概率和梯度。
每个训练步：
  1. 取 B 道题，每题用当前策略采 G 个回答（vLLM，加载最新 LoRA）。
  2. 奖励 r = 正确(0/1) + format_weight*有<answer>（本项目 format_weight=0，只看对错）。
  3. 组内归一化优势 A_i = (r_i - mean_g) / (std_g + eps)，同一回答的所有 token 共享 A_i。
  4. 用采样前的策略算 old_logp（不求梯度）；beta>0 时关掉 LoRA 算参考策略 ref_logp。
  5. 把这批样本切成若干 minibatch 依次更新（第一个 minibatch 时 ratio=1，之后策略已变，裁剪才起作用）：
       ratio = exp(logp - old_logp)
       surr  = min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)
       kl    = exp(ref_logp - logp) - (ref_logp - logp) - 1      # k3 估计，恒 >= 0
       loss  = -mean_seq( mean_tok( surr - beta*kl ) )          # 原始 GRPO：先在每条回答内平均，再在回答间平均
--dynamic：DAPO 的动态采样（Yu et al., 2025, arXiv:2503.14476）——丢弃整组奖励相同（优势全 0）的题，
           继续采新题直到凑满 B 个有信号的组。采样预算按“生成的回答条数”计，两种模式在相同预算下比较。
--init 为起点模型（原始模型或 SFT 合并后的模型），新 LoRA 加在它上面，参考策略就是它本身。
用法：python grpo.py --tag grpo_base_s0 --seed 0 [--init runs/sft_s0/merged] [--dynamic]
"""
import argparse, json, math, os, random, shutil, time
import numpy as np
import torch
from common import ROOT, BASE_MODEL, build_prompt, load_split, reward


def token_logps(model, ids, att, n_prompt, comp_len):
    """返回每条回答 token 的 log 概率，形状 [b, Lc]。ids = 提示(左对齐长度不同)+回答。"""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)  # 位置 t 预测 ids[t+1]
    out = torch.zeros(ids.size(0), comp_len, device=ids.device)
    for i, p in enumerate(n_prompt):
        seg = lp[i, p - 1:p - 1 + comp_len]
        out[i, :seg.numel()] = seg
    return out


def pack(samples, pad_id):
    """把 (prompt_ids, comp_ids) 拼成右填充张量，并给出回答部分的 mask。"""
    L = max(len(s["p"]) + len(s["c"]) for s in samples)
    Lc = max(len(s["c"]) for s in samples)
    ids = torch.full((len(samples), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(samples), L), dtype=torch.long)
    cm = torch.zeros((len(samples), Lc))
    for i, s in enumerate(samples):
        x = s["p"] + s["c"]
        ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1; cm[i, :len(s["c"])] = 1
    return ids.cuda(), att.cuda(), cm.cuda(), [len(s["p"]) for s in samples], Lc


def grpo_loss(logp, old_logp, ref_logp, adv, cmask, clip_eps, beta):
    """核心损失。logp/old/ref: [b, Lc]；adv: [b]；cmask: [b, Lc]。返回每条回答的损失 [b] 和统计量。"""
    ratio = torch.exp(logp - old_logp)
    A = adv[:, None]
    surr = torch.min(ratio * A, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * A)
    per_tok = -surr
    kl = torch.zeros_like(logp)
    if beta > 0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1
        per_tok = per_tok + beta * kl
    n = cmask.sum(1).clamp(min=1)
    per_seq = (per_tok * cmask).sum(1) / n
    clipped = ((ratio - 1).abs() > clip_eps).float()
    stats = dict(kl=((kl * cmask).sum(1) / n).detach(), clipfrac=((clipped * cmask).sum(1) / n).detach())
    return per_seq, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=BASE_MODEL, help="起点模型（也是参考策略）")
    ap.add_argument("--B", type=int, default=16, help="每步题数")
    ap.add_argument("--G", type=int, default=8, help="每题回答数（组大小）")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--mb", type=int, default=32, help="minibatch 条数（每步更新 B*G/mb 次）")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--format_weight", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--budget", type=int, default=19200, help="总共生成的回答条数")
    ap.add_argument("--eval_every", type=int, default=2560, help="每生成多少条回答在验证集上评一次")
    ap.add_argument("--dynamic", action="store_true")
    ap.add_argument("--gpu_mem", type=float, default=0.3)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    shm = f"/dev/shm/{a.tag}"; os.makedirs(shm, exist_ok=True)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from eval import run_eval, summarize

    llm = LLM(a.init, gpu_memory_utilization=a.gpu_mem, max_model_len=2048, seed=a.seed,
              enable_lora=True, max_lora_rank=64, max_loras=1)
    tok = AutoTokenizer.from_pretrained(a.init)
    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)

    train = load_split("train"); val = load_split("val")
    order = list(range(len(train))); random.shuffle(order); cursor = 0

    def next_prompts(k):
        nonlocal cursor, order
        res = []
        for _ in range(k):
            if cursor >= len(order):
                random.shuffle(order); cursor = 0
            res.append(train[order[cursor]]); cursor += 1
        return res

    version = 0

    def sync():
        """把当前 LoRA 存到内存盘，给 vLLM 一个新 id 让它重新加载。"""
        nonlocal version
        version += 1
        d = os.path.join(shm, f"v{version}")
        model.save_pretrained(d)
        old = os.path.join(shm, f"v{version - 2}")
        if os.path.isdir(old):
            shutil.rmtree(old)
        return LoRARequest(f"v{version}", version, d)

    sp = SamplingParams(temperature=a.temp, top_p=1.0, max_tokens=a.max_tokens, n=a.G, seed=None)
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    evlog = open(os.path.join(out, "val_log.jsonl"), "w")

    def do_eval(used):
        lr_ = sync()
        res = run_eval(llm, tok, val, 1024, lr_)
        s = summarize(res); s.update(samples=used, step=step)
        evlog.write(json.dumps(s) + "\n"); evlog.flush()
        print("VAL", json.dumps(s), flush=True)

    used, step, next_eval, t0 = 0, 0, 0, time.time()
    while used < a.budget:
        if used >= next_eval:
            do_eval(used); next_eval += a.eval_every
        lreq = sync()
        tg = time.time()
        groups, gen_groups, rounds = [], [], 0
        # ---- 1-2. 采样与打分 ----
        while True:
            rounds += 1
            qs = next_prompts(a.B)
            outs = llm.generate([build_prompt(tok, q) for q in qs], sp, lora_request=lreq, use_tqdm=False)
            used += a.B * a.G
            for q, o in zip(qs, outs):
                g = []
                for c in o.outputs:
                    r, s_ = reward(c.text, q, a.format_weight); ok, has = s_["correct"], s_["has_answer"]
                    g.append(dict(p=list(o.prompt_token_ids), c=list(c.token_ids), r=r, ok=ok, has=has,
                                  trunc=c.finish_reason == "length"))
                gen_groups.append(g)
                if not a.dynamic or len(set(x["r"] for x in g)) > 1:
                    groups.append(g)
            if not a.dynamic or len(groups) >= a.B or rounds >= 4 or used >= a.budget:
                break
        groups = groups[:a.B]
        t_gen = time.time() - tg
        # ---- 3. 组内归一化优势 ----
        samples = []
        for g in groups:
            rs = np.array([x["r"] for x in g])
            adv = (rs - rs.mean()) / (rs.std(ddof=1) + 1e-4)   # 无偏标准差，与 trl 一致
            for x, ad in zip(g, adv):
                x["adv"] = float(ad); samples.append(x)
        st = dict(step=step, samples=used, rounds=rounds,
                  # 下面这些统计都在“本步生成的全部组”上算（动态采样时包括被丢弃的组）
                  acc=float(np.mean([x["ok"] for g in gen_groups for x in g])),
                  format=float(np.mean([x["has"] for g in gen_groups for x in g])),
                  len=float(np.mean([len(x["c"]) for g in gen_groups for x in g])),
                  trunc=float(np.mean([x["trunc"] for g in gen_groups for x in g])),
                  all_correct=float(np.mean([all(x["ok"] for x in g) for g in gen_groups])),
                  all_wrong=float(np.mean([not any(x["ok"] for x in g) for g in gen_groups])),
                  zero_signal=float(np.mean([len(set(x["r"] for x in g)) == 1 for g in gen_groups])),
                  n_train_groups=len(groups), t_gen=round(t_gen, 1))
        if not samples:
            log.write(json.dumps(st) + "\n"); log.flush(); step += 1; continue
        tt = time.time()
        # ---- 4. old_logp 与 ref_logp（不求梯度）----
        model.eval()
        with torch.no_grad():
            for i in range(0, len(samples), a.micro):
                mb = samples[i:i + a.micro]
                ids, att, cm, npr, Lc = pack(mb, tok.pad_token_id)
                olp = token_logps(model, ids, att, npr, Lc)
                if a.beta > 0:
                    with model.disable_adapter():
                        rlp = token_logps(model, ids, att, npr, Lc)
                for j, s in enumerate(mb):
                    n = len(s["c"])
                    s["old"] = olp[j, :n].cpu()
                    s["ref"] = rlp[j, :n].cpu() if a.beta > 0 else None
        # ---- 5. minibatch 更新 ----
        model.train()
        random.shuffle(samples)
        kls, cfs, losses, gns = [], [], [], []
        for i in range(0, len(samples), a.mb):
            mbatch = samples[i:i + a.mb]
            tot = 0.0
            for k in range(0, len(mbatch), a.micro):
                mb = mbatch[k:k + a.micro]
                ids, att, cm, npr, Lc = pack(mb, tok.pad_token_id)
                logp = token_logps(model, ids, att, npr, Lc)
                old = torch.zeros_like(logp); ref = torch.zeros_like(logp)
                for j, s in enumerate(mb):
                    n = len(s["c"]); old[j, :n] = s["old"].cuda()
                    if a.beta > 0:
                        ref[j, :n] = s["ref"].cuda()
                adv = torch.tensor([s["adv"] for s in mb], device=logp.device)
                per_seq, stt = grpo_loss(logp, old, ref, adv, cm, a.clip, a.beta)
                loss = per_seq.sum() / len(mbatch)   # 在 minibatch 内对回答取平均
                loss.backward(); tot += loss.item()
                kls += stt["kl"].tolist(); cfs += stt["clipfrac"].tolist()
            gns.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step(); opt.zero_grad(set_to_none=True); losses.append(tot)
        st.update(loss=float(np.mean(losses)), kl=float(np.mean(kls)), clipfrac=float(np.mean(cfs)),
                  grad_norm=float(np.mean(gns)), t_train=round(time.time() - tt, 1),
                  elapsed=round(time.time() - t0), mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        log.write(json.dumps(st) + "\n"); log.flush()
        if step % 5 == 0:
            print("STEP", json.dumps(st), flush=True)
        step += 1
    do_eval(used)
    model.save_pretrained(os.path.join(out, "adapter"))
    shutil.rmtree(shm, ignore_errors=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
