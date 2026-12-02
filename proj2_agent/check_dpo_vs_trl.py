"""数值对照：自己写的 DPO 与 trl 1.18 的 DPOTrainer._compute_loss（loss_type=sigmoid）。
1) logp：dpo.seq_logps（左填充、批量、只算末尾 K 个位置）vs 逐条不填充的完整前向。
2) 损失与梯度：把逐条不填充算出的逐 token logp 包成 trl 期望的模型输出（log_probs 等字段），
   用一个假 self 调 trl 的 _compute_loss；与 dpo.dpo_loss 的损失、LoRA 梯度逐项比较。
用法：python check_dpo_vs_trl.py --pairs ../data/pairs_s0_onpolicy.jsonl
"""
import argparse, json, types
from collections import defaultdict
import torch
from trl import DPOTrainer
from common import BASE_MODEL
from dpo import encode_pair, seq_logps, dpo_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.1)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32).cuda()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
    torch.manual_seed(0)
    for n, p in model.named_parameters():          # LoRA B 随机化，让策略 ≠ 参考，损失非平凡
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    pairs = [json.loads(l) for _, l in zip(range(a.n), open(a.pairs))]
    data = [encode_pair(tok, p) for p in pairs]
    N = len(data)
    seqs = [(p, c) for p, c, _ in data] + [(p, r) for p, _, r in data]
    with torch.no_grad(), model.disable_adapter():
        ref = seq_logps(model, seqs, tok.pad_token_id)
    lora = [p for p in model.parameters() if p.requires_grad]

    # --- 我的实现 ---
    mine = seq_logps(model, seqs, tok.pad_token_id)
    loss_m, _, _ = dpo_loss(mine[:N], mine[N:], ref[:N], ref[N:], a.beta)
    loss_m = loss_m.mean(); g_m = torch.autograd.grad(loss_m, lora)

    # --- 逐条不填充的 logp，按 trl 的布局（右填充，[chosen..., rejected...]，completion_mask）---
    L = max(len(p) + len(r) for p, r in seqs)
    per_tok = torch.zeros(2 * N, L - 1, device="cuda"); cmask = torch.zeros(2 * N, L, dtype=torch.long, device="cuda")
    for i, (p, r) in enumerate(seqs):
        x = torch.tensor([p + r]).cuda()
        lp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1).gather(-1, x[0, 1:, None]).squeeze(-1)
        m = torch.zeros(len(p) + len(r) - 1, device="cuda"); m[len(p) - 1:] = 1
        per_tok[i, :len(m)] = lp * m; cmask[i, len(p):len(p) + len(r)] = 1
    logp_diff = (per_tok.sum(1) - mine).abs().max().item()

    class FakeOut:
        pass
    o = FakeOut(); o.log_probs = per_tok; o.entropy = torch.zeros_like(per_tok)
    o.mean_logits = torch.zeros_like(per_tok); o.is_top1 = torch.zeros_like(per_tok, dtype=torch.bool)

    class FakeModel:
        training = True
        def __call__(self, **kw):
            return o
    acc = types.SimpleNamespace(device="cuda", gather_for_metrics=lambda x: x, gather=lambda x: x)
    fake = types.SimpleNamespace(model=FakeModel(), accelerator=acc, aux_loss_enabled=False, ld_alpha=None,
                                 precompute_ref_logps=True, f_divergence_type="reverse_kl", loss_types=["sigmoid"],
                                 loss_weights=[1.0], beta=a.beta, use_weighting=False, label_smoothing=0.0,
                                 _metrics={"train": defaultdict(list)}, _total_train_tokens=0, _tp_size=1)
    inputs = dict(input_ids=torch.zeros(2 * N, L, dtype=torch.long, device="cuda"),
                  attention_mask=torch.ones(2 * N, L, dtype=torch.long, device="cuda"),
                  completion_mask=cmask, ref_chosen_logps=ref[:N], ref_rejected_logps=ref[N:])
    loss_t = DPOTrainer._compute_loss(fake, FakeModel(), inputs, False)
    g_t = torch.autograd.grad(loss_t, lora)
    gd = max((x - y).abs().max().item() for x, y in zip(g_m, g_t))
    gs = max(x.abs().max().item() for x in g_t)
    res = dict(n_pairs=N, logp_max_abs_diff=logp_diff, loss_mine=loss_m.item(), loss_trl=loss_t.item(),
               loss_abs_diff=abs(loss_m.item() - loss_t.item()), grad_max_abs_diff=gd, grad_max_abs=gs,
               trl_reward_acc=fake._metrics["train"]["rewards/accuracies"])
    print(json.dumps(res, indent=1))
    ok = logp_diff < 1e-3 and res["loss_abs_diff"] < 1e-5 and gd < 1e-3 * max(gs, 1e-8) + 1e-7
    print("ALL OK" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
