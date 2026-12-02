"""把自己写的 GRPO 和 trl 1.18 的实现在小规模上对数值。
1) 优势：自己的组内归一化 vs trl 的 nanstd 公式。
2) 损失：同一组 logp/old/ref/advantage 输入，自己的 grpo_loss vs trl GRPOTrainer._compute_loss（loss_type='grpo'）。
   trl 的方法需要 trainer 对象，这里用一个只带必要属性的替身对象调用它，算概率的函数换成直接返回给定的 logp。
3) 梯度：两者对 logp 的梯度。
4) token_logps：padding 后批量计算 vs 每条单独、不 padding 计算（防止错位）。
"""
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from trl import GRPOTrainer
from trl.trainer.utils import nanstd
from grpo import grpo_loss, token_logps, pack

torch.manual_seed(0)
ok = True

# ---- 1. 优势 ----
G = 8
r = torch.tensor([[1, 0, 0, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0.]])
trl_adv = (r - r.mean(1, keepdim=True)) / (nanstd(r, dim=1, keepdim=True) + 1e-4)
mine = np.stack([(x - x.mean()) / (x.std(ddof=1) + 1e-4) for x in r.numpy()])
d = np.abs(trl_adv.numpy() - mine).max(); print("advantage max diff", d); ok &= d < 1e-5

# ---- 2/3. 损失与梯度 ----
b, L = 6, 12
mask = (torch.arange(L)[None] < torch.tensor([12, 7, 9, 3, 12, 5])[:, None]).float()
base = -torch.rand(b, L) * 3
old = base + 0.3 * torch.randn(b, L)   # 让 ratio 偏离 1，触发裁剪
ref = base + 0.2 * torch.randn(b, L)
adv = torch.randn(b)

for beta in [0.0, 0.04]:
    lp1 = base.clone().requires_grad_(); lp2 = base.clone().requires_grad_()
    per_seq, _ = grpo_loss(lp1, old, ref, adv, mask, 0.2, beta)
    my_loss = per_seq.mean(); my_loss.backward()

    fake = SimpleNamespace(
        loss_type="grpo", beta=beta, epsilon_low=0.2, epsilon_high=0.2, top_entropy_quantile=1.0,
        off_policy_mask_threshold=None, importance_sampling_level="token", use_vllm=False,
        aux_loss_enabled=False, current_gradient_accumulation_steps=1, model=SimpleNamespace(training=True),
        _entropy_bonus_enabled=False, use_adaptive_entropy=False,
        args=SimpleNamespace(use_bias_correction_kl=False, delta=None),
        accelerator=SimpleNamespace(gather=lambda x: x, reduce=lambda x, **k: x, gather_for_metrics=lambda x: x, num_processes=1, sync_gradients=True),
        _metrics=defaultdict(lambda: defaultdict(list)),
        _get_per_token_logps_and_entropies=lambda *a, **k: (lp2, torch.zeros_like(lp2), None),
    )
    inputs = dict(prompt_ids=torch.zeros(b, 1, dtype=torch.long), prompt_mask=torch.ones(b, 1),
                  completion_ids=torch.zeros(b, L, dtype=torch.long), completion_mask=mask,
                  advantages=adv, old_per_token_logps=old, ref_per_token_logps=ref)
    try:
        trl_loss = GRPOTrainer._compute_loss(fake, None, inputs)
    except Exception as e:  # trl 在算完 loss 后还会记日志，替身对象缺属性时把错误打印出来
        print("trl call failed:", repr(e)); ok = False; continue
    trl_loss.backward()
    dl = abs(my_loss.item() - trl_loss.item()); dg = (lp1.grad - lp2.grad).abs().max().item()
    print(f"beta={beta}: my={my_loss.item():.6f} trl={trl_loss.item():.6f} loss diff={dl:.2e} grad diff={dg:.2e}")
    ok &= dl < 1e-6 and dg < 1e-6

# ---- 4. token_logps 对齐 ----
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import BASE_MODEL
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32).cuda().eval()
samples = [dict(p=tok("What is 2+3?")["input_ids"], c=tok(" It is 5.")["input_ids"]),
           dict(p=tok("Name a fruit that is red and round, please.")["input_ids"], c=tok(" Apple")["input_ids"]),
           dict(p=tok("Hi")["input_ids"], c=tok(" Hello there, how can I help you today?")["input_ids"])]
with torch.no_grad():
    ids, att, cm, npr, Lc = pack(samples, tok.pad_token_id)
    batched = token_logps(model, ids, att, npr, Lc)
    for i, s in enumerate(samples):
        x = torch.tensor([s["p"] + s["c"]]).cuda()
        lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1).gather(-1, x[0, 1:, None]).squeeze(-1)
        single = lp[len(s["p"]) - 1:]
        d = (single - batched[i, :len(s["c"])]).abs().max().item()
        print(f"token_logps sample {i}: max diff {d:.2e}"); ok &= d < 1e-3
print("ALL OK" if ok else "MISMATCH")
