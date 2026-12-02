"""构造 DPO 偏好对：同一任务、同一状态下，一个"好动作"（chosen）和一个"致命动作"（rejected）。
状态来自 SFT 模型在训练任务上的 rollout（eval.py --split train --keep_msgs），用环境的精确可解性判定标注：
  好动作   = 合法、执行后仍有解、所需合成数减 1（最优动作之一，随机选）
  致命动作 = 执行后任务变得无解
三种来源（分开存，用于比较"偏好对来源"的影响）：
  onpolicy：模型自己在该状态下真的输出了致命动作（它第一次把任务做死的那一步）；rejected 就是它的原文输出。
  waste   ：模型在该状态下输出了"不推进"的动作（无效动作白耗一步，或合法但不减少所需合成数），任务暂时仍有解；
            rejected 是它的原文输出。白耗的步数会用掉余量，最终导致超出步数。
            （第一版只用 onpolicy，DPO 后成功率下降，诊断后加入这一类，见 EXPLAIN_ZH.md）
  random  ：模型在该状态下没犯错，从所有候选物品里随机挑一个致命动作当 rejected（构造出来的错）。
用法：python build_pairs.py --pool ../evals/sft_solver_s0_pool_train.jsonl --out ../data/pairs_s0
"""
import argparse, json, os, random
from common import task, good_actions, doom_actions, env_at, crafts_needed


def progress(t, s):
    """模型这一步的原文动作是否推进了（合法且所需合成数减 1，或直接成功）。"""
    e = env_at(t, s["inv"], s["steps_left"]); before = crafts_needed(e)
    e.step(s["action"])
    if e.success:
        return True
    after = crafts_needed(e)
    return e.last_valid and after is not None and before is not None and after == before - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tasks = {}
    out = {"onpolicy": [], "waste": [], "random": []}; seen = set()
    for l in open(a.pool):
        r = json.loads(l)
        t = tasks.setdefault(r["seed"], task(r["seed"]))
        for i, s in enumerate(r["steps"]):
            if not s["solv_before"]:
                break
            key = (r["seed"], json.dumps(sorted(s["inv"].items())), s["steps_left"])
            good = good_actions(t, s["inv"], s["steps_left"])
            base = dict(seed=r["seed"], run=r["run"], step=i, min_crafts=r["min_crafts"],
                        steps_left=s["steps_left"], prompt=r["msgs"][:2 + 2 * i], chosen="craft " + rng.choice(good))
            if not s["solv_after"]:            # 模型自己犯的致命错误
                k = key + ("on", s["action"])
                if k not in seen:
                    seen.add(k); out["onpolicy"].append(dict(base, rejected=s["action"], fmt_ok=s["fmt_ok"],
                                                             valid=s["valid"]))
            elif not progress(t, s):              # 模型自己白耗一步（任务仍有解）
                k = key + ("waste", s["action"])
                if k not in seen:
                    seen.add(k); out["waste"].append(dict(base, rejected=s["action"], fmt_ok=s["fmt_ok"],
                                                          valid=s["valid"]))
            else:
                doom = doom_actions(t, s["inv"], s["steps_left"])
                k = key + ("rand",)
                if doom and k not in seen:
                    seen.add(k); out["random"].append(dict(base, rejected="craft " + rng.choice(doom)))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for k, v in out.items():
        rng.shuffle(v)
        with open(f"{a.out}_{k}.jsonl", "w") as f:
            for x in v:
                f.write(json.dumps(x) + "\n")
    st = {k: len(v) for k, v in out.items()}
    st["onpolicy_rejected_fmt_error"] = sum(not x["fmt_ok"] for x in out["onpolicy"])
    st["onpolicy_rejected_valid_craft"] = sum(x["valid"] for x in out["onpolicy"])
    st["waste_rejected_valid_craft"] = sum(x["valid"] for x in out["waste"])
    json.dump(st, open(f"{a.out}_stats.json", "w"), indent=1)
    print(st)


if __name__ == "__main__":
    main()
