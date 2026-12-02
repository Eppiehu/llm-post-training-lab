"""项目二分析：汇总留出任务上的成功率、分难度、失败类型、偏好对来源、β，以及自采数据的难度分布。
用法：python analyze.py  （读 ROOT/evals、ROOT/runs、ROOT/data，输出 ROOT/analysis/tables.md 与图）
"""
import glob, json, os, re
from collections import defaultdict, Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, SPLITS, task

OUT = os.path.join(ROOT, "analysis")
FAILS = ["success", "doomed", "out_of_steps", "format_error"]


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def groups(split):
    g = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(ROOT, "evals", f"*_{split}.json"))):
        tag = os.path.basename(p)[:-len(f"_{split}.json")]
        if "pool" in tag:
            continue
        g[re.sub(r"_s\d+$", "", tag)].append((tag, json.load(open(p)), jl(p[:-5] + ".jsonl")))
    return g


def cell(xs, pct=True):
    xs = [x * 100 if pct else x for x in xs if x is not None]
    if not xs:
        return "—"
    return f"{np.mean(xs):.1f}" if len(xs) == 1 else f"{np.mean(xs):.1f} [{min(xs):.1f}, {max(xs):.1f}]"


def main_table():
    held, val = groups("held"), groups("val")
    L = ["| 设置 | 种子数 | 留出成功率 | 任一次成功(4 次中) | 平均步数(全部) | 成功时多用的步数 | 动作格式正确率 | 验证集成功率 |",
         "|---|---|---|---|---|---|---|---|"]
    for g, ss in held.items():
        S = [s for _, s, _ in ss]
        L.append(f"| {g} | {len(S)} | {cell([s['success'] for s in S])} | {cell([s['any_success'] for s in S])} | "
                 f"{cell([s['mean_steps'] for s in S], False)} | {cell([s['mean_extra_steps_success'] for s in S], False)} | "
                 f"{cell([s['step_fmt_ok'] for s in S])} | {cell([s['success'] for _, s, _ in val.get(g, [])])} |")
    return "\n".join(L)


def by_difficulty():
    held = groups("held"); ds = [4, 5, 6, 7]
    L = ["| 设置 | " + " | ".join(f"最少合成数={d}" for d in ds) + " |", "|---" * (len(ds) + 1) + "|"]
    for g, ss in held.items():
        cells = []
        for d in ds:
            xs = []
            for _, _, rows in ss:
                r = [x["success"] for x in rows if x["min_crafts"] == d]
                xs.append(sum(r) / len(r) if r else None)
            cells.append(cell(xs))
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    n = Counter(task(s)["min_crafts"] for s in SPLITS["held"])
    L.append("| (任务数) | " + " | ".join(str(n[d]) for d in ds) + " |")
    return "\n".join(L)


def fail_table():
    held = groups("held")
    L = ["| 设置 | " + " | ".join(FAILS) + " |", "|---" * (len(FAILS) + 1) + "|"]
    for g, ss in held.items():
        L.append(f"| {g} | " + " | ".join(cell([s["fail_types"].get(k, 0) for _, s, _ in ss]) for k in FAILS) + " |")
    return "\n".join(L)


def self_data_difficulty():
    """原始模型自采成功轨迹的难度分布 vs 训练任务的难度分布（回答"自采数据是否偏向容易任务"）。"""
    rows = jl(os.path.join(ROOT, "evals", "base_pool_train.jsonl"))
    if not rows:
        return ""
    allt = Counter(r["min_crafts"] for r in rows if r["run"] == 0)
    succ_tasks = {}
    for r in rows:
        if r["success"]:
            succ_tasks[r["seed"]] = r["min_crafts"]
    st = Counter(succ_tasks.values())
    ds = sorted(allt)
    L = ["| 最少合成数 | " + " | ".join(map(str, ds)) + " |", "|---" * (len(ds) + 1) + "|",
         "| 训练任务占比 | " + " | ".join(f"{allt[d] / sum(allt.values()) * 100:.1f}" for d in ds) + " |",
         "| 自采数据（有成功轨迹的任务）占比 | " + " | ".join(f"{st[d] / max(1, sum(st.values())) * 100:.1f}" for d in ds) + " |",
         "| 该难度任务里有成功轨迹的比例 | " + " | ".join(f"{st[d] / allt[d] * 100:.1f}" for d in ds) + " |"]
    return "\n".join(L)


def pair_stats():
    L = []
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "pairs_s*_stats.json"))):
        L.append(f"- {os.path.basename(p)}: {json.load(open(p))}")
    ch = os.path.join(ROOT, "logs", "dpo_init_choice.txt")
    if os.path.exists(ch):
        L.append("- " + open(ch, encoding="utf-8").read().strip())
    return "\n".join(L)


def dpo_curves():
    runs = sorted(glob.glob(os.path.join(ROOT, "runs", "dpo_*")) + glob.glob(os.path.join(ROOT, "runs", "nllonly_*")))
    if not runs:
        return
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    for r in runs:
        T = jl(os.path.join(r, "train_log.jsonl"))
        if not T:
            continue
        x = [t["step"] for t in T]
        for ax, k, ttl in zip(axes, ["loss", "acc", "rc", "rr"],
                              ["DPO 损失项", "隐式奖励准确率", "chosen 隐式奖励 β(logπ−logπref)", "rejected 隐式奖励"]):
            ax.plot(x, [t[k] for t in T], label=os.path.basename(r), lw=1); ax.set_title(ttl); ax.set_xlabel("步")
    axes[-1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "dpo_curves.png"), dpi=120); plt.close(fig)


def sft_curves():
    runs = sorted(glob.glob(os.path.join(ROOT, "runs", "sft_*")))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for r in runs:
        T = jl(os.path.join(r, "train_log.jsonl"))
        if T:
            ax.plot([t["step"] for t in T], [t["loss"] for t in T], label=os.path.basename(r), lw=1)
    ax.set_title("SFT 损失（回答 token 平均 NLL）"); ax.set_xlabel("步"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sft_curves.png"), dpi=120); plt.close(fig)


def step_types():
    """留出 rollout 里每一步动作的类型占比（只统计任务仍有解时的步）：推进 / 无效动作（白耗一步）/ 致命 / 格式错误。"""
    from common import env_at, crafts_needed
    def kind(t, s):
        if not s["fmt_ok"]: return "格式错误"
        if not s["solv_after"]: return "致命"
        if not s["valid"]: return "无效动作"
        e = env_at(t, s["inv"], s["steps_left"]); b = crafts_needed(e); e.step(s["action"])
        return "推进" if e.success or crafts_needed(e) == b - 1 else "合法但不推进"
    K = ["推进", "无效动作", "合法但不推进", "致命", "格式错误"]; T = {}
    L = ["| 运行 | 步数 | " + " | ".join(K) + " |", "|---" * (len(K) + 2) + "|"]
    for g, ss in groups("held").items():
        for tag, _, rows in ss:
            c = Counter()
            for r in rows:
                t = T.setdefault(r["seed"], task(r["seed"]))
                for st in r["steps"]:
                    if st["solv_before"]:
                        c[kind(t, st)] += 1
            n = sum(c.values())
            L.append(f"| {tag} | {n} | " + " | ".join(f"{c[k] / n * 100:.1f}" for k in K) + " |")
    return "\n".join(L)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    parts = ["## 留出任务（300 个任务 × 4 次，temp 0.7；多种子为 均值 [最小, 最大]，单位 % 或 步）", main_table(),
             "## 按难度（最少合成数）分组的留出成功率（%）", by_difficulty(),
             "## 失败类型（占全部 episode 的 %）", fail_table(),
             "## 每步动作类型（%，只计任务仍有解时的步）", step_types(),
             "## 自采成功轨迹的难度分布（%）", self_data_difficulty(),
             "## 偏好对统计", pair_stats()]
    t = "\n\n".join(p for p in parts if p)
    open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write(t + "\n")
    print(t)
    dpo_curves(); sft_curves()


if __name__ == "__main__":
    main()
