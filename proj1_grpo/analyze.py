"""分析：汇总评测结果成表，画训练曲线。只读评测与训练日志，不训练。
用法：python analyze.py   （读 ROOT/evals 与 ROOT/runs，输出到 ROOT/analysis）

指标（都由逐条评测记录 evals/<tag>_<split>.jsonl 重新计算）：
  acc        正确率
  fmt        格式正确率：<answer> 里有一个能解析的算式（失败类型不是 no_answer / truncated / unparsable）
  acc|fmt    格式正确的回答里答对的比例。acc = fmt × acc|fmt
  分解       相对原始模型的提升 Δacc = (fmt1 − fmt0)·c0  +  fmt1·(c1 − c0)
             前一项记为"来自格式"，后一项记为"来自会算"（c = acc|fmt），两项相加正好等于 Δacc。
主要数字用 test 里 3 个数的子集；2 个数子集只作参考；test_hard = 4 个数、1–50、500 道，只评测不训练。
"""
import glob, json, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT

OUT = os.path.join(ROOT, "analysis")
ORDER = ["base", "rft", "grpo_rft", "grpo_base"]
NAMES = {"base": "原始模型", "rft": "拒绝采样 SFT", "grpo_rft": "RFT → GRPO", "grpo_base": "原始模型 → GRPO"}
BAD_FMT = {"no_answer", "truncated", "unparsable"}


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def metrics(rows):
    n = len(rows)
    if n == 0:
        return None
    f = sum(r["fail"] not in BAD_FMT for r in rows); c = sum(r["correct"] for r in rows)
    return dict(n=n, acc=c / n, fmt=f / n, cond=c / f if f else 0.0)


def collect(split, subset=None):
    """{组名: [每个种子的 metrics]}；subset = 数字个数（2/3）或 None。"""
    g = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(ROOT, "evals", f"*_{split}.jsonl"))):
        tag = os.path.basename(p)[:-len(f"_{split}.jsonl")]
        grp = re.sub(r"_s\d+$", "", tag)
        if grp not in ORDER:
            continue
        rows = [r for r in jl(p) if subset is None or len(r["nums"]) == subset]
        g[grp].append(dict(metrics(rows), tag=tag))
    return g


def fmt_cell(xs):
    xs = [x * 100 for x in xs]
    return f"{np.mean(xs):.1f}" if len(xs) == 1 else f"{np.mean(xs):.1f} [{min(xs):.1f}, {max(xs):.1f}]"


def acc_table():
    """test 全部 / 3 个数 / 2 个数 / test_hard 的正确率，均值 [最小, 最大]。"""
    cols = [("test", 3, "test·3 个数（主）"), ("test", 2, "test·2 个数（参考）"), ("test", None, "test·全部"),
            ("test_hard", None, "难测试集·4 个数")]
    data = {c: collect(c[0], c[1]) for c in cols}
    L = ["| 模型 | 种子数 | " + " | ".join(c[2] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for g in ORDER:
        if g not in data[cols[0]]:
            continue
        cells = [fmt_cell([m["acc"] for m in data[c].get(g, [])]) if data[c].get(g) else "—" for c in cols]
        L.append(f"| {NAMES[g]} | {len(data[cols[0]][g])} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def decomp_table(split, subset, title):
    """格式正确率、格式正确时的正确率，以及相对原始模型的提升分解。"""
    d = collect(split, subset)
    if "base" not in d:
        return ""
    b = d["base"][0]
    L = [f"**{title}**", "",
         "| 模型 | 正确率 | 格式正确率 | 格式正确时答对比例 | Δ正确率(相对原始) | 其中来自格式 | 其中来自会算 |",
         "|---|---|---|---|---|---|---|"]
    for g in ORDER:
        if g not in d:
            continue
        ms = d[g]
        dacc = [m["acc"] - b["acc"] for m in ms]
        dfmt = [(m["fmt"] - b["fmt"]) * b["cond"] for m in ms]
        dcal = [m["fmt"] * (m["cond"] - b["cond"]) for m in ms]
        L.append(f"| {NAMES[g]} | {fmt_cell([m['acc'] for m in ms])} | {fmt_cell([m['fmt'] for m in ms])} | "
                 f"{fmt_cell([m['cond'] for m in ms])} | "
                 + (" | ".join(fmt_cell(x) for x in (dacc, dfmt, dcal)) if g != "base" else "— | — | —") + " |")
    return "\n".join(L)


def fail_table(split, subset):
    d = defaultdict(lambda: defaultdict(list))
    for p in sorted(glob.glob(os.path.join(ROOT, "evals", f"*_{split}.jsonl"))):
        tag = os.path.basename(p)[:-len(f"_{split}.jsonl")]; grp = re.sub(r"_s\d+$", "", tag)
        if grp not in ORDER:
            continue
        rows = [r for r in jl(p) if subset is None or len(r["nums"]) == subset]
        for k in ["correct", "no_answer", "truncated", "unparsable", "wrong_numbers", "wrong_value"]:
            d[grp][k].append(sum(r["fail"] == k for r in rows) / len(rows))
        d[grp]["len"].append(np.mean([r["n_tokens"] for r in rows]) / 100)   # /100 以复用百分比格式
    ks = ["correct", "no_answer", "truncated", "unparsable", "wrong_numbers", "wrong_value"]
    L = ["| 模型 | " + " | ".join(ks) + " | 平均长度(token) |", "|---" * (len(ks) + 2) + "|"]
    for g in ORDER:
        if g in d:
            L.append(f"| {NAMES[g]} | " + " | ".join(fmt_cell(d[g][k]) for k in ks)
                     + f" | {np.mean(d[g]['len']) * 100:.0f} |")
    return "\n".join(L)


def zero_signal_table():
    """GRPO 训练中无信号组（组内全对或全错）的比例：前 10 步 / 后 10 步 / 全程。"""
    L = ["| 运行 | 前10步 | 后10步 | 全程 | 其中全对(后10步) | 其中全错(后10步) |", "|---|---|---|---|---|---|"]
    for r in sorted(glob.glob(os.path.join(ROOT, "runs", "grpo_*"))):
        T = jl(os.path.join(r, "train_log.jsonl"))
        if not T:
            continue
        z = [t["zero_signal"] for t in T]; m = lambda xs: f"{np.mean(xs) * 100:.1f}"
        L.append(f"| {os.path.basename(r)} | {m(z[:10])} | {m(z[-10:])} | {m(z)} | "
                 f"{m([t['all_correct'] for t in T[-10:]])} | {m([t['all_wrong'] for t in T[-10:]])} |")
    return "\n".join(L)


def curves(prefixes, name, keys=("acc", "zero_signal", "len", "kl")):
    """prefixes: {图例: run 目录名前缀}；同一前缀下多个种子画均值线+范围阴影，横轴=已生成的回答条数。"""
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(4.2 * (len(keys) + 1), 3.4))
    for label, pre in prefixes.items():
        runs = sorted(glob.glob(os.path.join(ROOT, "runs", pre + "_s*")))
        if not runs:
            continue
        for ax, k in zip(axes, keys):
            ys = []
            for r in runs:
                L = jl(os.path.join(r, "train_log.jsonl"))
                x = np.array([d["samples"] for d in L]); y = np.array([d.get(k, np.nan) for d in L], float)
                w = 5  # 滑动平均
                if len(y) > w:
                    y = np.convolve(y, np.ones(w) / w, mode="valid"); x = x[w - 1:]
                ys.append((x, y))
            n = min(len(y) for _, y in ys)
            Y = np.stack([y[:n] for _, y in ys]); X = ys[0][0][:n]
            ax.plot(X, Y.mean(0), label=label); ax.fill_between(X, Y.min(0), Y.max(0), alpha=0.2)
            ax.set_title({"acc": "训练采样正确率", "zero_signal": "无信号组比例", "len": "回答长度(token)",
                          "kl": "KL(对参考策略)"}.get(k, k)); ax.set_xlabel("已生成回答条数")
        ax = axes[-1]; ys = []
        for r in runs:
            V = jl(os.path.join(r, "val_log.jsonl"))
            ys.append((np.array([d["samples"] for d in V]), np.array([d["acc"] * 100 for d in V])))
        n = min(len(y) for _, y in ys); Y = np.stack([y[:n] for _, y in ys])
        ax.plot(ys[0][0][:n], Y.mean(0), marker="o", label=label)
        ax.fill_between(ys[0][0][:n], Y.min(0), Y.max(0), alpha=0.2)
        ax.set_title("验证集正确率(%)"); ax.set_xlabel("已生成回答条数")
    axes[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".png"), dpi=120); plt.close(fig)


def len4k_table():
    """补充评测：生成上限 1024（主表）vs 4096，同一批模型。只评测。"""
    cols = [("test", 3, "test·3 个数"), ("test_hard", None, "难测试集")]
    L = ["| 模型 | 上限 | " + " | ".join(f"{c[2]} 正确率 | {c[2]} 截断率 | {c[2]} 平均长度" for c in cols) + " |",
         "|---" * (2 + 3 * len(cols)) + "|"]
    for g in ORDER:
        for suf, lim in (("", 1024), ("_len4k", 4096)):
            cells, ok = [], False
            for split, sub, _ in cols:
                acc, tr, ln = [], [], []
                for p in sorted(glob.glob(os.path.join(ROOT, "evals", f"{g}{suf}_s*_{split}.jsonl"))) + sorted(glob.glob(os.path.join(ROOT, "evals", f"{g}{suf}_{split}.jsonl"))):
                    rows = [r for r in jl(p) if sub is None or len(r["nums"]) == sub]
                    acc.append(sum(r["correct"] for r in rows) / len(rows))
                    tr.append(sum(r["fail"] == "truncated" for r in rows) / len(rows))
                    ln.append(np.mean([r["n_tokens"] for r in rows]))
                ok |= bool(acc)
                cells += [fmt_cell(acc), fmt_cell(tr), f"{np.mean(ln):.0f}"] if acc else ["—"] * 3
            if ok:
                L.append(f"| {NAMES[g]} | {lim} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    parts = ["## 正确率（%，多种子为 均值 [最小, 最大]）", acc_table(),
             "## 提升拆分：格式 vs 会算（%）",
             decomp_table("test", 3, "test·3 个数（主）"), decomp_table("test", 2, "test·2 个数（参考）"),
             decomp_table("test_hard", None, "难测试集·4 个数"),
             "## 失败类型（test·3 个数，占比 %）", fail_table("test", 3),
             "## 失败类型（难测试集，占比 %）", fail_table("test_hard", None),
             "## GRPO 无信号组比例（%）", zero_signal_table(),
             "## 补充：生成上限 1024 vs 4096（只评测，主表用 1024）", len4k_table()]
    t = "\n\n".join(p for p in parts if p)
    open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write(t + "\n")
    print(t)
    pj = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots.json")
    for name, prefixes in (json.load(open(pj, encoding="utf-8")) if os.path.exists(pj) else {}).items():
        curves(prefixes, name)
        print("plot", name)


if __name__ == "__main__":
    main()
