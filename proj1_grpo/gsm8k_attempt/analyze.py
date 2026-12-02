"""分析：汇总评测结果成表，画训练曲线。
用法：python analyze.py   （读 ROOT/evals 与 ROOT/runs，输出到 ROOT/analysis）
"""
import glob, json, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT

OUT = os.path.join(ROOT, "analysis")


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def table():
    """test 集结果：按去掉 _s<seed> 后的组名聚合，给均值和范围。"""
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(ROOT, "evals", "*_test.json"))):
        s = json.load(open(p))
        groups[re.sub(r"_s\d+$", "", s["tag"])].append(s)
    lines = ["| 设置 | 种子数 | 正确率 均值 [最小, 最大] | 格式率 | 宽松抽取正确率 | 平均长度 | 截断率 | 各种子 |",
             "|---|---|---|---|---|---|---|---|"]
    for g, ss in groups.items():
        acc = [s["acc"] * 100 for s in ss]
        f = lambda k: np.mean([s[k] for s in ss])
        lines.append(f"| {g} | {len(ss)} | {np.mean(acc):.1f} [{min(acc):.1f}, {max(acc):.1f}] | "
                     f"{f('format_rate')*100:.1f} | {f('lenient_acc')*100:.1f} | {f('mean_len'):.0f} | "
                     f"{f('truncated')*100:.1f} | {', '.join(f'{x:.1f}' for x in acc)} |")
    return "\n".join(lines)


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


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    t = table()
    open(os.path.join(OUT, "test_table.md"), "w").write(t + "\n")
    print(t)
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "plots.json"))) \
        if os.path.exists(os.path.join(os.path.dirname(__file__), "plots.json")) else {}
    for name, prefixes in cfg.items():
        curves(prefixes, name)
        print("plot", name)


if __name__ == "__main__":
    main()
