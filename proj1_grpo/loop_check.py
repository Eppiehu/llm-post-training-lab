"""补充分析：生成上限 4096 时仍被截断的回答，有多少是重复循环。
判定（粗略）：回答最后 60 个字符在最后 600 个字符里出现 ≥3 次，记为"循环"。只读评测结果。
用法：python loop_check.py   （读 ROOT/evals/*len4k*_test.jsonl 与 *_test_hard.jsonl）
"""
import glob, json, os
from common import ROOT


def is_loop(t):
    tail = t[-600:]
    return tail.count(tail[-60:]) >= 3


for split in ("test", "test_hard"):
    for p in sorted(glob.glob(os.path.join(ROOT, "evals", f"*len4k*_{split}.jsonl"))):
        rows = [json.loads(l) for l in open(p)]
        tr = [r for r in rows if r["fail"] == "truncated"]
        n = sum(is_loop(r["output"]) for r in tr)
        print(f"{os.path.basename(p)}: 截断 {len(tr)}/{len(rows)}，其中循环 {n}（{n / max(1, len(tr)) * 100:.0f}%）")
