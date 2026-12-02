"""额外的难测试集（只评测，不训练）：4 个数、范围 1–50、500 道，种子 4004。
与 train/val/test 按 key（排序后的数 + 目标值）查重，重复的跳过。写到 data/test_hard.jsonl。
用法：python make_hard.py
"""
import json, os, random
import common
from common import DATA_DIR, key, load_split, gen_problem

common.NUM_HI = 50
seen = {key(p) for s in ["train", "val", "test"] for p in load_split(s)}
rng = random.Random(4004); rows = []; skipped = 0
while len(rows) < 500:
    p = gen_problem(rng, 4)
    if key(p) in seen:
        skipped += 1; continue
    seen.add(key(p)); p["id"] = f"test_hard-{len(rows)}"; rows.append(p)
with open(os.path.join(DATA_DIR, "test_hard.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
json.dump(dict(n=4, NUM_HI=50, size=500, seed=4004, skipped_dups=skipped),
          open(os.path.join(DATA_DIR, "test_hard_config.json"), "w"), indent=1)
print("test_hard", len(rows), "skipped", skipped)
