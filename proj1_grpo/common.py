"""Countdown（凑数）任务：生成器、提示词、判分。所有脚本共用，保证评测口径一致。
题目：给定 n 个整数和一个目标值，写出一个算式，每个数恰好用一次，只用 + - * / 和括号，结果等于目标。
题目由程序现场生成（不同 split 用不同随机种子，并去重），模型不可能在预训练中见过同一批题。
"""
import ast, json, os, random, re
from fractions import Fraction

ROOT = os.environ.get("PROJ_ROOT", "/root/autodl-tmp/proj1cd")
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DATA_DIR = os.path.join(ROOT, "data")

# 难度参数（基线不在 10%-60% 时调这里，并在 RESULTS 里记录）
N_CHOICES = [int(x) for x in os.environ.get("CD_N", "2,3").split(",")]   # 每题几个数（均匀抽取）
N_NUMS = N_CHOICES
NUM_LO, NUM_HI = 1, int(os.environ.get("CD_HI", 30))
TARGET_LO, TARGET_HI = 1, 200
SPLIT_SEEDS = {"train": 1001, "val": 2002, "test": 3003}
SPLIT_SIZES = {"train": 8000, "val": 300, "test": 1000}

OPS = ["+", "-", "*", "/"]


# ---------------- 生成 ----------------
def _random_solution(rng, nums):
    """把 nums 随机两两合并成一个算式（保证每步结果是正整数），返回 (表达式字符串, 值)。"""
    items = [(str(x), x) for x in nums]
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        (ea, a), (eb, b) = items[i], items[j]
        cand = [("+", a + b), ("*", a * b)]
        if a > b: cand.append(("-", a - b))
        if b != 0 and a % b == 0 and b != 1: cand.append(("/", a // b))
        op, v = rng.choice(cand)
        items = [it for k, it in enumerate(items) if k not in (i, j)] + [(f"({ea} {op} {eb})", v)]
    return items[0]


def gen_problem(rng, n=None):
    n = n or rng.choice(N_CHOICES)
    while True:
        nums = [rng.randint(NUM_LO, NUM_HI) for _ in range(n)]
        expr, target = _random_solution(rng, nums)
        if TARGET_LO <= target <= TARGET_HI and target not in nums:
            return dict(nums=nums, target=target, ref=expr, n=n)


def key(p):
    return (tuple(sorted(p["nums"])), p["target"])


def make_splits():
    """test 优先，其次 val，最后 train；后生成的 split 跳过与前面重复的题，三者互不重叠。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    seen = set(); out = {}
    for name in ["test", "val", "train"]:
        rng = random.Random(SPLIT_SEEDS[name]); rows = []
        while len(rows) < SPLIT_SIZES[name]:
            p = gen_problem(rng)
            if key(p) in seen:   # 2 个数的题总量有限（约 1400 道），用完后 train 只会补进 3 个数的题
                continue
            seen.add(key(p)); p["id"] = f"{name}-{len(rows)}"; rows.append(p)
        out[name] = rows
        with open(os.path.join(DATA_DIR, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    comp = {k: {n: sum(r["n"] == n for r in v) for n in N_CHOICES} for k, v in out.items()}
    json.dump(dict(N_CHOICES=N_CHOICES, NUM_HI=NUM_HI, TARGET=[TARGET_LO, TARGET_HI], seeds=SPLIT_SEEDS,
                   sizes=SPLIT_SIZES, composition=comp), open(os.path.join(DATA_DIR, "config.json"), "w"), indent=1)
    print(comp)


def load_split(name):
    with open(os.path.join(DATA_DIR, f"{name}.jsonl")) as f:
        return [json.loads(l) for l in f]


# ---------------- 提示词 ----------------
def build_prompt(tok, p):
    nums = ", ".join(map(str, p["nums"]))
    t = p["target"]
    q = (f"Using the numbers [{nums}], create an equation that equals {t}. "
         f"You can use +, -, *, / and parentheses. Use each of the given numbers exactly once and no other numbers. "
         f"First reason inside <think> </think> tags: try different combinations and compute each one "
         f"until you find one that equals {t}. Then write the final expression (only the given numbers and operators, "
         f"without the result) inside <answer> </answer> tags.")
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


# ---------------- 判分 ----------------
_ANS = re.compile(r"<answer>(.*?)</answer>", re.S)
_ALLOWED = re.compile(r"^[\d\s+\-*/().]+$")


def _eval_node(node, used):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used.append(node.value); return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
        a, b = _eval_node(node.left, used), _eval_node(node.right, used)
        if isinstance(node.op, ast.Add): return a + b
        if isinstance(node.op, ast.Sub): return a - b
        if isinstance(node.op, ast.Mult): return a * b
        if b == 0: raise ZeroDivisionError
        return a / b
    raise ValueError("不允许的语法")   # 一元负号、小数、幂、函数调用等一律不认


def score(text, p):
    """返回 dict：has_answer 有<answer>；parse_ok 能解析；nums_ok 恰好用了给定的数；correct 结果等于目标。"""
    r = dict(has_answer=False, parse_ok=False, nums_ok=False, correct=False, expr=None)
    m = _ANS.findall(text)
    if not m:
        return r
    r["has_answer"] = True
    e = m[-1].strip().replace("×", "*").replace("÷", "/").replace("−", "-").replace("x", "*")
    if "=" in e:            # 模型常写成 "a + b = 24"：取等号左边
        e = e.split("=")[0].strip()
    r["expr"] = e
    if not e or not _ALLOWED.match(e):
        return r
    used = []
    try:
        v = _eval_node(ast.parse(e, mode="eval"), used)
    except Exception:
        return r
    r["parse_ok"] = True
    r["nums_ok"] = sorted(used) == sorted(p["nums"])
    r["correct"] = r["nums_ok"] and v == p["target"]
    return r


def reward(text, p, format_weight=0.0):
    s = score(text, p)
    return float(s["correct"]) + format_weight * float(s["has_answer"]), s


def failure_type(s, truncated):
    if s["correct"]: return "correct"
    if truncated and not s["has_answer"]: return "truncated"
    if not s["has_answer"]: return "no_answer"
    if not s["parse_ok"]: return "unparsable"
    if not s["nums_ok"]: return "wrong_numbers"
    return "wrong_value"


if __name__ == "__main__":   # 判分函数自测
    P = dict(nums=[3, 5, 7, 2], target=32)
    T = [("<answer>(7 + 2) * 3 + 5</answer>", True),                 # 正确
         ("推理... <answer>(7 + 2) * 3 + 5 = 32</answer>", True),       # 带等号也认
         ("<answer>(7 + 2) × 3 + 5</answer>", True),                   # × 号
         ("<answer>wrong</answer> ... <answer>(7 + 2) * 3 + 5</answer>", True),  # 取最后一个
         ("(7 + 2) * 3 + 5", False),                                   # 没有标签
         ("<answer>(7 + 2) * 3 + 5 + 0</answer>", False),              # 多用了数
         ("<answer>(7 + 2) * 3 + 6 - 1</answer>", False),              # 用了没给的数
         ("<answer>7 * 3 + 5 + 2 * 3</answer>", False),                # 3 用两次
         ("<answer>(7 + 3) * 2 + 5</answer>", False),                  # 数对但值=25
         ("<answer>2 ** 5 + 7 - 3 - 5 + 1</answer>", False),           # 幂不允许
         ("<answer>7 / (3 - 3) + 5 + 2</answer>", False)]              # 除零
    for t, want in T:
        got = score(t, P)["correct"]
        assert got == want, (t, score(t, P))
    rng = random.Random(0)
    for _ in range(2000):   # 生成器给出的参考解必须被判为正确
        q = gen_problem(rng)
        assert score(f"<answer>{q['ref']}</answer>", q)["correct"], q
    print("score self-test passed:", len(T), "cases; 2000 generator refs verified")
    print([gen_problem(rng) for _ in range(3)])
