"""公共部分：路径、提示词、数据划分、答案抽取、奖励。所有脚本共用，保证评测口径一致。"""
import json, os, re, random

ROOT = os.environ.get("PROJ_ROOT", "/root/autodl-tmp/proj1")
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DATA_DIR = os.path.join(ROOT, "data")

# Qwen 数学模型常用的指令：要求把最终答案放进 \boxed{}
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def build_prompt(tok, question):
    msgs = [{"role": "user", "content": f"{question}\n{INSTRUCTION}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------- 数据 ----------------
def gold_answer(answer_field):
    """GSM8K 参考答案在 '#### ' 之后。"""
    return answer_field.split("####")[-1].strip().replace(",", "")


def sft_target(answer_field):
    """把 GSM8K 参考解答转成 SFT 目标：去掉 <<48/2=24>> 计算器标注，结尾改成 \\boxed{}。"""
    body, ans = answer_field.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe final answer is \\boxed{{{ans.strip().replace(',', '')}}}."


def make_splits(val_size=500, seed=0):
    """官方 test 只做最终评测；从官方 train 切 val_size 条做验证集（调参、训练曲线）。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    train = [dict(question=r["question"], answer=r["answer"]) for r in ds["train"]]
    test = [dict(question=r["question"], answer=r["answer"]) for r in ds["test"]]
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    val = [train[i] for i in idx[:val_size]]
    tr = [train[i] for i in idx[val_size:]]
    for name, rows in [("train", tr), ("val", val), ("test", test)]:
        with open(os.path.join(DATA_DIR, f"{name}.jsonl"), "w") as f:
            for i, r in enumerate(rows):
                r["id"] = f"{name}-{i}"
                r["gold"] = gold_answer(r["answer"])
                f.write(json.dumps(r) + "\n")
    print({k: len(v) for k, v in [("train", tr), ("val", val), ("test", test)]})


def load_split(name):
    with open(os.path.join(DATA_DIR, f"{name}.jsonl")) as f:
        return [json.loads(l) for l in f]


# ---------------- 答案抽取 ----------------
def last_boxed(text):
    """取最后一个 \\boxed{...} 的内容，支持嵌套花括号。没有则返回 None。"""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def to_number(s):
    """把抽出的答案字符串规范成数值：去掉逗号、$、%、\\text{...}、\\frac 简单形式等。"""
    if s is None:
        return None
    s = s.replace(",", "").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:mathrm|textbf)\{([^}]*)\}", r"\1", s)
    m = re.fullmatch(r"\s*\\d?frac\{(-?\d+)\}\{(\d+)\}\s*", s)
    if m:
        return float(m.group(1)) / float(m.group(2))
    nums = _NUM.findall(s)
    if not nums:
        return None
    return float(nums[-1])  # 如 "x = 18" 取 18


def extract(text):
    """严格规则：只认最后一个 \\boxed{}。返回 (数值或None, 是否有boxed)。"""
    b = last_boxed(text)
    return to_number(b), b is not None


def extract_lenient(text):
    """宽松规则（只用于对照抽取误判）：没有 boxed 时取全文最后一个数。"""
    v, has = extract(text)
    if has:
        return v
    nums = _NUM.findall(text.replace(",", ""))
    return float(nums[-1]) if nums else None


def is_correct(pred, gold):
    return pred is not None and abs(pred - float(gold)) < 1e-4


def reward(text, gold, format_weight=0.0):
    """奖励 = 正确性(0/1) + format_weight * 是否给出 boxed。返回 (奖励, 是否正确, 是否有boxed)。"""
    v, has = extract(text)
    c = is_correct(v, gold)
    return float(c) + format_weight * float(has), c, has
