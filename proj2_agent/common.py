"""项目二公共部分：任务划分、求解器、批量多轮 rollout（vLLM）、失败类型、提示词。
环境 env.py 原样复制自 rollback/env.py（CraftLite），只读调用，不改动态。
"""
import json, os, random, re
from env import make_task, CraftEnv, SYSTEM, task_prompt

ROOT = os.environ.get("PROJ2_ROOT", "/root/autodl-tmp/proj2")
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EXTRA_STEPS = 6                     # 任务书：extra_steps=6
# 三组种子区间互不相交：训练任务 / 验证任务（从训练分布另取，只用于调参与选择）/ 留出任务（只用于最终评测）
SPLITS = {"train": range(0, 3000), "val": range(50000, 50200), "held": range(100000, 100300)}


def task(seed):
    return make_task(seed, extra_steps=EXTRA_STEPS)


def task_key(t):
    return json.dumps([t["target"], sorted((k, sorted(v.items())) for k, v in t["recipes"].items()),
                       sorted(t["inventory"].items())])


def tasks(split):
    return [task(s) for s in SPLITS[split]]


def check_disjoint():
    keys = {sp: {task_key(t) for t in tasks(sp)} for sp in SPLITS}
    return {f"{a}&{b}": len(keys[a] & keys[b]) for a in SPLITS for b in SPLITS if a < b}


# ---------------- 状态与求解器 ----------------
def env_at(t, inv, steps_left):
    e = CraftEnv(t); e.inv = dict(inv); e.steps_left = steps_left
    return e


def crafts_needed(e):
    ok, c = e._plan()
    return c if ok else None


def classify_action(t, inv, steps_left, item):
    """在状态 (inv, steps_left) 执行 craft <item> 的结果：valid / 之后是否仍有解 / 是否推进（所需合成数减 1）。"""
    e = env_at(t, inv, steps_left)
    before = crafts_needed(e)
    e.step("craft " + item)
    after = 0 if e.success else crafts_needed(e)
    return dict(valid=e.last_valid, solvable=e.solvable(), success=e.success,
                progress=e.last_valid and (e.success or (after is not None and before is not None and after == before - 1)))


def candidate_items(t):
    return sorted(set(t["recipes"]) | set(t["raws"]))


def good_actions(t, inv, steps_left):
    """最优动作：合法、执行后仍有解、并把所需合成数减 1。"""
    return [it for it in candidate_items(t) if classify_action(t, inv, steps_left, it)["progress"]]


def doom_actions(t, inv, steps_left):
    """致命动作：执行后（含无效动作白白耗掉一步）任务变得无解。"""
    return [it for it in candidate_items(t) if not classify_action(t, inv, steps_left, it)["solvable"]]


def solver_episode(t, rng):
    """求解器：每步在最优动作里随机选一个（顺序有随机性，保证最少步数完成）。返回消息列表。"""
    e = CraftEnv(t)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(t)}]
    while not e.done:
        it = rng.choice(good_actions(t, e.inv, e.steps_left))
        obs = e.step("craft " + it)
        msgs += [{"role": "assistant", "content": "craft " + it}, {"role": "user", "content": obs}]
    assert e.success
    return msgs


# ---------------- 动作格式与失败类型 ----------------
def format_ok(text, t):
    a = text.strip().lower().split("\n")[0].strip(" .`*'\"")
    m = re.fullmatch(r"craft\s+([a-z]+)", a)
    return bool(m) and m.group(1) in candidate_items(t)


def failure_type(ep):
    """success / 格式错误 / 进入无解状态 / 超出步数。
    以第一次由"有解"变"无解"的那一步归因：该步是合法合成 → 进入无解状态（做了错的东西）；
    该步输出不符合格式 → 格式错误；该步格式正确但无效（材料不够、合成原料）→ 白耗一步，记为超出步数。
    始终有解却没完成的情况不会出现（有解要求剩余步数 ≥ 所需合成数），出现则记为超出步数。"""
    if ep["success"]:
        return "success"
    for s in ep["steps"]:
        if s["solv_before"] and not s["solv_after"]:
            if s["valid"]:
                return "doomed"
            return "format_error" if not s["fmt_ok"] else "out_of_steps"
    return "out_of_steps"


# ---------------- 批量多轮 rollout ----------------
def rollout(llm, tok, task_list, n_runs=4, temp=0.7, lora_request=None, keep_msgs=False):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temp, max_tokens=12, stop=["\n"])
    eps = []
    for t in task_list:
        for k in range(n_runs):
            eps.append(dict(task=t, run=k, env=CraftEnv(t), steps=[],
                            msgs=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(t)}]))
    while True:
        act = [e for e in eps if not e["env"].done]
        if not act:
            break
        prompts = [tok.apply_chat_template(e["msgs"], tokenize=False, add_generation_prompt=True) for e in act]
        outs = llm.generate(prompts, sp, lora_request=lora_request, use_tqdm=False)
        for e, o in zip(act, outs):
            env, t = e["env"], e["task"]
            text = o.outputs[0].text.strip()
            rec = dict(inv=dict(env.inv), steps_left=env.steps_left, solv_before=env.solvable(), action=text,
                       fmt_ok=format_ok(text, t))
            obs = env.step(text)
            rec.update(valid=env.last_valid, item=env.last_item, solv_after=env.solvable())
            e["steps"].append(rec)
            e["msgs"] += [{"role": "assistant", "content": text}, {"role": "user", "content": obs}]
    res = []
    for e in eps:
        t = e["task"]
        r = dict(seed=t["seed"], run=e["run"], success=e["env"].success, n_steps=len(e["steps"]),
                 min_crafts=t["min_crafts"], max_steps=t["max_steps"], steps=e["steps"])
        r["fail"] = failure_type(r)
        if keep_msgs:
            r["msgs"] = e["msgs"]
        res.append(r)
    return res


def summarize(res):
    n = len(res)
    succ = [r for r in res if r["success"]]
    fails = {}
    for r in res:
        fails[r["fail"]] = fails.get(r["fail"], 0) + 1 / n
    by_d = {}
    for d in sorted({r["min_crafts"] for r in res}):
        rs = [r for r in res if r["min_crafts"] == d]
        by_d[d] = dict(n=len(rs), success=sum(r["success"] for r in rs) / len(rs))
    n_tasks = len({r["seed"] for r in res})
    per_task = {}
    for r in res:
        per_task.setdefault(r["seed"], []).append(r["success"])
    return dict(n_episodes=n, n_tasks=n_tasks, success=len(succ) / n,
                any_success=sum(any(v) for v in per_task.values()) / n_tasks,
                mean_steps=sum(r["n_steps"] for r in res) / n,
                mean_steps_success=(sum(r["n_steps"] for r in succ) / len(succ)) if succ else None,
                mean_extra_steps_success=(sum(r["n_steps"] - r["min_crafts"] for r in succ) / len(succ)) if succ else None,
                step_fmt_ok=sum(s["fmt_ok"] for r in res for s in r["steps"]) / max(1, sum(len(r["steps"]) for r in res)),
                fail_types=dict(sorted(fails.items())), by_min_crafts=by_d)


if __name__ == "__main__":   # 自检：划分不重叠；求解器在全部任务上以最少步数成功
    print("overlap:", check_disjoint())
    rng = random.Random(0); dist = {}
    for sp in SPLITS:
        for t in tasks(sp):
            m = solver_episode(t, rng)
            assert (len(m) - 2) // 2 == t["min_crafts"]
            if sp == "held":
                dist[t["min_crafts"]] = dist.get(t["min_crafts"], 0) + 1
    print("solver ok on all tasks; held-out min_crafts distribution:", dict(sorted(dist.items())))
