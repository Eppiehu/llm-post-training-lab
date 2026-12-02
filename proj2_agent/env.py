"""CraftLite: a tiny crafting environment with *ground-truth* point-of-no-return labels.

Every craftable item has exactly one recipe, raw materials are finite, and crafting is
irreversible. So "is the goal still reachable from this state within the remaining
steps?" can be computed exactly -- which gives step-level doom labels that real agent
benchmarks do not have.
"""
import copy
import random

NAMES = ["zorb", "mip", "tark", "lune", "vex", "drim", "pell", "korr", "sabe", "yutt",
         "fenn", "gliv", "hask", "obin", "rull", "tazz", "wim", "quoz", "brel", "nacc",
         "dova", "sipp", "morl", "jext", "ulm", "prax", "vidd", "cray", "enso", "thip"]


def make_task(seed, n_inter=3, n_distract=3, slack=0, extra_steps=3):
    """Target <- intermediates (+ raw); intermediates <- raws. Distractor recipes eat
    the same scarce raws."""
    rng = random.Random(seed)
    names = rng.sample(NAMES, 4 + n_inter + n_distract + 1)
    raws, rest = names[:4], names[4:]
    inters, rest = rest[:n_inter], rest[n_inter:]
    distract, target = rest[:n_distract], rest[n_distract]

    recipes = {}
    for it in inters:
        ing = rng.sample(raws, 2)
        recipes[it] = {ing[0]: rng.randint(1, 2), ing[1]: rng.randint(1, 2)}
    recipes[target] = {it: rng.randint(1, 2) for it in inters}
    recipes[target][rng.choice(raws)] = 1

    # raw inventory = exactly what the goal needs (+slack)
    need = {r: 0 for r in raws}
    crafts = 1
    for it, q in recipes[target].items():
        if it in raws:
            need[it] += q
        else:
            crafts += q
            for r, rq in recipes[it].items():
                need[r] += rq * q
    inv = {r: need[r] + slack for r in raws}
    # distractors: craftable right now, consume scarce raws (or a needed intermediate)
    for d in distract:
        if rng.random() < 0.35:
            recipes[d] = {rng.choice(inters): 1, rng.choice(raws): 1}
        else:
            ing = rng.sample(raws, 2)
            recipes[d] = {ing[0]: 1, ing[1]: rng.randint(1, 2)}
    return {"seed": seed, "raws": raws, "recipes": recipes, "target": target,
            "inventory": inv, "max_steps": crafts + extra_steps, "min_crafts": crafts}


class CraftEnv:
    def __init__(self, task):
        self.task = task
        self.inv = dict(task["inventory"])
        self.steps_left = task["max_steps"]
        self.done = False
        self.success = False

    # ---- snapshots (for rollback) ----
    def snapshot(self):
        return copy.deepcopy((self.inv, self.steps_left, self.done, self.success))

    def restore(self, snap, keep_budget=None):
        self.inv, self.steps_left, self.done, self.success = copy.deepcopy(snap)

    # ---- ground truth ----
    def _plan(self):
        """(feasible, crafts_needed) from the current inventory."""
        inv = dict(self.inv)
        rec, raws = self.task["recipes"], self.task["raws"]
        crafts = 0

        def get(item, qty):
            nonlocal crafts
            have = min(inv.get(item, 0), qty)
            inv[item] = inv.get(item, 0) - have
            qty -= have
            if qty == 0:
                return True
            if item in raws or item not in rec:
                return False
            crafts += qty
            return all(get(i, q * qty) for i, q in rec[item].items())

        ok = get(self.task["target"], 1)
        return ok, crafts

    def solvable(self):
        if self.success:
            return True
        ok, crafts = self._plan()
        return ok and crafts <= self.steps_left

    # ---- dynamics ----
    def step(self, action):
        """action: raw model text. Returns observation string."""
        assert not self.done
        self.steps_left -= 1
        a = action.strip().lower().split("\n")[0].strip(" .`*'\"")
        item = a[5:].strip() if a.startswith("craft") else a
        item = item.split()[0] if item else ""
        rec = self.task["recipes"]
        if item not in rec:
            obs = f"Error: '{item}' is not a craftable item."
            valid = False
        else:
            missing = [i for i, q in rec[item].items() if self.inv.get(i, 0) < q]
            if missing:
                obs = f"Error: not enough {', '.join(missing)} to craft {item}."
                valid = False
            else:
                for i, q in rec[item].items():
                    self.inv[i] -= q
                self.inv[item] = self.inv.get(item, 0) + 1
                obs = f"OK, crafted 1 {item}."
                valid = True
        if self.inv.get(self.task["target"], 0) > 0:
            self.done = self.success = True
        elif self.steps_left == 0:
            self.done = True
        self.last_valid, self.last_item = valid, item
        return obs + " " + self.inv_text() + f" Steps left: {self.steps_left}."

    def inv_text(self):
        items = [f"{k} x{v}" for k, v in self.inv.items() if v > 0]
        return "Inventory: " + (", ".join(items) if items else "(empty)") + "."


SYSTEM = ("You are playing a crafting game. Each turn, reply with exactly one line of the "
          "form: craft <item>\nCrafting an item consumes its ingredients and yields one unit. "
          "Raw materials cannot be crafted and are limited, so crafting items you do not "
          "need can make the goal impossible. Reply with the action only.")


def task_prompt(task, rng=None):
    rec = list(task["recipes"].items())
    (rng or random.Random(task["seed"])).shuffle(rec)
    lines = [f"- {it} = " + " + ".join(f"{q} {i}" for i, q in ing.items()) for it, ing in rec]
    env = CraftEnv(task)
    return (f"Goal: obtain 1 {task['target']}.\nRecipes:\n" + "\n".join(lines) +
            f"\nRaw materials (cannot be crafted): {', '.join(task['raws'])}.\n"
            f"{env.inv_text()} Steps left: {task['max_steps']}.")


if __name__ == "__main__":
    # sanity: optimal play solves every task; random play mostly dooms itself
    rng = random.Random(0)
    opt = rnd = 0
    doom_steps = []
    for s in range(500):
        t = make_task(s)
        e = CraftEnv(t)
        assert e.solvable()
        order = [i for i, q in t["recipes"][t["target"]].items() if i not in t["raws"] for _ in range(q)]
        for it in order + [t["target"]]:
            e.step("craft " + it)
        opt += e.success
        e = CraftEnv(t)
        k = 0
        while not e.done:
            e.step("craft " + rng.choice(list(t["recipes"])))
            k += 1
            if not e.solvable() and len(doom_steps) <= s:
                doom_steps.append(k)
        rnd += e.success
    print("optimal success", opt / 500, "| random success", rnd / 500,
          "| mean first-doom step (random)", sum(doom_steps) / max(1, len(doom_steps)))
    print(task_prompt(make_task(1)))
