"""Tables and tests of PLAN.md from results/main-*.jsonl.   python stats.py"""
import glob, itertools, json
from collections import defaultdict
import numpy as np

R = {}
for f in sorted(glob.glob("results/main-*.jsonl")):
    for l in open(f, encoding="utf8"):
        r = json.loads(l)
        k = (r["task"], r["curve"], r["condition"], r["seed"], r["episode"], r["method"])
        assert k not in R or (R[k]["success"], R[k]["steps"], R[k]["start"]) == (r["success"], r["steps"], r["start"]), ("not repeatable", k)
        R[k] = r
HEALTHY = [r for r in R.values() if r["curve"] < 0]
R = [r for r in R.values() if r["curve"] >= 0]
TASKS = ["lift", "can", "square"]
METHODS = ["base", "assumed_inverse", "same_size", "keep6", "oracle_capacity", "oracle_keep6", "tear_released", "tear_group", "tear_keep6"]


def group(m):
    """TeAR: the training seed is the last number of the name; the first run of the released labels (42) has none."""
    return "_".join(m.split("-")[0].split("_")) if m.startswith("tear") else m


CELL = defaultdict(list)
for r in R:
    CELL[r["task"], r["curve"], r["condition"], group(r["method"])].append(r["success"])
CELL = {k: np.mean(v) for k, v in CELL.items()}


def rate(method, tasks=TASKS, curves=range(16), cond=("hot", "T_mod", "TC_mod", "TCV_mod")):
    v = [CELL[t, c, k, method] for t in tasks for c in curves for k in cond if (t, c, k, method) in CELL]
    return 100 * np.mean(v) if v else float("nan")


def per_curve(method, curves=range(16), tasks=TASKS):
    return np.array([rate(method, tasks, [c]) for c in curves])


def flip(d):
    """Exact two-sided sign-flip test."""
    s = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float(np.mean(np.abs(s @ d) >= abs(d.sum()) - 1e-9))


def boot(d, n=20000):
    """95% interval of the mean difference, curves drawn with replacement."""
    g = np.random.default_rng(0)
    return np.percentile(d[g.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


if __name__ == "__main__":
    have = [m for m in METHODS if any(k[3] == m for k in CELL)]
    n = defaultdict(int)
    for r in R: n[group(r["method"])] += 1
    row = lambda name, f: print(f"{name:22s}", *(f"{f(m):16.1f}" for m in have))
    print(" " * 22, *(f"{m:>16s}" for m in have)); print(f"{'episodes':22s}", *(f"{n[m]:16d}" for m in have))
    row("all", rate); row("paper's 8 curves", lambda m: rate(m, curves=range(8))); row("8 new curves", lambda m: rate(m, curves=range(8, 16)))
    for t in TASKS: row(t, lambda m: rate(m, [t]))
    for k in ("hot", "T_mod", "TC_mod", "TCV_mod"): row(k, lambda m: rate(m, cond=[k]))
    for lo, hi in ((0, .3), (.3, .6), (.6, 1.01)):
        d = defaultdict(list)
        for r in R:
            if lo <= r["q"] < hi: d[group(r["method"])].append(r["success"])
        row(f"capacity {lo}-{min(hi, 1)}", lambda m: 100 * np.mean(d[m]))
    row("healthy arm", lambda m: 100 * np.mean([r["success"] for r in HEALTHY if group(r["method"]) == m]))
    for field in ("cos", "speed", "full", "steps"):
        row(field, lambda m: np.mean([r[field] for r in R if group(r["method"]) == m]) * (100 if field in ("cos", "speed", "full") else 1))
    for a, b in (("assumed_inverse", "keep6"), ("base", "keep6"), ("same_size", "keep6"), ("assumed_inverse", "same_size"), ("oracle_capacity", "keep6"), ("tear_group", "tear_keep6"), ("oracle_capacity", "oracle_keep6"), ("tear_released", "tear_keep6"), ("base", "tear_released"),
                 ("assumed_inverse", "tear_released"), ("tear_released", "keep6"), ("tear_keep6", "keep6")):
        if a not in have or b not in have: continue
        for name, cv in (("16 curves", range(16)), ("8 new", range(8, 16))):
            d = per_curve(b, cv) - per_curve(a, cv)
            print(f"{b} minus {a}, {name}: {d.mean():+.1f} [{boot(d)[0]:+.1f}, {boot(d)[1]:+.1f}] p {flip(d):.4f}, better on {(d > 0).sum()} curves, worse on {(d < 0).sum()}")
        print("   by task:", {t: round(float((per_curve(b, tasks=[t]) - per_curve(a, tasks=[t])).mean()), 1) for t in TASKS})
    one = defaultdict(list)
    for r in R:
        if r["method"].startswith("tear"): one[r["method"]].append(r["success"])
    for m, v in sorted(one.items()): print("training run", m, f"{100 * np.mean(v):.1f} ({len(v)})")
