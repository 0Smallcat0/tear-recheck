"""Tables and tests of PLAN.md from results/main-*.jsonl.   python stats.py"""
import glob, itertools, json
from collections import defaultdict
import numpy as np

R = []
for f in sorted(glob.glob("results/main-*.jsonl")):
    R += [dict(json.loads(l), run=f.split("main-")[1][0]) for l in open(f, encoding="utf8")]
HEALTHY = [r for r in R if r["curve"] < 0]
R = [r for r in R if r["curve"] >= 0]


def repeats():
    """The frozen policy runs in every main run, on whatever machine GitHub gives: how often does the same episode end differently?"""
    d = defaultdict(dict)
    for r in R + HEALTHY:
        if r["method"] == "base": d[r["task"], r["curve"], r["condition"], r["seed"], r["episode"]][r["run"]] = (r["success"], r["steps"], r["start"])
    pairs = [(x[a], x[b]) for x in d.values() for a, b in itertools.combinations(sorted(x), 2)]
    assert all(a[2] == b[2] for a, b in pairs), "different start"
    print(f"repeats of the frozen policy: {len(pairs)} pairs, same start in all, other outcome in {100 * np.mean([a[0] != b[0] for a, b in pairs]):.1f}%")
    print("frozen policy in each run:", {k: round(100 * float(np.mean([r["success"] for r in R if r["method"] == "base" and r["run"] == k])), 1) for k in sorted({r["run"] for r in R})})


TASKS = ["lift", "can", "square"]
METHODS = ["base", "assumed_inverse", "same_size", "keep6", "oracle_capacity", "oracle_keep6", "tear_released", "tear_group", "tear_keep6", "tear_released_noise", "tear_keep6_noise"]


def group(m):
    """TeAR: the training seed is the last number of the name; the first run of the released labels (42) has none."""
    return "_".join(m.split("-")[0].split("_")) if m.startswith("tear") else m


CELL = defaultdict(list)
for r in R:
    CELL[r["task"], r["curve"], r["condition"], group(r["method"])].append(r["success"])
CELL = {k: np.mean(v) for k, v in CELL.items()}


def rate(method, tasks=TASKS, curves=range(16), cond=("hot", "T_mod", "TC_mod", "TCV_mod")):
    v = [CELL.get((t, c, k, method), np.nan) for t in tasks for c in curves for k in cond]      # nan: not run on all these tasks
    return 100 * np.mean(v)


def pooled(method, keep=lambda r: True, value=lambda r: 100 * r["success"], rows=R):
    """Mean of all episodes that pass `keep`, each task with the same weight."""
    d = defaultdict(list)
    for r in rows:
        if group(r["method"]) == method and keep(r): d[r["task"]].append(value(r))
    return np.mean([np.mean(v) for v in d.values()])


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
    repeats()
    have = [m for m in METHODS if any(k[3] == m for k in CELL)]
    n = defaultdict(int)
    for r in R: n[group(r["method"])] += 1
    row = lambda name, f: print(f"{name:22s}", *(f"{f(m):16.1f}" for m in have))
    print(" " * 22, *(f"{m:>16s}" for m in have)); print(f"{'episodes':22s}", *(f"{n[m]:16d}" for m in have))
    row("all", rate); row("paper's 8 curves", lambda m: rate(m, curves=range(8))); row("8 new curves", lambda m: rate(m, curves=range(8, 16)))
    for t in TASKS: row(t, lambda m: rate(m, [t]))
    for k in ("hot", "T_mod", "TC_mod", "TCV_mod"): row(k, lambda m: rate(m, cond=[k]))
    for lo, hi in ((0, .3), (.3, .6), (.6, 1.01)):
        row(f"capacity {lo}-{min(hi, 1)}", lambda m: pooled(m, lambda r: lo <= r["q"] < hi))
    row("healthy arm", lambda m: pooled(m, rows=HEALTHY))
    for field in ("cos", "speed", "full", "steps"):
        row(field, lambda m: pooled(m, value=lambda r: r[field] * (100 if field != "steps" else 1)))
    for a, b in (("assumed_inverse", "keep6"), ("base", "keep6"), ("same_size", "keep6"), ("assumed_inverse", "same_size"), ("oracle_capacity", "keep6"), ("tear_group", "tear_keep6"), ("tear_released", "tear_group"), ("oracle_capacity", "oracle_keep6"), ("tear_released", "tear_keep6"), ("base", "tear_released"),
                 ("assumed_inverse", "tear_released"), ("tear_released", "keep6"), ("tear_keep6", "keep6")):
        if a not in have or b not in have: continue
        for name, cv in (("16 curves", range(16)), ("8 new", range(8, 16))):
            d = per_curve(b, cv) - per_curve(a, cv)
            print(f"{b} minus {a}, {name}: {d.mean():+.1f} [{boot(d)[0]:+.1f}, {boot(d)[1]:+.1f}] p {flip(d):.4f}, better on {(d > 0).sum()} curves, worse on {(d < 0).sum()}")
        print("   by task:", {t: round(float((per_curve(b, tasks=[t]) - per_curve(a, tasks=[t])).mean()), 1) for t in TASKS})
    print("Can, adapters trained with the paper's input noise:")
    for name, cv in (("16 curves", range(16)), ("8 new", range(8, 16))):
        x, y = (per_curve(m, cv, ["can"]) for m in ("tear_released_noise", "tear_keep6_noise"))
        print(f"  {name}: released targets {x.mean():.1f}, scaled targets {y.mean():.1f}, difference {(y - x).mean():+.1f} [{boot(y - x)[0]:+.1f}, {boot(y - x)[1]:+.1f}] p {flip(y - x):.4f}, better on {(y > x).sum()} curves")
    one = defaultdict(list)
    for r in R:
        if r["method"].startswith("tear"): one[r["method"]].append(r["success"])
    for m, v in sorted(one.items()): print("training run", m, f"{100 * np.mean(v):.1f} ({len(v)})")
