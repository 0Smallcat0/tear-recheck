"""Train TeAR with the released script and the settings of its README; `--labels keep` changes only the training target.

    python train_adapter.py --lab /tmp/tam --task can --labels keep --ckpt can.pth --demos can.hdf5 --out adapters/can-keep
"""
import argparse, os, sys

ap = argparse.ArgumentParser()
for x in ("lab", "task", "labels", "ckpt", "demos", "out"):
    ap.add_argument("--" + x, required=True)
ap.add_argument("--steps", default="30000")
ap.add_argument("--seed", default="42")
a = ap.parse_args()
noise = ["--sft-input-noise", "0.15"] if a.labels.endswith("_noise") else []     # the paper's BC-Can adapter used it
a.labels = a.labels.removesuffix("_noise")
a.ckpt, a.demos, a.out = map(os.path.abspath, (a.ckpt, a.demos, a.out))
os.chdir(a.lab)
sys.path.insert(0, os.getcwd())
f = "thermal_adapters/train_sft_rl_kl_bct.py"
src = open(f).read()
if a.labels != "released":
    old = "        targets = np.clip(all_actions / np.maximum(f7, 0.05), -1, 1).astype(np.float32)\n"
    assert src.count(old) == 1
    new = """        from experiments.mismatch import protocol as P
        targets = all_actions.copy()
        for i in range(n):
            q = P.capacity((thermal, current_m, voltage_m), T[i], C[i], V[i])   # capacity as in the simulator
            want = all_actions[i, :6] / np.maximum(q[:6], 0.05)
            if LABELS != 'group':
                for g in {'keep': (slice(0, 3), slice(3, 6)), 'keep6': (slice(0, 6),)}[LABELS]:
                    want[g] /= max(1.0, np.abs(want[g]).max())
            targets[i, :6] = np.clip(want, -1, 1)
"""
    src = src.replace(old, new)
sys.argv = [f, "--task-name", {"lift": "Lift", "can": "PickPlaceCan", "square": "NutAssemblySquare"}[a.task],
            "--base-ckpt", a.ckpt, "--demo-hdf5", a.demos, "--adapter-class", "tambot", "--hidden", "128",
            "--tam-n-layers", "3", "--tam-n-heads", "4", "--alpha", "0.30", "--tam-gamma-range", "0.50",
            "--gate-shape", "smoothstep", "--sft-steps", a.steps, "--batch-size", "256", "--seed", a.seed,
            "--skip-rl", "--output-dir", a.out, *noise]
exec(compile(src, f, "exec"), {"__name__": "__main__", "__file__": os.path.abspath(f), "LABELS": a.labels})
