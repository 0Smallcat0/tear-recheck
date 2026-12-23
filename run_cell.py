"""Paired episodes with the released capacity protocol (experiments/mismatch/protocol.py) and low-dimensional
robomimic policies, so that no camera image is needed.

    python run_cell.py --lab tam --task can --curves 0 1 --seed 101 --episodes 15 --out can-0.jsonl
"""
import argparse, json, os, random, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--lab", required=True)
ap.add_argument("--task", required=True, choices=["lift", "can", "square"])
ap.add_argument("--curves", type=int, nargs="+", required=True, help="-1: healthy arm")
ap.add_argument("--conditions", nargs="+", default=["hot", "T_mod", "TC_mod", "TCV_mod"])
ap.add_argument("--methods", nargs="+", default=["base", "assumed_inverse", "keep6", "oracle_capacity", "oracle_keep6"])
ap.add_argument("--adapters", nargs="*", default=[], help="name=folder")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--episodes", type=int, default=15)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
a.out, a.ckpt = os.path.abspath(a.out), os.path.abspath(a.ckpt)
a.adapters = {k: os.path.abspath(v) for k, v in (x.split("=") for x in a.adapters)}
os.chdir(a.lab)
sys.path.insert(0, os.getcwd())
import torch
torch.set_num_threads(1)
from scripts import eval_transfer_any_base as legacy
from experiments.mismatch import protocol as p
from tam_v2.curve_sampler import sample_curve_set
from thermal_adapters.checkpoint import load_adapter

HORIZON = dict(lift=250, can=400, square=400)[a.task]
# 0-7: the curves of the paper's mismatch study; 8-15: eight new ones from the same sampler
CURVES = [c for s in (20260909, 20261223) for c in sample_curve_set(8, seed=s, families=["linear", "exponential", "sigmoid", "polynomial"], wide=True)]


def keep(action, q, groups=((0, 3), (3, 6))):
    """Inverse of the capacity that keeps the direction of the motion: when a command would leave
    [-1, 1], all axes of the group are scaled back together instead of being cut one by one."""
    out = np.asarray(action, dtype=np.float64).copy()
    want = out[:6] / np.maximum(q[:6], 1e-12)
    for i, j in groups:
        out[i:j] = want[i:j] / max(1.0, np.abs(want[i:j]).max())
    return out


def same_size(action, q, inverse):
    """Control for speed: the released inverse, cut axis by axis, shrunk to the length of the keep6 command."""
    out = np.asarray(inverse, dtype=np.float64).copy()
    out[:6] *= np.linalg.norm(keep(action, q, ((0, 6),))[:6]) / max(np.linalg.norm(out[:6]), 1e-12)
    return out


policy, _ = legacy.policy_from_checkpoint(ckpt_path=a.ckpt, device="cpu", verbose=False)
adapters = {k: load_adapter(f"{v}/sft_adapter.pt", device="cpu", alpha=.3, gamma_range=.75) for k, v in a.adapters.items()}
env = legacy.suite.make(legacy.TASK_TO_ENV[a.task], robots="Panda",
                        controller_configs=legacy.suite.load_controller_config(default_controller="OSC_POSE"),
                        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                        reward_shaping=False, ignore_done=True, horizon=HORIZON, control_freq=20)


def episode(method, condition, curve, ep):
    spec = p.TRAIN_SPEC if curve < 0 else CURVES[curve]
    actual, assumed = p.make_models(spec), p.make_models(p.TRAIN_SPEC)
    seed = p.stable_seed(a.task, curve, condition, a.seed, ep)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    raw = env.reset()
    start = p.hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()[:12]
    policy.start_episode()
    T, C, V = [x.astype(np.float32) for x in p.telemetry(condition, p.stable_seed(seed, "telemetry"))]
    q_assumed, q = p.capacity(assumed, T, C, V), p.capacity(actual, T, C, V)
    cos, speed, full, ok = [], [], 0, False
    for step in range(HORIZON):
        obs = legacy.build_robomimic_obs(raw)
        state_np, state_py = np.random.get_state(), random.getstate()
        s = p.stable_seed(seed, "policy", step)
        np.random.seed(s); random.seed(s); torch.manual_seed(s)
        with torch.no_grad():
            base = np.asarray(policy(ob=obs), dtype=np.float32).reshape(-1).clip(-1, 1)
        np.random.set_state(state_np); random.setstate(state_py)
        if method == "base": act = base
        elif method == "assumed_inverse": act = p.inverse(base, q_assumed)
        elif method == "oracle_capacity": act = p.inverse(base, q)
        elif method == "keep": act = keep(base, q_assumed)
        elif method == "keep6": act = keep(base, q_assumed, ((0, 6),))
        elif method == "same_size": act = same_size(base, q_assumed, p.inverse(base, q_assumed))
        elif method == "oracle_keep": act = keep(base, q)
        elif method == "oracle_keep6": act = keep(base, q, ((0, 6),))
        else:
            x = [torch.as_tensor(v, dtype=torch.float32)[None] for v in (base, T, legacy.state_from_obs(obs), C, V)]
            with torch.no_grad():
                act = adapters[method](*x)[0][0].numpy()
        act = np.asarray(act, dtype=np.float32)
        full += int((np.abs(act[:3]) >= .99999).sum())
        n = np.linalg.norm(base[:3]) * np.linalg.norm(act[:3])
        if n > 1e-6: cos.append(float(base[:3] @ act[:3] / n))
        done = p.degrade(act, actual, T, C, V, p.stable_seed(seed, "noise"), step).astype(np.float32)
        speed.append(float(np.linalg.norm(done[:3])))
        raw, _, _, _ = env.step(done)
        if legacy.is_success(env):
            ok = True
            break
    return dict(task=a.task, curve=curve, condition=condition, seed=a.seed, episode=ep, method=method, success=int(ok),
                steps=step + 1, start=start, q=float(q[0]), q_rot=float(q[3]), q_assumed=float(q_assumed[0]),
                cos=float(np.mean(cos)), speed=float(np.mean(speed)), full=full / (3 * (step + 1)))


with open(a.out, "w") as f:
    for curve in a.curves:
        for condition in (["healthy"] if curve < 0 else a.conditions):
            for ep in range(a.episodes):
                starts = set()
                for method in a.methods + list(a.adapters):
                    t = time.time()
                    r = episode(method, condition, curve, ep)
                    starts.add(r["start"])
                    f.write(json.dumps(r) + "\n"); f.flush()
                    print(curve, condition, ep, method, r["success"], r["steps"], f"{time.time() - t:.1f} s", flush=True)
                assert len(starts) == 1, "methods did not start from the same state"
