# Plan, written before the main run

**Question.** TeAR corrects the actions of a frozen policy when heat, current or low voltage weakens the arm. Its strongest comparison is an inverse with an assumed capacity `q`: every axis gets `clip(a / q, -1, 1)`. When one axis reaches the limit and the others do not, the motion changes: the translation bends, and translation and rotation no longer finish together. Is it better to give up some speed and keep the motion as it is?

**The change.** `keep6`: compute `a / q` for the six motion axes, then divide all six by the largest absolute value if that is above 1. Same assumed `q`, no training, no extra measurement.

**How it was chosen.** Trial run with seed 900 (run 51247489376, 5 episodes per cell, the paper's eight curves). Success over 480 episodes: frozen policy 40%, assumed inverse 39%, `keep` (translation and rotation scaled separately) 38%, `keep6` 53%. On single tasks: Can 39 / 8 / 14 / 52%, Lift 58 / 82 / 78 / 78%, Square 24 / 26 / 23 / 29%. `keep` is dropped, `keep6` goes into the main run.

**Main run.** The lab's released code at commit `d5bd21f` with its mismatch protocol (`experiments/mismatch/protocol.py`), Lift, Can and Square, low-dimensional robomimic policies (robomimic's own released checkpoints) instead of image policies. Conditions `hot`, `T_mod`, `TC_mod`, `TCV_mod`. 16 capacity curves: the eight of the paper's study and eight new ones from the same sampler (seed 20261223). Seeds 1-5, three episodes per cell: 2,880 episodes per method. Every method starts from the same simulator state.

Methods: frozen policy; assumed inverse; `keep6`; both inverses with the true capacity (upper reference); TeAR trained with the released script (`released`); TeAR trained with the same script and `keep6` targets (`keep6`). Each TeAR version is trained three times (training seeds 42, 0, 1) and its success is the mean of the three.

**Judged by.** For each of the 16 curves, success averaged over tasks and conditions; exact two-sided sign-flip test over the 16 differences, p < 0.05.
1. `keep6` against the assumed inverse and against the frozen policy. The change is worth proposing if it beats both.
2. TeAR with `keep6` targets against TeAR as released.

Results on the eight new curves alone and on each task are reported as well, whatever they show.

**Expected.** 1: a gain of about 10 points against both, mostly from Can, and a small loss against the assumed inverse on Lift. With curves much milder than assumed (`q` above 0.6), a loss against the frozen policy. 2: open; no trial run was made.
